#define LLT_DEVICE_CODE
#include "kernel_operator.h"
#include "llt_layout.h"
#ifdef __DAV_C220_VEC__
#include "llt_aiv.hpp"
#elif __DAV_C220_CUBE__
#include "llt_aic.hpp"
#endif

using namespace AscendC;
using namespace llt;

namespace {
// Optional, separate diagnostic build. Timing uses endpoint-local SYS_CNT
// intervals, not a comparison of absolute timestamps across cores.
class PhaseTrace {
#ifdef LLT_TRACE_PHASES
    uint64_t start_, last_;
    uint32_t ticks_[PHASE_COUNT]{};
#endif
  public:
    __aicore__ inline void Start() {
#ifdef LLT_TRACE_PHASES
        start_ = last_ = GetSystemCycle();
#endif
    }
    template <Phase P> __aicore__ inline void Mark() {
#ifdef LLT_TRACE_PHASES
        const uint64_t now = GetSystemCycle();
        ticks_[P] += static_cast<uint32_t>(now - last_);
        last_ = now;
#endif
    }
    __aicore__ inline void Save(GM_ADDR address, int endpoint) {
#ifdef LLT_TRACE_PHASES
        GlobalTensor<uint32_t> trace;
        trace.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(address));
        ticks_[TOTAL] = static_cast<uint32_t>(last_ - start_);
#pragma unroll
        for (int i = 0; i < PHASE_COUNT; ++i) {
            trace.SetValue(endpoint * kTraceWords + i, ticks_[i]);
        }
#endif
    }
};

#ifdef __DAV_C220_VEC__
__aicore__ inline void VectorBarrier() {
    // All 2*B lanes, including those without a local column, participate.
    CrossCoreSetFlag<0, PIPE_MTE3>(2);
    CrossCoreWaitFlag(2);
}
#endif
} // namespace

// Read-only FP32 input "matrix" and distinct output "result" have
// leading dimension MatrixPitch(pitch). Schur W and factor U use 128-column
// stripes. The private inverse slots sit immediately beyond the W stripes.
// All flags are reused only after the matching wait of the preceding epoch.
extern "C" __global__ __aicore__ void custom_llt(int order, int pitch, GM_ADDR matrix, GM_ADDR result,
                                                 GM_ADDR schur, GM_ADDR panels, GM_ADDR jobs,
                                                 GM_ADDR ranges, GM_ADDR trace) {
    const int cores = GetBlockNum();
    const int id = GetBlockIdx();
    const int count = (order + kPanel - 1) / kPanel;
    GlobalTensor<float> work;
    GlobalTensor<Element> factor;
    work.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(schur));
    factor.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(panels));
    PhaseTrace timer;
    timer.Start();
    TPipe pipe;

#ifdef __DAV_C220_VEC__
    GlobalTensor<Element> a;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(matrix));
    VectorPool pool;
    pipe.InitBufPool(pool, 192 * 1024);
    Input input;
    const int cut = InitialStripes(pitch, cores);
    input.Run(pool, a, work, pitch, id, 2 * cores, cut);
    VectorBarrier();
    pool.Reset();
    timer.Mark<INPUT>();

    Panel panel;
    panel.Init(pool, work, factor, order, pitch, id);
    RowOutput output;
    GlobalTensor<Element> resultL;
    resultL.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(result));
    output.Init(pool, factor, resultL, pitch, id, 2 * cores);
    output.StartLater(cut);
    panel.Run(0, cores);
    timer.Mark<PANEL>();
    for (int i = 1; i < count; ++i) {
        // The two AIVs publish to their AIC. No other core uses this
        // inverse. Wait for 8 before reusing its private GM slot.
        CrossCoreSetFlag<2, PIPE_MTE3>(3);
        // Paired 8 released all local stripes of i-2, including this output.
        output.Emit((i - 2) * kPanel);
        timer.Mark<OUTPUT>();
        CrossCoreWaitFlag(8);
        timer.Mark<WAIT_UPDATE>();
        if (cut && (id & 1)) {
            // Stream only after 8. The next paired 3 and collective 5
            // precede every relevant background or critical row update.
            for (int j = 0; j < kDeferredBatches; j++)
                output.Later(a, work);
        }
        panel.Run(i * kPanel, cores);
        timer.Mark<PANEL>();
    }
    VectorBarrier();
    timer.Mark<PANEL_BARRIER>();
    output.Emit((count - 2) * kPanel);
    output.Emit((count - 1) * kPanel);
    timer.Mark<OUTPUT>();
    timer.Save(trace, id);
#elif __DAV_C220_CUBE__
    Cube cube;
    cube.Init(pipe, work, factor, jobs, ranges, pitch, id, cores);
    for (int i = 1; i < count; ++i) {
        cube.SetEpoch(i);
        cube.Prefetch((i - 1) * kPanel);
        CrossCoreWaitFlag(3);
        timer.Mark<WAIT_PANEL>();
        // Non-owners can post 5 before their solve. This orders their
        // previous background writes and follows the paired 3. Each
        // processor posts 5 exactly once, including idle solve lanes.
        if (!cube.IsDiagonalOwner())
            CrossCoreSetFlag<0, PIPE_FIX>(5);
        cube.Solve((i - 1) * kPanel);
        timer.Mark<SOLVE>();
        if (i & 1) {
            cube.Diagonal<64>(i * kPanel);
        } else {
            cube.Diagonal<128>(i * kPanel);
        }
        timer.Mark<CRITICAL>();
        // The diagonal owner posts 5 only after its first solution
        // and diagonal update. All other columns remain owner-local.
        if (cube.IsDiagonalOwner())
            CrossCoreSetFlag<0, PIPE_FIX>(5);
        cube.Locate(i);
        cube.PrefetchReleased(i);
        CrossCoreWaitFlag(5);
        // Paired 8 is on FIX after all local U stores. In addition,
        // the AIC itself waits for local FIX -> MTE2 before reading U.
        CrossCoreSetFlag<2, PIPE_FIX>(8);
        cube.WaitForLocalFix();
        timer.Mark<UPDATE_BARRIER>();
        if (i & 1) {
            cube.UpdateRow<64>(i * kPanel);
        } else {
            cube.UpdateRow<128>(i * kPanel);
        }
        timer.Mark<UPDATE_ROW>();
        cube.Background();
        cube.WaitForLocalFix(); // row updates and background loads are independent
        timer.Mark<BACKGROUND>();
    }
    SetAtomicNone();
    timer.Save(trace, 2 * cores + id);
#endif
}
