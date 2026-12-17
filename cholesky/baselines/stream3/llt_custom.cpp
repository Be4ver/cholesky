#ifdef DUMMY
#include <tikicpulib.h>
#endif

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
    template<Phase P>
    __aicore__ inline void Mark() {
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
}  // namespace

// The host supplies the V2 schedule and three buffers. Matrix rows use
// MatrixPitch(pitch), both workspaces use 128-column stripes.
// The Schur buffer also includes B private 64x64 FP32 inverse slots.
// All flags are reused only after the matching wait of the preceding epoch.
extern "C" __global__ __aicore__ void custom_llt(int order, int pitch, GM_ADDR matrix, GM_ADDR schur,
        GM_ADDR panels, GM_ADDR jobs, GM_ADDR ranges, GM_ADDR trace) {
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
    input.Run(pool, a, work, pitch, id, 2 * cores);
    VectorBarrier();
    pool.Reset();
    timer.Mark<INPUT>();

    Panel panel;
    panel.Init(pool, work, factor, order, pitch, id);
    RowOutput output;
    output.Init(pool, factor, a, pitch, id, 2 * cores);
    SplitPanel split;
    split.Init(pool, panels, pitch);
    panel.Run(0);
    timer.Mark<PANEL>();
    for (int i = 1; i < count; ++i) {
        // The two AIVs publish to their AIC. No other core uses this
        // inverse. Wait for 8 before reusing its private GM slot.
        CrossCoreSetFlag<2, PIPE_MTE3>(3);
        // The previous FIX collective already released all stripes of i-2.
        output.Emit((i - 2) * kPanel);
        timer.Mark<OUTPUT>();
        CrossCoreWaitFlag(8);
        timer.Mark<WAIT_UPDATE>();
        panel.Run(i * kPanel);
        // Epoch i publishes TRSM panel i-1 after FIX/5 -> 8. Odd lanes own
        // disjoint column stripes. Barrier 2 closes each pair of panels
        // before the following flag 3 releases the next background jobs.
        if (id & 1) split.Run((i-1) * kPanel, id / 2, cores);
        if ((i & 1) == 0) VectorBarrier();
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
    cube.Init(pipe, work, factor, panels, jobs, ranges, pitch, id, cores);
    for (int i = 1; i < count; ++i) {
        cube.SetEpoch(i);
        CrossCoreWaitFlag(3);
        timer.Mark<WAIT_PANEL>();
        cube.Solve((i - 1) * kPanel);
        timer.Mark<SOLVE>();
        if (i & 1) {
            cube.Diagonal<64>(i * kPanel);
        } else {
            cube.Diagonal<128>(i * kPanel);
        }
        timer.Mark<CRITICAL>();
        // Release U, the new diagonal, and all previous background
        // contributions. Idle AICs participate in the same epoch.
        CrossCoreSetFlag<0, PIPE_FIX>(5);
        CrossCoreWaitFlag(5);
        CrossCoreSetFlag<2, PIPE_FIX>(8);
        timer.Mark<UPDATE_BARRIER>();
        if (i & 1) {
            cube.UpdateRow<64>(i * kPanel);
        } else {
            cube.UpdateRow<128>(i * kPanel);
        }
        timer.Mark<UPDATE_ROW>();
        cube.Background(i);
        cube.WaitForRow();  // row updates and background loads are independent
        timer.Mark<BACKGROUND>();
    }
    SetAtomicNone();
    timer.Save(trace, 2 * cores + id);
#endif
}
