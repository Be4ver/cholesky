#define LLT_DEVICE_CODE
#include "kernel_operator.h"
#include "llt_layout.h"
#ifdef __DAV_C220_VEC__
#include "llt_aiv.hpp"
#include "llt_precise.hpp"
#include "llt_selective.hpp"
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
    if (order != 8192 || pitch != 8192 || GetBlockNum() != 20)
        return;
    // W and U retain their 128-column striped layout. Grid and
    // high-precision digits occupy a second P*(P+64) FP32 region.
    GM_ADDR planes = panels + Storage(8192) * sizeof(float);
    const int cores = 20;
    order = 8192;
    pitch = 8192;
    const int id = GetBlockIdx();
    // Distribute writes to distinct 64-column segments. Solved U is
    // immutable. Each physical owner drains its own late panels.
    const int lag = (id / 2) % 8;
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
    GlobalTensor<Element> resultL;
    bool checkPositive = false;
    float pivotGuard = 8.f;
    float gridShift = 786432.f;
    bool extended = false;
    GlobalTensor<float> digits;
    digits.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(planes));
    resultL.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(result));
#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 2; ++pass) {
        Input input;
        int cut = pass ? 0 : InitialStripes(pitch, cores);
        bool grid = pass && checkPositive;
        input.Run(pool, a, work, pitch, id, 2 * cores, order, cut);
        if (grid) {
            VectorBarrier();
            input.Snap(work, pitch, id, 2 * cores, gridShift);
        }
        VectorBarrier();
        int mode = pass ? kFull : input.SelectMode(work, pitch, id, cores, order, pivotGuard, gridShift);
        if (cut && mode != kCompact) {
            // Complete the range scan before selecting any signed path.
            VectorBarrier();
            pool.Reset();
            Input whole;
            whole.Run(pool, a, work, pitch, id, 2 * cores, order, -cut);
            VectorBarrier();
            mode = whole.SelectMode(work, pitch, id, cores, order, pivotGuard, gridShift);
            if (Boosted(mode)) {
                whole.Boost(work, pitch, id, 2 * cores);
                VectorBarrier();
            }
            if (mode == kGrid)
                whole.Snap(work, pitch, id, 2 * cores, gridShift);
            cut = 0;
        } else if (Boosted(mode)) {
            input.Boost(work, pitch, id, 2 * cores);
            VectorBarrier();
        } else if (mode == kGrid) {
            input.Snap(work, pitch, id, 2 * cores, gridShift);
        }
        if (mode == kGrid) {
            grid = true;
            VectorBarrier();
        }
        const bool check = mode == kCompact;
        pool.Reset();
        timer.Mark<INPUT>();

        if (!pass)
            checkPositive = check;
        if (mode == kAccurate) {
            // The first 3/8 exchange selects the extended panel loop.
            if (count > 1) {
                CrossCoreSetFlag<2, PIPE_MTE3>(3);
                CrossCoreWaitFlag(8);
            }
            extended = true;
            break;
        }
        Panel panel;
        panel.Init(pool, work, factor, order, pitch, id);
        RowOutput output;
        output.Init(pool, factor, resultL, pitch, id, 2 * cores);
        output.SetupCheck(pool, order, check || mode == kGrid, CheckEnergy(mode));
        output.StartLater(cut, Boosted(mode));
        SplitPanel split;
        if (id & 1)
            split.Init(pool, panels, schur, pitch, mode);
        panel.Run(0, cores, output, a, grid);
        timer.Mark<PANEL>();
        for (int i = 1; i < count; ++i) {
            // The two AIVs publish to their AIC. No other core uses this
            // inverse. Wait for 8 before reusing its private GM slot.
            CrossCoreSetFlag<2, PIPE_MTE3>(3);
            // Paired 8 has released every local stripe up through i-2.
            if (cut && !(id & 1))
                output.Finish(work);
            else if (!grid)
                output.Emit((i - 2 - lag) * kPanel);
            if (!pass)
                output.Clear(i - 1);
            timer.Mark<OUTPUT>();
            CrossCoreWaitFlag(8);
            timer.Mark<WAIT_UPDATE>();
            panel.Run(i * kPanel, cores, output, a, grid);
            // Paired FIX/8 publishes our own solved U stripes. Only the
            // matching odd endpoint can split them before the next 5.
            // Every lane issues its next MTE3/3 after these stores.
            // All B paired waits precede collective FIX/5. These new
            // shadows cannot be read until that collective completes.
            if ((id & 1) && mode != kFull && !grid)
                split.Run((i - 1) * kPanel, id / 2, cores, mode);
            if ((id & 1) && grid)
                split.SplitGrid((i - 1) * kPanel, id / 2, cores, planes, gridShift);
            timer.Mark<PANEL>();
        }
        VectorBarrier();
        timer.Mark<PANEL_BARRIER>();
        if (grid) {
            // The final 5 -> 8 and this vector barrier retire every
            // reader of the temporary grid planes before flushing U.
            for (int k = 0; k < order; k += kPanel)
                output.Emit((k + lag * kPanel) & 8191);
        } else {
            for (int u = count - 2 - lag; u < count; ++u)
                output.Emit(u * kPanel);
        }
        timer.Mark<OUTPUT>();
        if (mode == kFull || mode == kGrid) {
            // The final 5 -> 8 and this AIV collective finish every
            // write of W, U and L before reading L or reusing W.
            if (mode == kGrid) {
                output.Publish(work);
                panel.PublishPivot(cores);
            }
            VectorBarrier();
            const bool reject = mode == kGrid && output.RejectGrid(work, gridShift <= 24576.f);
            if (mode == kGrid)
                VectorBarrier();
            pool.Reset();
            Selective repair;
            extended = repair.Run(pool, a, resultL, work, order, pitch, id, 2 * cores,
                                  pass && checkPositive, pivotGuard, reject);
            if (order > 128) {
                CrossCoreSetFlag<2, PIPE_MTE3>(3);
                CrossCoreWaitFlag(8);
            }
            if (extended) {
                pool.Reset();
                Input reload;
                reload.Run(pool, a, work, pitch, id, 2 * cores, order);
                VectorBarrier();
                pool.Reset();
            }
            break;
        }
        // All inputs were consumed before any partial is reused. Retain
        // the original maximum diagonal for the signed paths.
        if (check)
            output.Publish(work);
        if (CheckEnergy(mode))
            output.PublishEnergy(work);
        panel.PublishPivot(cores);
        VectorBarrier();
        const int retry = output.Decide(work, mode, pivotGuard);
        // On acceptance no further writes can affect the bounds.
        // Before retry protect slower readers from reuse of their records.
        if (retry)
            VectorBarrier();
        CrossCoreSetFlag<2, PIPE_MTE3>(3);
        CrossCoreWaitFlag(8);
        if (!retry)
            break;
        pool.Reset();
        if (retry == kDeepReplay) {
            // All AICs saw status 9 in the decision exchange.
            // Recreate W from the original FP32 matrix before reuse.
            Input reload;
            reload.Run(pool, a, work, pitch, id, 2 * cores, order);
            VectorBarrier();
            pool.Reset();
            extended = true;
            break;
        }
    }
    timer.Mark<PANEL_BARRIER>();
    if (extended) {
        Accurate accurate;
        accurate.Run(pool, work, factor, digits, order, pitch, id, 2 * cores, planes);
        timer.Mark<PANEL>();
        pool.Reset();
        RowOutput preciseOutput;
        preciseOutput.Init(pool, factor, resultL, pitch, id, 2 * cores);
        preciseOutput.SetupCheck(pool, order, false);
        for (int i = 0; i < 126; ++i)
            preciseOutput.Clear(i);
        for (int k = 0; k < order; k += kPanel)
            preciseOutput.Emit((k + lag * kPanel) & 8191);
        timer.Mark<OUTPUT>();
    }
    timer.Save(trace, id);
#elif __DAV_C220_CUBE__
    Cube cube;
    cube.Init(pipe, work, factor, panels, schur, jobs, ranges, pitch, id, cores, planes);
#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 2; ++pass) {
        // Idle solve lanes still own background tiles. Restore FP32 atomic
        // mode on all AICs after the preceding pass called SetAtomicNone.
        SetAtomicAdd<float>();
        for (int i = 1; i < count; ++i) {
            cube.SetEpoch(i);
            cube.Prefetch((i - 1) * kPanel);
            // Only the immutable ranges and job descriptor may be read
            // here. The arithmetic and operand addresses still wait for 3.
            cube.Locate(i);
            CrossCoreWaitFlag(3);
            if (i == 1 && !pass) {
                cube.ReadMode();
                if (cube.AccurateMode()) {
                    SetAtomicNone();
                    CrossCoreSetFlag<2, PIPE_FIX>(8);
                    break;
                }
            }
            timer.Mark<WAIT_PANEL>();
            // Non-owners can post 5 before their solve. This orders their
            // previous background writes and follows the paired 3. Each
            // processor posts 5 exactly once, including idle solve lanes.
            if (!cube.IsDiagonalOwner())
                CrossCoreSetFlag<0, PIPE_FIX>(5);
            cube.Solve((i - 1) * kPanel);
            timer.Mark<SOLVE>();
            cube.PrefetchReleased(i);
            cube.WaitForLocalFix();
            if (i + 1 < count)
                cube.PrefetchRow(i * kPanel);
            CrossCoreWaitFlag(5);
            // Paired 8 is on FIX after all local U stores. In addition,
            // the AIC itself waits for local FIX -> MTE2 before reading U.
            CrossCoreSetFlag<2, PIPE_FIX>(8);
            timer.Mark<UPDATE_BARRIER>();
            if (i + 1 == count)
                break; // no right-hand columns remain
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
        if (pass || cube.AccurateMode() || !cube.Retry())
            break;
    }
    cube.FinishPass(order);
    timer.Mark<UPDATE_BARRIER>();
    timer.Save(trace, 2 * cores + id);
#endif
}
