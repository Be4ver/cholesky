#pragma once

#include "kernel_operator.h"
#include "llt_layout.h"

namespace llt {
using namespace AscendC;
using VectorPool = TBufPool<TPosition::VECCALC, 16>;

template <HardEvent Event> __aicore__ inline void Drain() {
    const auto event = GetTPipePtr()->FetchEventID(Event);
    SetFlag<Event>(event);
    WaitFlag<Event>(event);
}

// Input A has pitch logical rows. The physical stride is MatrixPitch(pitch).
// Read only the lower block triangle. Each transposed tile becomes a
// contiguous 64x128 FP32 patch of the negative Schur complement.
class Input {
    __aicore__ inline void Fetch(GlobalTensor<Element> a, int i, int j, int ioPitch, DataCopyParams tile) {
        auto x = read_.AllocTensor<Element>();
        DataCopy(x, a[i * kStripe * ioPitch + j * kPanel], tile);
        read_.EnQue(x);
    }
    TQue<QuePosition::VECIN, 2> read_;
    TQue<QuePosition::VECOUT, 1> write_;
    TBuf<TPosition::VECCALC> scratch_, mask_, bounds_;
    static constexpr int q = 4096; // half a transposed tile
    static constexpr int tmp = q;  // 2048 FP32 reduction work elements
    static constexpr int scalars = tmp + 2048;

  public:
    __aicore__ inline void Run(VectorPool &pool, GlobalTensor<Element> a, GlobalTensor<float> work,
                               int pitch, int lane, int lanes, int order, int cut = 0) {
        constexpr int elements = kStripe * kPanel;
        constexpr int halfQ = q / 2;
        pool.InitBuffer(read_, 2, elements * sizeof(Element));
        pool.InitBuffer(write_, 2, elements * sizeof(float));
        pool.InitBuffer(scratch_, elements * sizeof(Element));
        // Each Select repeat consumes 64 FP32 mask bits. Mirror the
        // valid lower half even when the unused upper half is all NaN.
        constexpr int maskWords = kBlock / 8;
        pool.InitBuffer(mask_, 64 * maskWords * sizeof(uint64_t));
        // 160.5 KiB original footprint + 25 KiB of scratch.
        pool.InitBuffer(bounds_, (scalars + 256) * sizeof(float));
        auto b = bounds_.Get<float>();
        Duplicate(b, 0.0f, q);
        Duplicate(b[scalars], 0.0f, 64);
        Duplicate(b[scalars + 32], 3.4e38f, 8);
        auto diagOffsets = bounds_.Get<uint32_t>()[scalars + 128];
        for (int t = 0; t < 64; ++t)
            diagOffsets.SetValue(t, 129 * t * sizeof(float));
        auto upper = mask_.Get<uint64_t>();
        for (int r = 0; r < 64; ++r) {
            upper.SetValue(maskWords * r, ~uint64_t(0) << r);
        }
        Drain<HardEvent::S_V>();
        const int ioPitch = MatrixPitch(pitch);
        const DataCopyParams tile{128, 64 / kBlock, static_cast<uint16_t>((ioPitch - 64) / kBlock), 0};
        // Load order is lane + t*lanes. A nonzero cut always includes
        // the full diagonal. Only strictly off-diagonal tiles can be delayed.
        const int stripes = pitch / kStripe;
        int i = cut < 0 ? 1 - cut : 0, j = lane;
        while (i < stripes && j >= InputSpan(i, cut)) {
            j -= InputSpan(i, cut);
            ++i;
        }
        if (i < stripes)
            Fetch(a, i, InputColumn(i, j, cut), ioPitch, tile);
        while (i < stripes) {
            int di = i, dj = j + lanes;
            while (di < stripes && dj >= InputSpan(di, cut)) {
                dj -= InputSpan(di, cut);
                ++di;
            }
            if (di < stripes)
                Fetch(a, di, InputColumn(di, dj, cut), ioPitch, tile);
            j = InputColumn(i, j, cut);
            auto x = read_.DeQue<Element>();
            auto y = scratch_.Get<Element>();
            uint64_t src[16], dst[16];
            // Two adjacent blocks per FP32 output row. A repeat reads 16 rows.
            constexpr int parts = 16 / kBlock;
            for (int c = 0; c < 64; c += kBlock) {
#pragma unroll
                for (int t = 0; t < 16; ++t) {
                    src[t] = (uint64_t)x[t * 64 + c].GetPhyAddr();
                    dst[t] = (uint64_t)y[(t / parts + c) * 128 + (t % parts) * kBlock].GetPhyAddr();
                }
                TransDataTo5HD<Element>(dst, src, {false, false, 8, parts, 16 * 64 / kBlock});
            }
            PipeBarrier<PIPE_V>();
            if (j >= 2 * i) {
                const int offset = (j & 1) * kPanel;
                Select(y[offset], upper, y[offset], x[offset * kPanel], SELMODE::VSEL_TENSOR_TENSOR_MODE,
                       64, 64, {1, 1, 1, 128 / kBlock, 128 / kBlock, 64 / kBlock});
                PipeBarrier<PIPE_V>();
            }
            // For the second half of a diagonal stripe, the first
            // 64 transposed columns are unused (potential upper NaNs).
            if (j == 2 * i + 1) {
                Duplicate(y, 0.0f, 64, 64, 1, 16);
                PipeBarrier<PIPE_V>();
            }
            // The first accumulator is nonpositive. The second tracks
            // positive correlations. Process diagonal stripes after copying W
            // so the positive maximum excludes the actual diagonal.
            const bool distant = j < 2 * i;
#pragma unroll
            for (int v = 0; v < elements; v += halfQ) {
                Min(b, b, y[v], halfQ);
                if (distant)
                    Max(b[halfQ], b[halfQ], y[v], halfQ);
                PipeBarrier<PIPE_V>();
            }
            if (j >= 2 * i && j * 64 < order) {
                const int valid = min(64, order - j * 64);
                auto diag = b[scalars + 64];
                Gather(diag, y[(j & 1) * 64], diagOffsets, 0, 64);
                PipeBarrier<PIPE_V>();
                ReduceMax(b[scalars + 16], diag, b[tmp], valid, false);
                PipeBarrier<PIPE_V>();
                Max(b[scalars + 8], b[scalars + 8], b[scalars + 16], 1);
                PipeBarrier<PIPE_V>();
                ReduceMin(b[scalars + 24], diag, b[tmp], valid, false);
                PipeBarrier<PIPE_V>();
                Min(b[scalars + 32], b[scalars + 32], b[scalars + 24], 1);
                PipeBarrier<PIPE_V>();
            }
            read_.FreeTensor(x);
            auto z = write_.AllocTensor<float>();
            Muls(z, y, -1.0f, elements);
            write_.EnQue(z);
            z = write_.DeQue<float>();
            DataCopy(work[StripeIndex(j * kPanel, i * kStripe, pitch)], z, elements);
            write_.FreeTensor(z);
            if (!distant) {
                // The real diagonal is already in W. Mask it in the local
                // copy only, then include both halves of this stripe.
                PipeBarrier<PIPE_V>();
                const int base = (j & 1) * 64;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    uint64_t m[2] = {uint64_t(1) << t, 0};
                    Duplicate(y[base + t * 128], 0.f, m, 8, 1, 129);
                }
                PipeBarrier<PIPE_V>();
#pragma unroll
                for (int v = 0; v < elements; v += halfQ) {
                    Max(b[halfQ], b[halfQ], y[v], halfQ);
                    PipeBarrier<PIPE_V>();
                }
            }
            i = di;
            j = dj;
        }
        ReduceMin(b[scalars], b, b[tmp], halfQ, false);
        PipeBarrier<PIPE_V>();
        ReduceMax(b[scalars + 40], b[halfQ], b[tmp], halfQ, false);
        // In each part of a streamed input, inspect the mean half-range
        // over the 2048 positions in this lane's reduction. Each statistic
        // is nonnegative and no larger than the maximum absolute entry.
        const bool streaming = cut && order >= 6144;
        if (streaming) {
            PipeBarrier<PIPE_V>();
            Sub(b, b[halfQ], b, halfQ);
            PipeBarrier<PIPE_V>();
            ReduceSum(b[scalars + 48], b, b[tmp], halfQ);
        }
        uint64_t noVal[2] = {0xfe, 0};
        PipeBarrier<PIPE_V>();
        Duplicate(b[scalars], 0.0f, noVal, 2, 1, 1);
        const int off = BoundsIndex(pitch, lanes / 2);
        if (cut < 0) {
            Drain<HardEvent::V_MTE2>();
            DataCopy(b, work[off + 8 * lane], 8);
            Drain<HardEvent::MTE2_V>();
            Min(b[scalars], b[scalars], b, 8);
        }
        Drain<HardEvent::V_S>();
        const float high = b.GetValue(scalars + 40);
        b.SetValue(scalars + 1, cut < 0 ? max(high, b.GetValue(1)) : high);
        if (streaming) {
            const float width = b.GetValue(scalars + 48) * (1.f / 4096.f);
            b.SetValue(scalars + 2, width);
            b.SetValue(scalars + 3, cut < 0 ? b.GetValue(2) : 0.f);
        }
        Drain<HardEvent::S_MTE3>();
        DataCopy(work[off + 8 * lane], b[scalars], 8);
        if (cut >= 0) {
            DataCopy(work[off + 8 * (lanes + lane)], b[scalars + 8], 8);
            DataCopy(work[off + 8 * (2 * lanes + lane)], b[scalars + 32], 8);
        }
        // Drain MTE3 before the same UB is reused by the panel and output.
        Drain<HardEvent::MTE3_V>();
    }
    // After the full input collective and before the first solve, scale
    // -A by 2^20. All retained FP32 factors become 1024*U, which keeps
    // the small residual digit away from FP16 underflow. This path never
    // has pending streamed input. Each half stripe has exactly one writer.
    __aicore__ __attribute__((noinline)) void Boost(GlobalTensor<float> work, int pitch,
                                                  int lane, int lanes) {
        constexpr int size = 64 * kStripe;
        int first = lane;
        for (int c = 0; c < pitch / kStripe; ++c) {
            for (; first < 2 * (c + 1); first += lanes) {
                const int at = StripeIndex(64 * first, 128 * c, pitch);
                auto x = read_.AllocTensor<float>();
                DataCopy(x, work[at], size);
                read_.EnQue(x);
                x = read_.DeQue<float>();
                auto y = write_.AllocTensor<float>();
                Muls(y, x, 1048576.f, size);
                read_.FreeTensor(x);
                write_.EnQue(y);
                y = write_.DeQue<float>();
                DataCopy(work[at], y, size);
                write_.FreeTensor(y);
            }
            first -= 2 * (c + 1);
        }
        Drain<HardEvent::MTE3_V>();
    }

    // Round W to the grid of the FP16 high product and accumulate
    // its exact initial residual with the low-order contributions.
    __aicore__ __attribute__((noinline)) void Snap(GlobalTensor<float> work, int pitch, int id, int lanes, float scale) {
        // scale is (1.5 * 2^23) / q for binary q. W uses spacing 1/q^2.
        const float shift = scale * (scale / 12582912.f);
        constexpr int size = 64 * 128;
        for (int r = 2; r < pitch / 128; r++) {
            for (int c = r + id; c < pitch / 128; c += lanes) {
                const int off = CorrectionIndex(r * 128, c * 128, pitch);
                const int at = StripeIndex(r * 128, c * 128, pitch);
                for (int j = 0; j < 2; ++j) {
                    auto x = read_.AllocTensor<float>();
                    DataCopy(x, work[at+j*size], size);
                    read_.EnQue(x);
                    x = read_.DeQue<float>();
                    auto h = write_.AllocTensor<float>();
                    auto e = write_.AllocTensor<float>();
                    Adds(h, x, shift, size);
                    PipeBarrier<PIPE_V>();
                    Adds(h, h, -shift, size);
                    PipeBarrier<PIPE_V>();
                    Sub(e, x, h, size);
                    read_.FreeTensor(x);
                    write_.EnQue(h);
                    h = write_.DeQue<float>();
                    write_.EnQue(e);
                    e = write_.DeQue<float>();
                    DataCopy(work[at+j*size], h, size);
                    DataCopy(work[off+j*size], e, size);
                    write_.FreeTensor(h);
                    write_.FreeTensor(e);
                }
            }
        }
        Drain<HardEvent::MTE3_V>();
    }

    // Every lane reduces the same immutable partials after collective 2.
    // Only an odd lane publishes to its paired AIC before the first 3.
    __aicore__ inline int SelectMode(GlobalTensor<float> work, int pitch, int id, int cores, int order,
                                     float &pivotGuard, float &gridShift) {
        auto b = bounds_.Get<float>();
        const int n = 16 * cores;
        DataCopy(b, work[BoundsIndex(pitch, cores)], n * 3);
        Drain<HardEvent::MTE2_V>();
        ReduceMax(b[scalars + 40], b, b[tmp], n, false);
        PipeBarrier<PIPE_V>();
        ReduceMin(b[scalars], b, b[tmp], n, false);
        PipeBarrier<PIPE_V>();
        ReduceMax(b[scalars + 8], b[n], b[tmp], n, false);
        PipeBarrier<PIPE_V>();
        ReduceMin(b[scalars + 32], b[2 * n], b[tmp], n, false);
        Drain<HardEvent::V_S>();
        const float floorDiag = b.GetValue(scalars + 32);
        const float lo = b.GetValue(scalars);
        const float hi = b.GetValue(scalars + 8);
        // Conservative dispatch. A chosen path is immutable from
        // the first panel on, including all prefetches.
        const bool eligible =
            hi <= 8.0f * floorDiag && floorDiag >= 256.0f && hi <= 262144.0f && lo >= 0.0f;
        const bool scaled = hi < 0.25f || hi > 8.0f || hi > 64.0f * floorDiag;
        const float peak = max(-lo, b.GetValue(scalars + 40));
        const bool correlated = peak * peak * float(order) > 9.0f * hi * hi;
        // Large, coherent off-diagonal terms can leave a tiny difference
        // even when the squared pivots are not small.
        const bool cancellation = peak > 1.f && 4.f * peak > hi;
        const bool signedGrid = lo < 0.f && hi > 32.f && hi <= 1.5f * float(order)
                              && hi <= 1.6f * floorDiag && peak * peak * float(order) <= 25.f * hi * hi;
        // Require a broad distribution of both signs on every lane
        // in both segments. Missing or concentrated data use the full pair.
        bool dispersed = order >= 6144 && hi <= 2.25f && hi <= 1.15f * floorDiag
                         && lo < 0.f && !correlated && -2.f * lo >= peak
                         && 2.f * b.GetValue(scalars + 40) >= peak;
        // Higher energy than the short two-row representation. Keep
        // the three-term correction over part of the workload.
        bool blended = order >= 6144 && hi <= 1.5f && hi >= .5f && hi <= 1.25f * floorDiag
                       && lo < 0.f && correlated && -2.f * lo >= peak
                       && 2.f * b.GetValue(scalars + 40) >= peak;
        if (dispersed || blended) {
            float small = peak, large = 0.f;
            for (int i = 0; i < n; i += 8) {
                const float x = b.GetValue(i + 2), y = b.GetValue(i + 3);
                small = min(small, min(x, y));
                large = max(large, max(x, y));
            }
            blended = blended && small >= .40625f * peak && large <= .59375f * peak &&
                      small * small * float(order) >= 3.25f * hi * hi &&
                      large * large * float(order) <= 7.25f * hi * hi;
            dispersed = dispersed && small >= .375f * peak && large <= .625f * peak &&
                        small * small * float(order) >= 1.25f * hi * hi &&
                        large * large * float(order) <= 2.125f * hi * hi;
        }
        // Coherent panels can make the projection error of the rotated
        // pair add with one sign. Large diagonal variation or a one-sided
        // peak is a reason to retain both cross products instead.
        const bool unbalanced = hi > 1.25f * floorDiag || -lo < .75f * peak
                               || b.GetValue(scalars + 40) < .75f * peak;
        // A small negative rank-one update to a nearly uniform diagonal
        // can leave every individual off-diagonal small and still cause
        // a large late pivot loss. Tighten the check in this regime.
        const bool flat = lo < 0.f && hi <= 1.125f * floorDiag &&
                          peak * float(order) >= .75f * floorDiag &&
                          2.f * peak * peak * float(order) <= hi * hi;
        // A large coherent low-rank component can leave a near-zero
        // signed entry behind a run of positively correlated products.
        const bool narrowGrid = order > 256 && !scaled && lo < 0.f && hi <= 2.5f * floorDiag
                              && peak * peak * float(order) > 48.f * hi * hi
                              && (peak <= .25f * hi || (peak <= .375f * hi &&
                                  min(-lo, b.GetValue(scalars + 40)) >= .75f * peak));
        const int mode = peak == 0.f                                ? kFull
                         : signedGrid || narrowGrid                 ? kGrid
                         : !eligible && (hi > 32.f || cancellation) ? kAccurate
                         : order <= 256                             ? kFull
                         : eligible                                 ? kCompact
                         : scaled                                   ? kFull
                         : lo >= 0.f                                ? kThree
                         : blended                                  ? kBlended
                         : correlated                               ? kThree
                         : dispersed                                ? kShort
                         : unbalanced                               ? kThree
                                                                    : kRotated;
        // A smaller relative pivot is tolerable only for moderate,
        // balanced inputs with dispersed small off-diagonal terms.
        pivotGuard = hi <= 2.25f && hi >= .5f && hi <= 1.6f * floorDiag && 5.f * peak <= hi ? 16.f : 8.f;
        if (flat)
            pivotGuard = 1.0078125f;
        if (mode == kGrid)
            pivotGuard = narrowGrid ? 8.f : 3.2f;
        // Bound |U(i,j)| by the column norm sqrt(Ajj). Choose a
        // binary grid such that its signed integer code fits 11 bits.
        gridShift = hi <= 4.f ? 12288.f : hi <= 16.f ? 24576.f :
                    hi <= 16384.f ? 786432.f : hi <= 65536.f ? 1572864.f : 3145728.f;
        if (!(id & 1))
            return mode;
        Duplicate(b[scalars + 16], float(mode), 8);
        Drain<HardEvent::V_MTE3>();
        DataCopy(work[ModeIndex(pitch, cores, id / 2)], b[scalars + 16], 8);
        Drain<HardEvent::MTE3_V>();
        return mode;
    }
};

// Each even AIV owns one private FP32 inverse slot for its paired AIC.
// Lane zero publishes U_kk and tracks the smallest valid squared pivot.
class Panel {
    static constexpr int stride = kPanel; // one FP32 vector per row
    static constexpr int blocks = stride / 8;
    static constexpr int scales = 512; // after 64 contiguous 8-float broadcasts
    TQue<QuePosition::VECIN, 1> read_;
    TBuf<TPosition::VECCALC> tmp_, diagonal_, offsets_, mask_, minPivot_;
    GlobalTensor<float> work_;
    GlobalTensor<Element> factor_;
    int order_, pitch_, lane_;

    // One vector repeat selects the diagonal in each group of eight rows.
    // Adjacent repeats start eight rows and one 32-byte block apart.
    __aicore__ inline void SetDiagonal(LocalTensor<float> x, int start, float value) {
        for (int r = start; r < start + 8 && r < kPanel; ++r) {
            uint64_t bit[2] = {uint64_t(1) << (r & 7), 0};
            Duplicate(x[r * stride + (r & ~7)], value, bit, 1 + (63 - r) / 8, 1, stride + 1);
        }
    }

    // Initially X=-S, with S=L L^T and pivots D_j=L_jj^2.
    // The division writes into a disjoint buffer. Leave its diagonal at
    // +2 while using -X[j,r] as the update multiplier. The entry X[r,j]
    // becomes -X[j,r], starting column j of the inverse. Completed d
    // positions are never touched by a later step. Restore +1 and multiply
    // each row by sqrt(D_j). Upper and lower now hold L^T and L^{-1} D.
    // For a grid replay or direct signed grid, unit holds a running sum
    // of elimination updates. Add each original row just before its pivot
    // so a large diagonal never absorbs dozens of small increments.
    template <bool Rebase>
    __aicore__ inline void Factor64(LocalTensor<float> x, LocalTensor<float> coeff,
                                    LocalTensor<float> unit) {
        auto d = coeff[scales];
        auto scale = coeff[scales + 512];
        Duplicate(unit, Rebase ? 0.f : 2.f, 4096);
#pragma clang loop unroll_count(4)
        for (int j = 0; j < kPanel; ++j) {
            auto row = x[j * stride];
            auto norm = unit[j * stride];
            if constexpr (Rebase)
                Add(row, row, norm, 64);
            Brcb(coeff, row, 8, {1, 8});
            uint64_t keep[2] = {~(uint64_t(1) << j), 0};
            Div(norm, row, coeff[j * 8], keep, 1, {1, 1, 0, 8, 8, 0});
            if constexpr (Rebase) {
                uint64_t one[2] = {uint64_t(1) << j, 0};
                Duplicate(norm, 2.f, one, 1, 1, 8);
            }
            Muls(d[j * 8], coeff[j * 8], -1.f, 8 * (64 - j));
            if (j < 63) {
                auto acc = Rebase ? unit : x;
                MulAddDst(acc[(j + 1) * stride], norm, d[8 * (j + 1)], 64, 63 - j, {1, 1, 0, blocks, 0, 1});
            }
        }
        SetDiagonal(unit, 0, 1.f);
        Sqrt(scale, d, 512);
        Mul(unit, unit, scale, 64, 64, {1, 1, 0, blocks, blocks, 1});
    }

  public:
    __aicore__ inline void Init(VectorPool &pool, GlobalTensor<float> work, GlobalTensor<Element> factor,
                                int order, int pitch, int lane) {
        work_ = work;
        factor_ = factor;
        pitch_ = pitch;
        order_ = order;
        lane_ = lane;
        // Odd lanes only split U and stream L. Never reserve or touch
        // inverse-panel buffers on them. Run and PublishPivot already
        // exclude all odd lanes before dereferencing a panel buffer.
        if (lane & 1)
            return;
        pool.InitBuffer(read_, 1, stride * 64 * sizeof(float));
        pool.InitBuffer(tmp_, 2048 * sizeof(float));
        pool.InitBuffer(minPivot_, 16 * sizeof(float));
        if (lane_ == 0)
            Duplicate(minPivot_.Get<float>(), 3.0e38f, 16);
        pool.InitBuffer(diagonal_, stride * 64 * sizeof(Element));
        pool.InitBuffer(offsets_, 64 * sizeof(uint32_t));
        pool.InitBuffer(mask_, 64 * sizeof(uint64_t));
        auto offsets = offsets_.Get<uint32_t>();
        auto lower = mask_.Get<uint64_t>();
        for (int j = 0; j < kPanel; ++j) {
            lower.SetValue(j, ~uint64_t(0) >> (63 - j));
            offsets.SetValue(j, j * 32); // Gather uses byte offsets
        }
        Drain<HardEvent::S_V>();
    }

    __aicore__ inline void PublishPivot(int cores) {
        if (lane_ != 0)
            return;
        Drain<HardEvent::V_MTE3>();
        DataCopy(work_[BoundsIndex(pitch_, cores) + 32 * cores], minPivot_.Get<float>(), 8);
    }
    template <class Output>
    __aicore__ inline void Run(int k, int cores, Output &out, GlobalTensor<float> a, bool grid = false) {
        if (lane_ & 1)
            return;
        // Only a lane with an active Solve needs a private inverse.
        // Lane 0 always factors the diagonal and publishes U, even on the tail.
        if (lane_) {
            const int tail = k + kPanel;
            const int slot = FirstStripeOffset(tail / kPanel, lane_ / 2, cores);
            if (tail >= order_ || (tail & ~127) + slot * kStripe >= pitch_) {
                out.PrefetchAt(k, a);
                return;
            }
        }
        auto x = read_.AllocTensor<float>();
        DataCopy(x, work_[StripeIndex(k, k, pitch_)], DataCopyParams{64, 8, 8, blocks - 8});
        read_.EnQue(x);
        out.PrefetchAt(k, a);
        x = read_.DeQue<float>();
        if (grid && k >= 256) {
            auto corr = diagonal_.Get<float>();
            Drain<HardEvent::V_MTE2>();
            DataCopy(corr, work_[CorrectionIndex(k, k, pitch_)], DataCopyParams{64, 8, 8, 0});
            Drain<HardEvent::MTE2_V>();
            Add(x, x, corr, 4096);
            PipeBarrier<PIPE_V>();
        }
        if (order_ - k < kPanel)
            SetDiagonal(x, order_ - k, -1.0f);
        auto coeff = tmp_.Get<float>();
        auto unit = diagonal_.Get<float>();
        if (grid)
            Factor64<true>(x, coeff, unit);
        else
            Factor64<false>(x, coeff, unit);
        if (lane_ == 0) {
            // d holds 8 identical copies of each positive pivot, in
            // squared units. Padded virtual pivots are excluded.
            auto p = minPivot_.Get<float>();
            PipeBarrier<PIPE_V>();
            ReduceMin(p[8], coeff[scales], coeff, min(64, order_ - k) * 8, false);
            PipeBarrier<PIPE_V>();
            Min(p, p, p[8], 1);
            auto y = unit;
            Drain<HardEvent::V_MTE3>();
            DataCopy(factor_[StripeIndex(k, k, pitch_)], y,
                     DataCopyParams{64, 64 / kBlock, 0, 64 / kBlock});
        }
        if (k + kPanel < order_) {
            // Divide L^{-1} D column-wise by -D. The paired AIC reads
            // this full-precision -L^{-1} before the slot can be reused.
            auto minusD = coeff[scales + 1024];
            Gather(minusD, coeff[scales], offsets_.Get<uint32_t>(), 0, kPanel);
            Muls(minusD, minusD, -1.0f, kPanel);
            Select(x, mask_.Get<uint64_t>(), unit, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 64, 64,
                   {1, 1, 1, blocks, blocks, 8});
            Div(x, x, minusD, 64, 64, {1, 1, 1, blocks, blocks, 0});
            Drain<HardEvent::V_MTE3>();
            DataCopy(work_[InverseIndex(pitch_, lane_ / 2)], x, DataCopyParams{64, 8, blocks - 8, 0});
        }
        Drain<HardEvent::MTE3_V>();
        read_.FreeTensor(x);
    }
};

// Each odd endpoint splits only the stripes released by its paired FIX/8.
// Both representations use the same per-panel column assignment.
class SplitPanel {
    static constexpr int elems = 32 * kStripe;
    TQue<QuePosition::VECIN, 1> input_;
    TQue<QuePosition::VECOUT, 1> out_;
    TBuf<TPosition::VECCALC> tmp_;
    GlobalTensor<float> raw_;
    GlobalTensor<half> compact_, paired_, lo_;
    int pitch_;
    TBuf<TPosition::VECCALC> rowAngles_;
    // All operands use the same coordinates at a given K. Vary the
    // coordinates across 128 rows to avoid repeating the very same
    // FP16 rounding for aligned columns. The permutation is bijective.
    __aicore__ __attribute__((noinline)) void InitAngles() {
        auto a = tmp_.Get<float>();
        auto inv = a[256], one = a[512];
        auto coeff = rowAngles_.Get<float>();
        for (int i = 0; i < 256; ++i)
            a.SetValue(i, float(((i >> 1) * 37) & 127));
        Drain<HardEvent::S_V>();
        Muls(a, a, 0.00275f / 128.f, 256);
        Duplicate(one, 1.0f, 256);
        PipeBarrier<PIPE_V>();
        Adds(a, a, 0.9925f, 256);
        PipeBarrier<PIPE_V>();
        Mul(inv, a, a, 256);
        Brcb(coeff, a, 32, {1, 8});
        PipeBarrier<PIPE_V>();
        Muls(inv, inv, -1.f, 256);
        PipeBarrier<PIPE_V>();
        // A small change to the norm of the coding basis balances the
        // positive quadratic contribution of the orthogonal component.
        Adds(inv, inv, 1.00000250339508f, 256);
        PipeBarrier<PIPE_V>();
        Sqrt(inv, inv, 256);
        PipeBarrier<PIPE_V>();
        Div(inv, one, inv, 256);
        PipeBarrier<PIPE_V>();
        Brcb(coeff[2048], inv, 32, {1, 8});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ __attribute__((noinline)) void Rotated(LocalTensor<half> h, LocalTensor<float> x,
                                                    LocalTensor<float> t, int row) {
        // alpha*H + beta*C approximates X. Each K row uses the
        // same basis in both columns. Its squared norm is
        // 1 + 21*2^-23, so the projected product has a
        // small negative bias before the normal term is added.
        auto alpha = rowAngles_.Get<float>()[row * 16];
        auto invBeta = alpha[2048];
        Mul(t, x, alpha, 64, 64, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        Cast(h, t, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
        Cast(t, h, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
        Mul(t, t, alpha, 64, 64, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        Sub(t, x, t, elems);
        PipeBarrier<PIPE_V>();
        Mul(t, t, invBeta, 64, 64, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        Cast(h[elems], t, RoundMode::CAST_RINT, elems);
    }

    // The first 128 lanes hold v = sqrt(32) * mean. Quantize the
    // projection, then feed the remaining projection into the next rotation.
    __aicore__ inline void MeanStep(LocalTensor<half> h, LocalTensor<float> v, float c, float invS) {
        auto tmp = v[128];
        Muls(tmp, v, c, 128);
        PipeBarrier<PIPE_V>();
        Cast(h, tmp, RoundMode::CAST_RINT, 128);
        PipeBarrier<PIPE_V>();
        Cast(tmp, h, RoundMode::CAST_NONE, 128);
        PipeBarrier<PIPE_V>();
        Axpy(v, tmp, -c, 128);
        PipeBarrier<PIPE_V>();
        Muls(v, v, invS, 128);
        PipeBarrier<PIPE_V>();
    }

    // Independent groups [r,r+8,r+16,r+24] share a correction coordinate.
    // z starts at zero. Axpy updates the consumed part of d in-place.
    template <bool First = false, int width = 8 * kStripe>
    __aicore__ inline void DetailStep(LocalTensor<half> h, LocalTensor<float> d, LocalTensor<float> tmp,
                                      float c, float s, float invS) {
        auto z = tmp[width];
        Muls(tmp, d, c, width);
        PipeBarrier<PIPE_V>();
        if constexpr (!First) {
            Axpy(tmp, z, -s, width);
            PipeBarrier<PIPE_V>();
        }
        Cast(h, tmp, RoundMode::CAST_RINT, width);
        PipeBarrier<PIPE_V>();
        Cast(tmp, h, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
        Axpy(d, tmp, -c, width);
        PipeBarrier<PIPE_V>();
        Muls(z, d, invS, width);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Compact(LocalTensor<half> h, LocalTensor<float> x, LocalTensor<float> t,
                                   int block) {
        // A balanced FP32 reduction over 32 rows. The two Sub instructions
        // subtract the column means from each of the 32 rows.
        Add(t, x, x[2048], 2048);
        PipeBarrier<PIPE_V>();
        Add(t, t, t[1024], 1024);
        PipeBarrier<PIPE_V>();
        Add(t, t, t[512], 512);
        PipeBarrier<PIPE_V>();
        Add(t, t, t[256], 256);
        PipeBarrier<PIPE_V>();
        Add(t, t, t[128], 128);
        PipeBarrier<PIPE_V>();
        Muls(t, t, 0.03125f, 128);
        PipeBarrier<PIPE_V>();
        Sub(x, x, t, 64, 32, {1, 1, 1, 16, 16, 0});
        Sub(x[64], x[64], t[64], 64, 32, {1, 1, 1, 16, 16, 0});
        PipeBarrier<PIPE_V>();
        // A 32-row chunk becomes 32 detail rows, 8 correction rows,
        // and either 3 or 2 rows for the mean. (43+43+42)*4 = 512.
        Muls(t, t, 5.65685424949f, 128);
        PipeBarrier<PIPE_V>();
        if (ChunkRows(block % 3) == 43) {
            MeanStep(h[40 * 128], t, 0.962888358015f, 3.705075954057f);
            MeanStep(h[41 * 128], t, 0.993423248168f, 8.733624454148f);
            Cast(h[42 * 128], t, RoundMode::CAST_RINT, 128);
        } else {
            MeanStep(h[40 * 128], t, 0.994107358387f, 9.225092250923f);
            Cast(h[41 * 128], t, RoundMode::CAST_RINT, 128);
        }
        PipeBarrier<PIPE_V>();
        // The four s values increase down the chain. In FP32 compute
        // h=RN16(c*d-s*z) and z'=(d-c*h)/s, with c^2+s^2=1 in real arithmetic.
        DetailStep<true>(h, x, t, 0.999692631130f, 0.024792000000f, 40.335592126492f);
        DetailStep(h[1024], x[1024], t, 0.997070578661f, 0.076487000000f, 13.074117170238f);
        DetailStep(h[2048], x[2048], t, 0.976644638893f, 0.214861000000f, 4.654171766863f);
        DetailStep(h[3072], x[3072], t, 0.869262950723f, 0.494350000000f, 2.022858298776f);
        Cast(h[4096], t[1024], RoundMode::CAST_RINT, 1024);
    }

  public:
    __aicore__ inline void Init(VectorPool &pool, GM_ADDR panels, GM_ADDR schur, int pitch, int mode) {
        pitch_ = pitch;
        auto ptr = reinterpret_cast<__gm__ float *>(panels);
        auto shadows = reinterpret_cast<__gm__ half *>(ptr);
        raw_.SetGlobalBuffer(ptr);
        compact_.SetGlobalBuffer(shadows);
        auto tp = reinterpret_cast<__gm__ half *>(schur);
        paired_.SetGlobalBuffer(tp);
        lo_.SetGlobalBuffer(tp + 128 * 128);
        pool.InitBuffer(input_, 1, elems * sizeof(float));
        pool.InitBuffer(out_, 1, 2 * elems * sizeof(half));
        pool.InitBuffer(tmp_, elems * sizeof(float));
        if (mode == kRotated || mode == kBlended) {
            pool.InitBuffer(rowAngles_, 4096 * sizeof(float));
            InitAngles();
        }
    }
    // Use both triangles in the dedicated scratch area. G is on a binary grid,
    // H=RN16(X-G), T=RN16(128*(X-G-H)), B=RN16(X/128).
    // AIVs publish all four before the corresponding 3 -> 5.
    __aicore__ __attribute__((noinline)) void SplitGrid(int k, int lane, int lanes,
                                                            GM_ADDR storage, float shift) {
        const int first = k / 128 + 2;
        lane = (lane + lanes - first % lanes) % lanes;
        GlobalTensor<half> grid;
        grid.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(storage));
        for (int col = (first + lane) * 128; col < pitch_; col += lanes * 128) {
            for (int row = k; row < k + 64; row += 32) {
                auto x = input_.AllocTensor<float>();
                DataCopy(x, raw_[StripeIndex(row, col, pitch_)], elems);
                input_.EnQue(x);
                x = input_.DeQue<float>();
                auto pair = out_.AllocTensor<half>();
                auto z = tmp_.Get<float>();
                Adds(z, x, shift, elems);
                PipeBarrier<PIPE_V>();
                Adds(z, z, -shift, elems);
                PipeBarrier<PIPE_V>();
                Cast(pair, z, RoundMode::CAST_RINT, elems);
                PipeBarrier<PIPE_V>();
                Sub(z, x, z, elems);
                PipeBarrier<PIPE_V>();
                Cast(pair[elems], z, RoundMode::CAST_RINT, elems);
                Drain<HardEvent::V_MTE3>();
                DataCopy(grid[GridIndex(row, col, pitch_, 0)], pair, elems);
                DataCopy(grid[GridIndex(row, col, pitch_, 1)], pair[elems], elems);
                Muls(x, x, 1.f / 128.f, elems);
                PipeBarrier<PIPE_V>();
                Drain<HardEvent::MTE3_V>();
                Cast(pair, x, RoundMode::CAST_RINT, elems);
                PipeBarrier<PIPE_V>();
                Cast(x, pair[elems], RoundMode::CAST_NONE, elems);
                PipeBarrier<PIPE_V>();
                Sub(z, z, x, elems);
                PipeBarrier<PIPE_V>();
                Muls(z, z, 128.f, elems);
                PipeBarrier<PIPE_V>();
                Cast(pair[elems], z, RoundMode::CAST_RINT, elems);
                input_.FreeTensor(x);
                out_.EnQue(pair);
                pair = out_.DeQue<half>();
                DataCopy(grid[GridIndex(row, col, pitch_, 2)], pair, elems);
                DataCopy(grid[GridIndex(row, col, pitch_, 3)], pair[elems], elems);
                out_.FreeTensor(pair);
            }
        }
    }

    __aicore__ inline void Run(int k, int lane, int lanes, int mode) {
        const int first = k / 128 + 2;
        // For every selected column, col/128 % lanes equals the physical AIC.
        lane = (lane + lanes - first % lanes) % lanes;
        for (int col = (first + lane) * 128; col < pitch_; col += lanes * 128) {
            for (int j = 0; j < 2; ++j) {
                const int off = StripeIndex(k + 32 * j, col, pitch_);
                auto x = input_.AllocTensor<float>();
                DataCopy(x, raw_[off], elems);
                input_.EnQue(x);
                x = input_.DeQue<float>();
                auto h = out_.AllocTensor<half>();
                auto t = tmp_.Get<float>();

                if (mode == kCompact) {
                    Compact(h, x, t, k / 128);
                } else if (mode == kShort) {
                    // Pair the first 16 rows with the next 16. Both columns
                    // of a dot product use the identical sequence of rotations.
                    DetailStep<true, 2048>(h, x, t, 0.999199679744f, 0.04f, 25.0f);
                    DetailStep<false, 2048>(h[2048], x[2048], t, 0.953939201417f, 0.30f, 3.333333333333f);
                    Cast(h[4096], t[2048], RoundMode::CAST_RINT, 2048);
                } else {
                    // Every source column feeding a late target needs
                    // H and R. Before the last K groups these columns
                    // can also feed an earlier row in rotated form.
                    const bool tail = mode == kBlended && !UsePair(mode, col / 128, pitch_);
                    const bool both = tail && UsePair(mode, first, pitch_);
                    if (mode == kThree || tail) {
                        Cast(h, x, RoundMode::CAST_RINT, elems);
                        PipeBarrier<PIPE_V>();
                        Cast(t, h, RoundMode::CAST_NONE, elems);
                        PipeBarrier<PIPE_V>();
                        Sub(t, x, t, elems);
                        PipeBarrier<PIPE_V>();
                        Cast(h[elems], t, RoundMode::CAST_RINT, elems);
                    }
                    if (both) {
                        Drain<HardEvent::V_MTE3>();
                        const int dst = ShadowIndex(k & ~127, col, pitch_) + ((k & 127) + 32 * j) * 128;
                        DataCopy(compact_[dst], h, elems);
                        DataCopy(compact_[dst + 128 * 128], h[elems], elems);
                        Drain<HardEvent::MTE3_V>();
                    }
                    if (mode == kRotated || (mode == kBlended && (!tail || both)))
                        Rotated(h, x, t, (k & 127) + 32 * j);
                }
                if (mode == kCompact && k % 384 == 0 && !j)
                    Duplicate(h[44 * 128], half(0.f), kSeedRows * 128);
                input_.FreeTensor(x);
                out_.EnQue(h);
                h = out_.DeQue<half>();
                if (mode == kCompact) {
                    const int block = k / 128, r = block % 3;
                    const int base = ShadowIndex((block - r) * 128, col, pitch_);
                    const int part = (k % 128) / 32 + j;
                    const int rows = ChunkRows(r);
                    if (!r && !part)
                        DataCopy(compact_[base], h[44 * 128], kSeedRows * 128);
                    DataCopy(compact_[base + (ChunkStart(r) + part * rows) * 128], h, rows * 128);
                } else if (mode == kShort) {
                    const int address = ShortIndex(k + 32 * j, col, pitch_);
                    DataCopy(paired_[address], h, 48 * 128);
                } else {
                    const int packed = ShadowIndex(k & ~127, col, pitch_) + ((k & 127) + 32 * j) * 128;
                    if (mode == kBlended && !UsePair(mode, first, pitch_)) {
                        DataCopy(compact_[packed], h, elems);
                        DataCopy(compact_[packed + 128 * 128], h[elems], elems);
                    } else {
                        DataCopy(paired_[packed], h, elems);
                        DataCopy(lo_[packed], h[elems], elems);
                    }
                }
                out_.FreeTensor(h);
            }
        }
    }
};
// Transpose a published U slab to the separate row-major L.
// Mask the diagonal and stream zeros into all strict upper blocks.
class RowOutput {
    TQue<QuePosition::VECIN, 2> read_;
    TQue<QuePosition::VECOUT, 2> write_;
    GlobalTensor<Element> factor_, output_;
    int pitch_, ioPitch_, lane_, lanes_;

    // The output transpose consumes only the upper half of U. Screen its
    // valid off-diagonal elements after the transpose has read the tile.
    // Neutral values are +large for min and 0 for max. Only the
    // strict lower output over the real matrix participates.
    TBuf<TPosition::VECCALC> checks_, strict_;
    static constexpr int span = 2048;
    static constexpr int scratch = 2 * span, status = scratch + 1024;
    int order_;
    bool checking_, energy_;

    __aicore__ inline void Mask(LocalTensor<float> x, int k, int col, float fill) {
        if (col == (k & ~127)) {
            const int offset = k & 64;
            if (offset)
                Duplicate(x, fill, 64, 64, 1, 16);
            Select(x[offset], strict_.Get<uint64_t>(), x[offset], fill, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                   64, 64, {1, 1, 1, 16, 16, 8});
            PipeBarrier<PIPE_V>();
        }
        if (col + 128 > order_) {
            const int count = order_ - col;
            if (count < 64) {
                uint64_t invalid[2] = {~uint64_t(0) << count, 0};
                Duplicate(x, fill, invalid, 64, 1, 16);
                Duplicate(x[64], fill, 64, 64, 1, 16);
            } else {
                uint64_t invalid[2] = {~uint64_t(0) << (count - 64), 0};
                Duplicate(x[64], fill, invalid, 64, 1, 16);
            }
            PipeBarrier<PIPE_V>();
        }
    }
    // Keep these checks after restoring the FP32 output scale. Columns
    // with nearly constant magnitude can produce coherent quantization
    // error even when the average energy of the whole tile is normal.
    // 'x' already holds y^2 in transposed order (128 rows of length 64).
    __aicore__ inline void TrackEnergy(LocalTensor<float> x, int col) {
        auto b = checks_.Get<float>();
        auto sum = b[256], peak = b[384];
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sum, x, 64, 128, 1, 1, 8);
        WholeReduceMax(peak, x, 64, 128, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        // Ignore padded columns when looking for empty or unusually
        // energetic columns. They already contribute zero to the total.
        const int valid = min(128, order_ - col);
        ReduceMin(b[status + 40], sum, b[768], valid, false);
        ReduceMax(b[status + 48], sum, b[1024], valid, false);
        ReduceSum(b[status], sum, b[512], 128);
        Muls(b, sum, 1.75f / 64.f, 128);
        PipeBarrier<PIPE_V>();
        Sub(peak, peak, b, 128);
        if (col + 128 > order_)
            Muls(b[status], b[status], 128.f / float(order_ - col), 1);
        PipeBarrier<PIPE_V>();
        ReduceMin(b[status + 32], peak, b[512], 128, false);
        Muls(b[status + 40], b[status + 40], 1024.f, 1);
        Muls(b[status + 48], b[status + 48], 32.f, 1);
        Min(b[status + 8], b[status + 8], b[status], 1);
        Max(b[status + 16], b[status + 16], b[status], 1);
        PipeBarrier<PIPE_V>();
        Sub(b[status + 40], b[status + 40], b[status], 1);
        Sub(b[status + 48], b[status], b[status + 48], 1);
        Min(b[status + 24], b[status + 24], b[status + 32], 1);
        PipeBarrier<PIPE_V>();
        Min(b[status + 24], b[status + 24], b[status + 40], 1);
        PipeBarrier<PIPE_V>();
        Min(b[status + 24], b[status + 24], b[status + 48], 1);
    }

    __aicore__ inline void Inspect(LocalTensor<float> x, int k, int col) {
        auto b = checks_.Get<float>();
        PipeBarrier<PIPE_V>();
        if (col == (k & ~127) || col + 128 > order_) {
            Mask(x, k, col, 3.0e38f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                Min(b, b, x[i * span], span);
                PipeBarrier<PIPE_V>();
            }
            Mask(x, k, col, 0.0f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                Max(b[span], b[span], x[i * span], span);
                PipeBarrier<PIPE_V>();
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                Min(b, b, x[i * span], span);
                Max(b[span], b[span], x[i * span], span);
                PipeBarrier<PIPE_V>();
            }
        }
    }

  public:
    __aicore__ inline void SetupCheck(VectorPool &pool, int order, bool check, bool track = false) {
        energy_ = track;
        order_ = order;
        checking_ = check;
        pool.InitBuffer(checks_, (status + 64) * sizeof(float));
        pool.InitBuffer(strict_, (lane_ & 1 ? 128 : 64) * sizeof(uint64_t));
        if (lane_ & 1) {
            auto includeDiagonal = strict_.Get<uint64_t>()[64];
            for (int r = 0; r < 64; ++r)
                includeDiagonal.SetValue(r, ~uint64_t(0) >> (63 - r));
            Drain<HardEvent::S_V>();
        }
        if (energy_) {
            auto b = checks_.Get<float>();
            Duplicate(b[status + 8], 3.0e38f, 8);
            Duplicate(b[status + 16], 0.f, 8);
            Duplicate(b[status + 24], 0.f, 8);
        }
        if (!checking_)
            return;
        auto m = strict_.Get<uint64_t>();
        for (int j = 0; j < 64; ++j)
            m.SetValue(j, (~uint64_t(0) << j) << 1);
        Drain<HardEvent::S_V>();
        Duplicate(checks_.Get<float>(), 3.0e38f, span);
        Duplicate(checks_.Get<float>()[span], 0.0f, span);
    }

    __aicore__ inline void PublishEnergy(GlobalTensor<float> work) {
        auto b = checks_.Get<float>();
        Drain<HardEvent::V_S>();
        // A negative minimum rejects this pass in the tile-energy check.
        if (b.GetValue(status + 24) < 0.f)
            b.SetValue(status + 8, -1.f);
        b.SetValue(status + 9, b.GetValue(status + 16));
        Drain<HardEvent::S_MTE3>();
        DataCopy(work[BoundsIndex(pitch_, lanes_ / 2) + 8 * lane_], b[status + 8], 8);
    }

    __aicore__ inline void Publish(GlobalTensor<float> work) {
        auto b = checks_.Get<float>();
        ReduceMin(b[status], b, b[scratch], span, false);
        PipeBarrier<PIPE_V>();
        ReduceMax(b[status + 8], b[span], b[scratch], span, false);
        Drain<HardEvent::V_S>();
        const float low = b.GetValue(status), high = b.GetValue(status + 8);
        // On even endpoints only a negative delayed input rejects the path.
        Duplicate(b[status + 16], (lane_ & 1) || low < 0.0f ? low : 3.0e38f, 8);
        Duplicate(b[status + 24], high, 8);
        Drain<HardEvent::V_MTE3>();
        const int off = BoundsIndex(pitch_, lanes_ / 2);
        DataCopy(work[off + lane_ * 8], b[status + 16], 8);
        DataCopy(work[off + (lanes_ + lane_) * 8], b[status + 24], 8);
    }

    // A few long columns can amplify errors in a signed Gram matrix,
    // even with large, well-balanced pivots. Test the completed factor.
    __aicore__ inline bool RejectGrid(GlobalTensor<float> work, bool narrow) {
        auto b = checks_.Get<float>();
        const int off = BoundsIndex(pitch_, lanes_ / 2);
        DataCopy(b, work[off], 16 * lanes_ + 8);
        Drain<HardEvent::MTE2_V>();
        ReduceMin(b[status], b, b[scratch], 8 * lanes_, false);
        PipeBarrier<PIPE_V>();
        ReduceMax(b[status + 8], b[8 * lanes_], b[scratch], 8 * lanes_, false);
        Drain<HardEvent::V_S>();
        const float h = max(-b.GetValue(status), b.GetValue(status + 8));
        const float minD = b.GetValue(16 * lanes_);
        if (narrow)
            return !(h <= .75f && h * h <= minD && h * h * h * h <= .25f * minD);
        return !(h <= 5.5f && h * h * 16.f <= minD && h * h * h * h <= .65f * minD);
    }

    // These empirical rejection tests are not an error certificate.
    // All AIVs use identical data and order to make the same decision.
    __aicore__ inline int Decide(GlobalTensor<float> work, int mode, float pivotGuard) {
        auto b = checks_.Get<float>();
        const int off = BoundsIndex(pitch_, lanes_ / 2);
        bool fail;
        bool extreme = false;
        if (checking_) {
            DataCopy(b, work[off], 16 * lanes_ + 8);
            Drain<HardEvent::MTE2_V>();
            ReduceMin(b[status], b, b[scratch], 8 * lanes_, false);
            PipeBarrier<PIPE_V>();
            ReduceMax(b[status + 8], b[8 * lanes_], b[scratch], 8 * lanes_, false);
            Drain<HardEvent::V_S>();
            const float low = b.GetValue(status), high = b.GetValue(status + 8);
            const float minD = b.GetValue(16 * lanes_);
            // A large off-diagonal in a completed factor can make
            // the FP32 panel solve itself sensitive to cancellation.
            const float peak = max(-low, high);
            extreme = !(peak * peak * 64.0f <= minD && minD > 0.f);
            fail = !(low >= 0.000244140625f && high <= 2.0f && low * 16.0f >= high &&
                     high * high * float(order_) <= 10.0f * minD);
        } else {
            // For signed paths the input maxima are still available.
            // Small realized pivots can amplify background update errors.
            DataCopy(b, work[off + 8 * lanes_], 8 * lanes_ + 8);
            Drain<HardEvent::MTE2_V>();
            ReduceMax(b[status + 8], b, b[scratch], 8 * lanes_, false);
            Drain<HardEvent::V_S>();
            const float maxA = b.GetValue(status + 8);
            const float minD = b.GetValue(8 * lanes_) * (boost_ ? 1.f / 1048576.f : 1.f);
            fail = mode == kShort ? !(4.f * minD >= 3.f * maxA) : !(8.0f * minD >= maxA);
            if (pivotGuard < 2.f && !(minD * pivotGuard >= maxA))
                fail = extreme = true; // deep replay after an unexpected loss on a flat diagonal
            if (CheckEnergy(mode)) {
                Drain<HardEvent::S_MTE2>();
                DataCopy(b, work[off], 8 * lanes_);
                Drain<HardEvent::MTE2_S>();
                float lo = 3.0e38f, hi = 0.f;
                for (int i = 0; i < lanes_; ++i) {
                    lo = min(lo, b.GetValue(8 * i));
                    hi = max(hi, b.GetValue(8 * i + 1));
                }
                // E = n * mean(U_ij^2) / max A_ii, per source tile.
                if (mode == kShort)
                    fail = fail || !(float(order_) * lo >= 768.f * maxA &&
                                     float(order_) * hi <= 2560.f * maxA);
                else
                    fail = fail || !(minD * 5.75f >= maxA && float(order_) * lo >= 1792.f * maxA &&
                                     float(order_) * hi <= 8960.f * maxA);
            }
        }
        const int next = fail ? (extreme ? kDeepReplay : kReplayed) : 0;
        if (fail && (lane_ & 1)) {
            Duplicate(b[status + 32], float(next), 8);
            Drain<HardEvent::V_MTE3>();
            DataCopy(work[ModeIndex(pitch_, lanes_ / 2, lane_ / 2)], b[status + 32], 8);
        }
        return next;
    }

    __aicore__ inline void Init(VectorPool &pool, GlobalTensor<Element> factor,
                                GlobalTensor<Element> output, int pitch, int lane, int lanes) {
        factor_ = factor;
        output_ = output;
        pitch_ = pitch;
        ioPitch_ = MatrixPitch(pitch);
        lane_ = lane;
        lanes_ = lanes;
        pool.InitBuffer(read_, (lane & 1) ? 1 : 2, 64 * 128 * sizeof(Element));
        pool.InitBuffer(write_, (lane & 1) ? 1 : 2, 64 * 128 * sizeof(Element));
    }

    bool boost_ = false;
    int lateRow_, lateHalf_;
    int at1_, at2_;
    __aicore__ inline void PrefetchAt(int k, GlobalTensor<float> a) {
        if (lateRow_ && k + 64 < order_) {
            at1_ = FetchLater(a);
            at2_ = at1_ >= 0 && k < kDoubleEpochs * kPanel ? FetchLater(a) : -1;
        }
    }
    __aicore__ inline void Finish(GlobalTensor<float> work) {
        if (at1_ >= 0)
            DoLater(work, at1_);
        if (at2_ >= 0)
            DoLater(work, at2_);
    }
    __aicore__ inline void StartLater(int cut, bool boost) {
        boost_ = boost;
        lateRow_ = cut;
        lateHalf_ = lane_ / 2;
    }
    // Each even endpoint prefetches one or two 64x128 patches. Finish
    // runs between 3 and 8. Its MTE3 precedes the next paired 3, then
    // the collective 5. The host checks the deadline of the last half.
    __aicore__ inline int FetchLater(GlobalTensor<float> a) {
        const int n = pitch_ / 128;
        constexpr int g = kInputGroup;
        while (lateRow_ < n && lateHalf_ >= g * (2 * (n - lateRow_) - g - 1)) {
            lateHalf_ -= g * (2 * (n - lateRow_) - g - 1);
            lateRow_ += g;
        }
        if (lateRow_ >= n)
            return -1;
        int r, c;
        DecodePair(lateHalf_ >> 1, r, c);
        const int col = (lateRow_ + c) * 128;
        const int row = (lateRow_ + r) * 128 + 64 * (lateHalf_ & 1);
        lateHalf_ += lanes_ / 2;
        auto x = read_.AllocTensor<float>();
        DataCopy(x, a[col * ioPitch_ + row],
                 DataCopyParams{128, 8, static_cast<uint16_t>((ioPitch_ - 64) / 8), 0});
        read_.EnQue(x);
        return StripeIndex(row, col, pitch_);
    }
    __aicore__ inline void DoLater(GlobalTensor<float> work, int at) {
        auto x = read_.DeQue<float>();
        auto y = write_.AllocTensor<float>();
        uint64_t src[16], dst[16];
        for (int c = 0; c < 64; c += 8) {
#pragma unroll
            for (int i = 0; i < 16; i++) {
                src[i] = (uint64_t)x[i * 64 + c].GetPhyAddr();
                dst[i] = (uint64_t)y[(i / 2 + c) * 128 + (i % 2) * 8].GetPhyAddr();
            }
            TransDataTo5HD<float>(dst, src, {false, false, 8, 2, 128});
        }
        PipeBarrier<PIPE_V>();
        read_.FreeTensor(x);
        for (int z = 0; z < 8192; z += span) {
            auto b = checks_.Get<float>();
            Min(b, b, y[z], span);
            PipeBarrier<PIPE_V>();
        }
        Muls(y, y, -1.0f, 8192);
        write_.EnQue(y);
        y = write_.DeQue<float>();
        DataCopy(work[at], y, 8192);
        write_.FreeTensor(y);
    }
    // Upper block triangle only. Counterpart rows have nearly equal
    // combined length. No load or other store needs this part of L.
    __aicore__ inline void Clear(int i) {
        // Reserve the first four pairs for the critical panel.
        if (lane_ < 8)
            return;
        const int first = i * 32 + lane_ - 8;
        if (first >= 4032)
            return;
        auto zero = write_.AllocTensor<float>();
        Duplicate(zero, 0.f, 8192);
        write_.EnQue(zero);
        zero = write_.DeQue<float>();
        const int lo = (first + 128) & ~127;
        const int hi = 8063 - first;
        const int off = (hi + 128) & ~127;
        DataCopy(output_[first * 8192 + lo], zero, 8192 - lo);
        DataCopy(output_[hi * 8192 + off], zero, 8192 - off);
        write_.FreeTensor(zero);
    }

    // The transposed 128 x 64 diagonal stores include the upper half.
    // In the second slab the first 64 rows are entirely above the
    // diagonal. Preserve only columns 0..j in row j of the diagonal tile.
    __aicore__ inline void Emit(int k) {
        if (k < 0)
            return;
        if (OutputSlot(lane_) < 0)
            return;
        const int slot = FirstStripeOffset(k / 64, OutputSlot(lane_), lanes_ / 2);
        for (int col = (k & ~127) + slot * kStripe; col < pitch_; col += OutputLanes(lanes_) * kStripe) {
            auto x = read_.AllocTensor<Element>();
            DataCopy(x, factor_[StripeIndex(k, col, pitch_)], 64 * 128);
            read_.EnQue(x);
            x = read_.DeQue<Element>();
            if (boost_) {
                Muls(x, x, 1.f / 1024.f, 8192);
                PipeBarrier<PIPE_V>();
            }
            auto y = write_.AllocTensor<Element>();
            uint64_t src[16], dst[16];
            constexpr int parts = 16 / kBlock;
            for (int r = 0; r < 64; r += 16) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    src[j] = (uint64_t)x[(j + r) * 128].GetPhyAddr();
                    dst[j] = (uint64_t)y[(j / parts) * 64 + r + (j % parts) * kBlock].GetPhyAddr();
                }
                TransDataTo5HD<Element>(dst, src, {false, false, 128 / kBlock, 64, 1});
            }
            if (col == (k & ~127)) {
                PipeBarrier<PIPE_V>();
                const int off = (k & 64) * 64;
                if (off)
                    Duplicate(y, 0.f, 64 * 64);
                Select(y[off], strict_.Get<uint64_t>()[64], y[off], 0.f,
                       SELMODE::VSEL_TENSOR_SCALAR_MODE, 64, 64, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
            }
            const bool track = energy_ && col >= (k & ~127) + 256;
            if (track) {
                PipeBarrier<PIPE_V>();
                Mul(x, y, y, 8192);
            }
            write_.EnQue(y);
            y = write_.DeQue<Element>();
            DataCopy(output_[col * ioPitch_ + k], y,
                     DataCopyParams{128, 64 / kBlock, 0, static_cast<uint16_t>((ioPitch_ - 64) / kBlock)});
            write_.FreeTensor(y);
            if (checking_)
                Inspect(x, k, col);
            if (track)
                TrackEnergy(x, col);
            read_.FreeTensor(x);
        }
    }
};
} // namespace llt
