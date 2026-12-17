#pragma once

#include "kernel_operator.h"
#include "llt_layout.h"

namespace llt {
using namespace AscendC;

// Cube reads and writes GM stripes of 128 columns. L1 holds two each of
// A and B (four half or two float 128x128 tiles per slot). L0A/L0B each have two
// 32 KiB slots. The FP32 L0C accumulator is handed to Fixpipe by unitFlag.
class Cube {
    GlobalTensor<float> work_;
    GlobalTensor<Element> factor_;
    GlobalTensor<float> coarse_;
    GlobalTensor<half> gridHalf_;
    bool grid_ = false;
    // Compact data occupy unused tiles of U. The two-component
    // representations occupy the corresponding unused tiles of W.
    GlobalTensor<half> compact_, paired_;
    GlobalTensor<uint32_t> jobs_, ranges_;
    TQue<TPosition::A1, 2> a1_;
    TQue<TPosition::B1, 2> b1_;
    TQue<TPosition::A2, 2> a2_;
    TQue<TPosition::B2, 2> b2_;
    TBuf<TPosition::CO1> acc_;
    int head_ = 0; // two 64 KiB L0C slots, indexed in float elements
    int pitch_, core_, cores_, slot_;
    int fixEvent_ = -1;
    int mode_ = kFull;

    __aicore__ inline void SetRows(int rows) {
        static constexpr uint8_t pad[4]{};
        Load3DSetFMatrixCal(1, rows, pad);
        Load3DSetFMatrixBCal(1, rows, pad);
    }

    // Source rows in both stripe matrices are 128 elements apart.
    template <typename T, typename Queue>
    __aicore__ inline void Load(Queue &q, GlobalTensor<T> src, int index, int rows, int cols) {
        auto l1 = q.template AllocTensor<T>();
        const Nd2NzParams copy{1,
                               static_cast<uint16_t>(rows),
                               static_cast<uint16_t>(cols),
                               0,
                               128,
                               static_cast<uint16_t>(rows),
                               1,
                               1};
        DataCopy(l1, src[index], copy);
        q.EnQue(l1);
    }

    template <typename T, bool TransposeA>
    __aicore__ inline void Multiply(LocalTensor<T> a, LocalTensor<T> b, int m, int n, int k, int part,
                                    bool last, bool extend = false) {
        const int start = part * k * (32 / sizeof(T));
        auto a2 = a2_.AllocTensor<T>();
        auto b2 = b2_.AllocTensor<T>();
        LoadData3DParamsV2Pro pa;
        pa.channelSize = m;
        pa.extConfig = (uint64_t(k) << 16) | uint64_t(m);
        pa.enTranspose = TransposeA;
        LoadData3DParamsV2Pro pb;
        pb.channelSize = n;
        pb.extConfig = (uint64_t(k) << 16) | uint64_t(n);
        pb.fMatrixCtrl = true;
        LoadData<T>(b2, b[start], pb);
        LoadData<T>(a2, a[start], pa);
        b2_.EnQue(b2);
        a2_.EnQue(a2);
        a2 = a2_.DeQue<T>();
        b2 = b2_.DeQue<T>();
        auto acc = acc_.Get<float>()[head_];
        MmadParams p;
        p.m = m;
        p.n = n;
        p.k = k;
        p.unitFlag = last ? 3 : 2;
        if (part == 0 && !extend) {
            Mmad(acc, a2, b2, p);
        } else {
            p.cmatrixInitVal = false;
            Mmad(acc, a2, b2, acc, p);
        }
        a2_.FreeTensor(a2);
        b2_.FreeTensor(b2);
    }

    template <typename T> __aicore__ inline void Store(GlobalTensor<T> dst, int index, int m, int n) {
        FixpipeParamsV220 p;
        p.mSize = m;
        p.nSize = n;
        p.srcStride = m;
        p.dstStride = kStripe;
        p.unitFlag = 3;
        Fixpipe(dst[index], acc_.Get<float>()[head_], p);
        head_ ^= kStripe * kStripe;
    }

    // Each L0A/L0B ping-pong slot is 32 KiB. Split a 128-wide FP32
    // product along K, keeping the accumulator live through both steps.
    template <int Rows>
    __aicore__ inline void Product(LocalTensor<Element> a, LocalTensor<Element> b, int n) {
        if constexpr (Rows > kL0Step) {
            Multiply<Element, true>(a, b, Rows, n, kL0Step, 0, false);
            Multiply<Element, true>(a, b, Rows, n, kL0Step, 1, true);
        } else {
            Multiply<Element, true>(a, b, Rows, n, Rows, 0, true);
        }
    }

  public:
    __aicore__ inline void Init(TPipe &pipe, GlobalTensor<float> work, GlobalTensor<Element> factor,
                                GM_ADDR storage, GM_ADDR schur, GM_ADDR jobs, GM_ADDR ranges, int pitch,
                                int id, int cores, GM_ADDR result) {
        work_ = work;
        factor_ = factor;
        coarse_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(result));
        gridHalf_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(result));
        auto ptr = reinterpret_cast<__gm__ half *>(storage);
        compact_.SetGlobalBuffer(ptr);
        paired_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(schur));

        jobs_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(jobs));
        ranges_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(ranges));
        pitch_ = pitch;
        core_ = id;
        cores_ = cores;
        pipe.InitBuffer(a1_, 2, 128 * 1024);
        pipe.InitBuffer(b1_, 2, 128 * 1024);
        pipe.InitBuffer(a2_, 2, 32 * 1024);
        pipe.InitBuffer(b2_, 2, 32 * 1024);
        pipe.InitBuffer(acc_, 128 * 1024);
        SetHF32Mode(false);
    }

    // Four separate FP32 atomic stores. The first three planes collect
    // small-integer products on successively finer binary lattices.
    __aicore__ inline void BandUpdate(int groups, int m, int n, int i, int j, int part, int span) {
        const int at = StripeIndex(i, j, pitch_);
        const int corr = BandCorrection(i, j, pitch_);
        const int rows = 64 * groups;
        SetRows(192 * groups);
        Load(a1_, gridHalf_, BandDigits(i, pitch_, part), 192 * groups, m);
        Load(b1_, gridHalf_, BandDigits(j, pitch_, part), 192 * groups, n);
        Load(a1_, coarse_, StripeIndex(64 * part, i, pitch_), rows, m);
        Load(b1_, coarse_, StripeIndex(64 * (span + part), j, pitch_), rows, n);
        auto g = a1_.DeQue<half>();
        auto h = b1_.DeQue<half>();
        // S0 = g0^T h0. Each optional second band starts at 3 * block.
        constexpr int block = 64 * 16;
        Multiply<half, true>(g, h, m, n, 64, 0, groups == 1);
        if (groups == 2) {
            Multiply<half, true>(g[3 * block], h[3 * block], m, n, 64, 0, true, true);
        }
        Store(work_, at, m, n);
        // S1 = g1^T h0 + g0^T h1.
        Multiply<half, true>(g[1 * block], h, m, n, 64, 0, false);
        Multiply<half, true>(g, h[1 * block], m, n, 64, 0, groups == 1, true);
        if (groups == 2) {
            Multiply<half, true>(g[4 * block], h[3 * block], m, n, 64, 0, false, true);
            Multiply<half, true>(g[3 * block], h[4 * block], m, n, 64, 0, true, true);
        }
        Store(work_, corr, m, n);
        // S2 = g0^T h2 + g1^T h1 + g2^T h0.
        Multiply<half, true>(g, h[2 * block], m, n, 64, 0, false);
        Multiply<half, true>(g[1 * block], h[1 * block], m, n, 64, 0, false, true);
        Multiply<half, true>(g[2 * block], h, m, n, 64, 0, groups == 1, true);
        if (groups == 2) {
            Multiply<half, true>(g[3 * block], h[5 * block], m, n, 64, 0, false, true);
            Multiply<half, true>(g[4 * block], h[4 * block], m, n, 64, 0, false, true);
            Multiply<half, true>(g[5 * block], h[3 * block], m, n, 64, 0, true, true);
        }
        Store(factor_, corr, m, n);
        // S3 combines the remaining digit products with two FP32
        // corrections, G^T R and R^T X_hi, in the same accumulator.
        Multiply<half, true>(g[1 * block], h[2 * block], m, n, 64, 0, false);
        Multiply<half, true>(g[2 * block], h[1 * block], m, n, 64, 0, false, true);
        Multiply<half, true>(g[2 * block], h[2 * block], m, n, 64, 0, false, true);
        if (groups == 2) {
            Multiply<half, true>(g[4 * block], h[5 * block], m, n, 64, 0, false, true);
            Multiply<half, true>(g[5 * block], h[4 * block], m, n, 64, 0, false, true);
            Multiply<half, true>(g[5 * block], h[5 * block], m, n, 64, 0, false, true);
        }
        a1_.FreeTensor(g);
        b1_.FreeTensor(h);
        SetRows(rows);
        Load(a1_, coarse_, StripeIndex(64 * (span + part), i, pitch_), rows, m);
        Load(b1_, coarse_, StripeIndex(64 * (2 * span + part), j, pitch_), rows, n);
        auto x = a1_.DeQue<float>();
        auto y = b1_.DeQue<float>();
        Multiply<float, true>(x, y, m, n, 64, 0, false, true);
        if (groups == 2)
            Multiply<float, true>(x, y, m, n, 64, 1, false, true);
        a1_.FreeTensor(x);
        b1_.FreeTensor(y);
        x = a1_.DeQue<float>();
        y = b1_.DeQue<float>();
        Multiply<float, true>(x, y, m, n, 64, 0, groups == 1, true);
        if (groups == 2)
            Multiply<float, true>(x, y, m, n, 64, 1, true, true);
        a1_.FreeTensor(x);
        b1_.FreeTensor(y);
        Store(factor_, at, m, n);
    }

    // A full round publishes one 128-row group through the next row.
    // Thereafter AIVs work on that row while AICs process the remaining
    // triangle in two portions. Always finish its first row in portion 0.
    __aicore__ __attribute__((noinline)) void BandAssist(int order) {
        const int span = BandSpan(pitch_);
        const int slots = BandSlots(pitch_);
        const bool overlap = slots > span;
        SetAtomicAdd<float>();
        for (int end = 64; end < order; end += 64) {
            CrossCoreWaitFlag(3);
#pragma clang loop unroll(disable)
            for (int stage = 0; stage < 2; ++stage) {
                const int row = end & ~127;
                if (stage && (!overlap || !row))
                    break;
                const bool partial = span == 2 && (end & 64);
                const int groups = stage ? 2 : (partial ? 1 : span);
                const int pivot = stage ? row : end;
                const int part = (pivot / 64 - groups) % slots;
                int start = row;
                int limit = partial || overlap ? row + 128 : pitch_;
                if (stage) {
                    const int left = (pitch_ - row - 128) / 128;
                    const int mid = row + 128 + ((left * 3 + 9) / 10) * 128;
                    start = partial ? mid : row + 128;
                    limit = partial ? pitch_ : mid;
                }
                int slot = core_;
                for (int j = start; j < pitch_; j += 128) {
                    const int count = (min(j + 128, limit) - start) / 128;
                    for (; slot < count; slot += cores_) {
                        const int i = start + slot * 128;
                        const int r = max(i, pivot), c = max(j, pivot);
                        BandUpdate(groups, i + 128 - r, j + 128 - c, r, c, part, slots);
                    }
                    slot -= count;
                }
                if (!stage) {
                    // All cores drain the previous far portion plus the
                    // current critical row. The next 8 releases its readers
                    // and the non-current digit pair for reuse by the AIVs.
                    CrossCoreSetFlag<0, PIPE_FIX>(5);
                    CrossCoreWaitFlag(5);
                    CrossCoreSetFlag<2, PIPE_FIX>(8);
                }
            }
        }
        SetAtomicNone();
    }

    // A screened pass has already exchanged its final status. Full
    // and grid passes announce their decision after the pivot checks.
    __aicore__ inline void FinishPass(int order) {
        if (order <= 128)
            return;
        if (mode_ == kFull) {
            CrossCoreWaitFlag(3);
            ReadMode();
            CrossCoreSetFlag<2, PIPE_FIX>(8);
        }
        if (mode_ == kDeepReplay || mode_ == kAccurate)
            BandAssist(order);
    }

    // The logical slot rotates at each stripe boundary. The physical
    // owner of column s never changes, including between consecutive rows.
    __aicore__ inline bool IsDiagonalOwner() const { return slot_ == 0; }
    __aicore__ inline void SetEpoch(int epoch) { slot_ = FirstStripeOffset(epoch, core_, cores_); }

    // The first W tile is ready after the preceding WaitForRow on the
    // same physical AIC. For k=0 the input collective is still pending.
    // No inverse or precision-dependent operand is touched before flag 3.
    __aicore__ inline void Prefetch(int k) {
        if (!k)
            return;
        const int tail = k + kPanel;
        const int first = (tail & ~127) + slot_ * kStripe;
        if (first >= pitch_)
            return;
        const int col = max(tail, first);
        Load(b1_, work_, StripeIndex(k, col, pitch_), kPanel, first + kStripe - col);
    }
    // U[k,col] = (-inv(Lkk)) * (-Schur[k,col]). Keep the FP32 inverse
    // in L1 across stripes and prefetch each subsequent right-hand side.
    __aicore__ inline void Solve(int k) {
        const int tail = k + kPanel;
        const int first = (tail & ~127) + slot_ * kStripe;
        if (first >= pitch_)
            return;
        SetAtomicNone();
        SetRows(kPanel);
        auto inverse = a1_.AllocTensor<float>();
        const Nd2NzParams params{1, 64, 64, 0, 64, 64, 1, 1};
        DataCopy(inverse, work_[InverseIndex(pitch_, core_)], params);
        a1_.EnQue(inverse);
        const int firstCol = max(tail, first);
        if (k == 0)
            Load(b1_, work_, StripeIndex(k, firstCol, pitch_), kPanel, first + kStripe - firstCol);
        auto a = a1_.DeQue<float>();
        const int step = cores_ * kStripe;
        const auto firstReady = GetTPipePtr()->FetchEventID(HardEvent::FIX_MTE2);
        for (int stripe = first; stripe < pitch_; stripe += step) {
            const int col = max(tail, stripe);
            const int width = stripe + kStripe - col;
            const bool corr = grid_ && k >= 256;
            if (corr)
                Load(b1_, work_, CorrectionIndex(k, col, pitch_), kPanel, width);
            else if (stripe + step < pitch_)
                Load(b1_, work_, StripeIndex(k, stripe + step, pitch_), kPanel, kStripe);
            auto b = b1_.DeQue<float>();
            if (slot_ == 0 && stripe == first && width == kStripe && !corr) {
                Multiply<float, false>(a, b, kPanel, kPanel, kPanel, 0, true);
                Store(factor_, StripeIndex(k, col, pitch_), kPanel, kPanel);
                // Only the left half feeds the immediate diagonal. Publish
                // 5 after both halves and the diagonal, as in the baseline.
                SetFlag<HardEvent::FIX_MTE2>(firstReady);
                Multiply<float, false>(a, b[64 * 64], kPanel, kPanel, kPanel, 0, true);
                b1_.FreeTensor(b);
                Store(factor_, StripeIndex(k, col + 64, pitch_), kPanel, kPanel);
            } else {
                if (corr) {
                    auto low = b1_.DeQue<float>();
                    Multiply<float, false>(a, low, kPanel, width, kPanel, 0, false);
                    Multiply<float, false>(a, b, kPanel, width, kPanel, 0, true, true);
                    b1_.FreeTensor(b);
                    b1_.FreeTensor(low);
                    if (stripe + step < pitch_)
                        Load(b1_, work_, StripeIndex(k, stripe + step, pitch_), kPanel, kStripe);
                } else {
                    Multiply<float, false>(a, b, kPanel, width, kPanel, 0, true);
                    b1_.FreeTensor(b);
                }
                Store(factor_, StripeIndex(k, col, pitch_), kPanel, width);
                if (slot_ == 0 && stripe == first)
                    SetFlag<HardEvent::FIX_MTE2>(firstReady);
            }
            if (slot_ == 0 && stripe == first) {
                WaitFlag<HardEvent::FIX_MTE2>(firstReady);
                SetAtomicAdd<float>();
                if (tail & 64)
                    Diagonal<64>(tail);
                else
                    Diagonal<128>(tail);
                // The new diagonal and its input stripe are complete.
                // No remote AIC needs the remaining current U stripes.
                CrossCoreSetFlag<0, PIPE_FIX>(5);
                SetAtomicNone();
                SetRows(kPanel);
            }
        }
        // Flag 5 only releases earlier epochs and the first diagonal
        // operand. A later FIX on this AIC needs a separate local fence
        // before UpdateRow reloads the just solved column stripes.
        if (slot_ != 0 || first + step < pitch_) {
            fixEvent_ = GetTPipePtr()->FetchEventID(HardEvent::FIX_MTE2);
            SetFlag<HardEvent::FIX_MTE2>(fixEvent_);
        }
        a1_.FreeTensor(a);
        SetAtomicAdd<float>();
    }

    // Compute only the square needed by the next AIV: one FP32 64x64x128
    // multiply fits 32 KiB of L0A and B. At the following odd epoch the
    // same column owner will read the second half, after local FIX/MTE2.
    template <int Rows> __aicore__ inline void Diagonal(int row) {
        if (slot_ != 0)
            return;
        SetRows(Rows);
        Load(a1_, factor_, StripeIndex(row - Rows, row, pitch_), Rows, kPanel);
        auto a = a1_.DeQue<Element>();
        Multiply<float, true>(a, a, kPanel, kPanel, Rows, 0, true);
        a1_.FreeTensor(a);
        Store(work_, StripeIndex(row, row, pitch_), kPanel, kPanel);
    }

    __aicore__ inline void PrefetchRow(int row) {
        // All non-owner columns have a fixed physical solve owner.
        // Before this call a local FIX->MTE2 event orders the new U stripe.
        // The left operand is never read before the ordinary collective.
        const int first = (row & ~127) + slot_ * kStripe;
        if (slot_ != 0 && first < pitch_) {
            const int rows = row & 64 ? 64 : 128;
            Load(b1_, factor_, StripeIndex(row - rows, first, pitch_), rows, kStripe);
        }
    }

    // At a stripe boundary the right 64 columns of the diagonal are
    // deferred until after the release to the panel. They contain no
    // element of the 64x64 diagonal consumed by the current AIV.
    template <int Rows> __aicore__ inline void UpdateRow(int row) {
        const int first = (row & ~127) + (slot_ == 0 ? cores_ : slot_) * kStripe;
        const int step = cores_ * kStripe;
        const bool right = Rows == 128 && slot_ == 0;
        if (first >= pitch_ && !right)
            return;
        SetRows(Rows);
        Load(a1_, factor_, StripeIndex(row - Rows, row, pitch_), Rows, Rows);
        if (slot_ == 0 && first < pitch_ && !held_)
            Load(b1_, factor_, StripeIndex(row - Rows, first, pitch_), Rows, kStripe);
        auto a = a1_.DeQue<Element>();
        if (right) {
            // Rows=128. The right operand occupies the last 64 columns
            // of the already packed left operand in NZ order.
            Product<Rows>(a, a[Rows * kPanel], kPanel);
            Store(work_, StripeIndex(row, row + kPanel, pitch_), Rows, kPanel);
        }
        for (int col = first; col < pitch_; col += step) {
            if (held_) {
                if (slot_ == 0 || col != first)
                    Load(b1_, factor_, StripeIndex(row - Rows, col, pitch_), Rows, kStripe);
            } else if (col + step < pitch_) {
                Load(b1_, factor_, StripeIndex(row - Rows, col + step, pitch_), Rows, kStripe);
            }
            auto b = b1_.DeQue<Element>();
            Product<Rows>(a, b, kStripe);
            b1_.FreeTensor(b);
            Store(work_, StripeIndex(row, col, pitch_), Rows, kStripe);
        }
        a1_.FreeTensor(a);
        // Row and background inputs are independent. Start any remaining loads and
        // wait for this row only before the same AIC's next Solve.
        fixEvent_ = GetTPipePtr()->FetchEventID(HardEvent::FIX_MTE2);
        SetFlag<HardEvent::FIX_MTE2>(fixEvent_);
    }

    // One event slot, two disjoint lifetimes. The solve is drained
    // before starting the row. The row is drained before the next solve.
    __aicore__ inline void WaitForLocalFix() {
        if (fixEvent_ >= 0) {
            WaitFlag<HardEvent::FIX_MTE2>(fixEvent_);
            fixEvent_ = -1;
        }
    }

    // The first paired MTE3/3 orders the private mode record. No
    // scalar access to this isolated line occurs before that event.
    __aicore__ inline void ReadMode() {
        auto slot = work_[ModeIndex(pitch_, cores_, core_)];
        DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(slot);
        mode_ = int(slot.GetValue(0));
        if (mode_ == kGrid) {
            grid_ = true;
            mode_ = kFull;
        }
    }

    __aicore__ inline bool AccurateMode() { return mode_ == kAccurate; }
    // Only screened paths append a paired 3 -> 8 exchange. AIC and
    // both AIV lanes agree on retry before any next invocation can start.
    __aicore__ inline bool Retry() {
        if (mode_ == kFull)
            return false;
        CrossCoreWaitFlag(3);
        const bool positive = mode_ == kCompact;
        ReadMode();
        const bool retry = mode_ == kReplayed;
        if (retry) {
            grid_ = positive;
            mode_ = kFull;
        }
        CrossCoreSetFlag<2, PIPE_FIX>(8);
        return retry;
    }

    template <typename T, bool Compact>
    __aicore__ inline void LoadPair(UpdateV2 job, int off, bool loadA = true) {
        const int steps = min(2, job.Count() - off);
        const int k = (job.Start() + off) * kStripe;
        if constexpr (Compact) {
            const int rows = PackedRows(job.Count());
            const int offset = PrefixRows(job.Count()) * 128;
            Load(b1_, compact_, ShadowIndex(k, job.Col() * 128, pitch_) + offset, rows, 128);
            if (loadA)
                Load(a1_, compact_, ShadowIndex(k, job.Row() * 128, pitch_) + offset, rows, 128);
            return;
        }
        if constexpr (sizeof(T) == 2) {
            if (mode_ == kShort) {
                Load(b1_, paired_, ShortIndex(k, job.Col() * 128, pitch_), steps * 192, 128);
                if (loadA)
                    Load(a1_, paired_, ShortIndex(k, job.Row() * 128, pitch_), steps * 192, 128);
                return;
            }
            if (mode_ == kBlended && !UsePair(mode_, job.Row(), pitch_)) {
                Load(b1_, compact_, ShadowIndex(k, job.Col() * 128, pitch_), 256 * steps, 128);
                if (loadA)
                    Load(a1_, compact_, ShadowIndex(k, job.Row() * 128, pitch_), 256 * steps, 128);
                return;
            }
            Load(b1_, paired_, ShadowIndex(k, job.Col() * 128, pitch_), 256 * steps, 128);
            if (loadA)
                Load(a1_, paired_, ShadowIndex(k, job.Row() * 128, pitch_), 256 * steps, 128);
        } else {
            Load(b1_, factor_, StripeIndex(k, job.Col() * 128, pitch_), 128 * steps, 128);
            if (loadA)
                Load(a1_, factor_, StripeIndex(k, job.Row() * 128, pitch_), 128 * steps, 128);
        }
    }

    LocalTensor<half> heldA_, heldB_;
    bool held_ = false;
    int begin_, end_;
    uint32_t firstWord_;
    // Reading the immutable table cannot race with any panel writes.
    // Only data released by a prior collective may be prefetched here.
    __aicore__ inline void Locate(int epoch) {
        begin_ = end_ = 0;
        if (epoch < 2 || epoch >= 2 * (pitch_ / kStripe) - 2)
            return;
        int slot = (epoch - 2) * cores_ + slot_;
        begin_ = ranges_.GetValue(slot);
        end_ = ranges_.GetValue(slot + 1);
        if (begin_ < end_)
            firstWord_ = jobs_.GetValue(begin_);
    }
    // Hold the first job in L1 across the independent row update.
    // A held operand consumes one slot. The row always fits in the other.
    __aicore__ inline void PrefetchReleased(int epoch) {
        held_ = false;
        if (begin_ == end_ || (mode_ != kCompact && mode_ != kShort))
            return;
        const UpdateV2 job{firstWord_};
        if (!CanPrefetch(job, epoch))
            return;
        if (mode_ == kShort) {
            LoadPair<half, false>(job, 0);
            heldA_ = a1_.DeQue<half>();
            heldB_ = b1_.DeQue<half>();
            held_ = true;
            return;
        }
        const int rows = PackedRows(job.Count());
        const int offset =
            ShadowIndex(job.Start() * 128, job.Row() * 128, pitch_) + 128 * PrefixRows(job.Count());
        Load(a1_, compact_, offset, rows, 128);
        heldA_ = a1_.DeQue<half>();
        Load(b1_, compact_,
             ShadowIndex(job.Start() * 128, job.Col() * 128, pitch_) + 128 * PrefixRows(job.Count()), rows,
             128);
        heldB_ = b1_.DeQue<half>();
        held_ = true;
    }

    __aicore__ inline void Background() {
        const int begin = begin_, end = end_;
        if (begin == end)
            return;
        if (grid_)
            RunGrid(begin, end);
        else if (mode_ == kFull)
            RunBackground<float>(begin, end);
        else if (Boosted(mode_))
            RunBackground<half, true>(begin, end);
        else if (mode_ == kCompact)
            RunCompact(begin, end);
        else if (mode_ == kShort)
            RunBackground<half, false, true>(begin, end);
        else
            RunBackground<half>(begin, end);
    }

    // Planes 0,1,2,3 contain G,H,B,T. G^T G goes to W. Hold H in one slot
    // while refilling the other, for a total of five products into C.
    __aicore__ inline void GridLoad(UpdateV2 job, int plane) {
        const int k = job.Start() * 128;
        const int rows = job.Count() * 128;
        Load(a1_, gridHalf_, GridIndex(k, job.Row() * 128, pitch_, plane), rows, 128);
        Load(b1_, gridHalf_, GridIndex(k, job.Col() * 128, pitch_, plane), rows, 128);
    }
    __aicore__ inline void GridTerm(LocalTensor<half> x, LocalTensor<half> y, int n, bool start, bool last) {
        Multiply<half, true>(x, y, 128, 128, 128, 0, n == 1 && last, !start);
        if (n >= 2)
            Multiply<half, true>(x, y, 128, 128, 128, 1, n == 2 && last);
        if (n == 3)
            Multiply<half, true>(x, y, 128, 128, 128, 2, last);
    }
    __aicore__ __attribute__((noinline)) void RunGrid(int begin, int end) {
        UpdateV2 next{firstWord_};
        GridLoad(next, 0);
        for (int index = begin; index < end; ++index) {
            const UpdateV2 job = next;
            if (index + 1 < end)
                next.word = jobs_.GetValue(index + 1);
            const int row = job.Row() * 128;
            const int col = job.Col() * 128;
            const int n = job.Count();
            GridLoad(job, 1);
            SetRows(n * 128);
            auto a = a1_.DeQue<half>();
            auto b = b1_.DeQue<half>();
            GridTerm(a, b, n, true, true);
            Store(work_, StripeIndex(row, col, pitch_), 128, 128);
            auto h = a1_.DeQue<half>();
            auto l = b1_.DeQue<half>();
            GridTerm(h, b, n, true, false);
            GridTerm(a, l, n, false, false);
            a1_.FreeTensor(a);
            b1_.FreeTensor(b);
            const int k = job.Start() * 128;
            Load(a1_, gridHalf_, GridIndex(k, row, pitch_, 2), n * 128, 128);
            Load(b1_, gridHalf_, GridIndex(k, col, pitch_, 3), n * 128, 128);
            GridTerm(h, l, n, false, false);
            a1_.FreeTensor(h);
            b1_.FreeTensor(l);
            Load(a1_, gridHalf_, GridIndex(k, row, pitch_, 3), n * 128, 128);
            Load(b1_, gridHalf_, GridIndex(k, col, pitch_, 2), n * 128, 128);
            a = a1_.DeQue<half>();
            b = b1_.DeQue<half>();
            GridTerm(a, b, n, false, false);
            a1_.FreeTensor(a);
            b1_.FreeTensor(b);
            if (index + 1 < end)
                GridLoad(next, 0);
            h = a1_.DeQue<half>();
            l = b1_.DeQue<half>();
            GridTerm(h, l, n, false, true);
            a1_.FreeTensor(h);
            b1_.FreeTensor(l);
            Store(work_, CorrectionIndex(row, col, pitch_), 128, 128);
        }
    }

    // Packed length 176/352/512 fits in one 128 KiB L1 slot. L0A/B
    // each take at most 128 half rows. Offsets 2048 and 4096 are
    // K=128,256 in 16-wide NZ storage. Commit only once per job.
    __aicore__ inline void RunCompact(int begin, int end) {
        if (begin == end)
            return;
        UpdateV2 next{firstWord_};
        if (!held_)
            LoadPair<half, true>(next, 0);
        LocalTensor<half> firstA;
        if (held_)
            firstA = heldA_;
        bool resident = held_;
        for (int i = begin; i < end; ++i) {
            const UpdateV2 job = next;
            const int n = job.Count();
            if (i + 1 < end)
                next.word = jobs_.GetValue(i + 1);
            // Word equality above the column bits means identical A, K range and length.
            const bool keep = i + 1 < end && ((job.word ^ next.word) >> kCoordBits) == 0;
            if (i + 1 < end)
                LoadPair<half, true>(next, 0, !keep);
            SetRows(PackedRows(n));
            auto b = (i == begin && held_) ? heldB_ : b1_.DeQue<half>();
            if (!resident)
                firstA = a1_.DeQue<half>();
            auto a = firstA;
            Multiply<half, true>(a, b, 128, 128, 128, 0, false);
            if (n == 1) {
                Multiply<half, true>(a[2048], b[2048], 128, 128, 48, 0, true, true);
            } else {
                Multiply<half, true>(a, b, 128, 128, 128, 1, false, true);
                if (n == 2) {
                    Multiply<half, true>(a[4096], b[4096], 128, 128, 96, 0, true, true);
                } else {
                    Multiply<half, true>(a, b, 128, 128, 128, 2, false, true);
                    Multiply<half, true>(a, b, 128, 128, 128, 3, true, true);
                }
            }
            b1_.FreeTensor(b);
            if (!keep)
                a1_.FreeTensor(a);
            resident = keep;
            Store(work_, StripeIndex(job.Row() * kStripe, job.Col() * kStripe, pitch_), kStripe, kStripe);
        }
    }
    template <typename T, bool Three = false, bool Short = false>
    __aicore__ inline void RunBackground(int begin, int end) {
        if (begin == end)
            return;
        UpdateV2 next{firstWord_};
        if (!Short || !held_)
            LoadPair<T, false>(next, 0);
        LocalTensor<T> firstA, secondA;
        bool resident = false;
        for (int i = begin; i < end; ++i) {
            const UpdateV2 job = next;
            const int n = job.Count();
            if (i + 1 < end)
                next.word = jobs_.GetValue(i + 1);
            // Word equality above the column bits means identical A, K range and length.
            const bool keep = i + 1 < end && ((job.word ^ next.word) >> kCoordBits) == 0;
            for (int off = 0; off < n; off += 2) {
                const int steps = min(2, n - off);
                if (off + 2 < n)
                    LoadPair<T, false>(job, off + 2, !resident);
                else if (i + 1 < end)
                    LoadPair<T, false>(next, 0, !keep);
                SetRows((sizeof(T) == 2 ? (Short ? 192 : 256) : 128) * steps);
                LocalTensor<T> b;
                if constexpr (Short) {
                    b = (i == begin && !off && held_) ? heldB_ : b1_.DeQue<T>();
                } else {
                    b = b1_.DeQue<T>();
                }
                if (!resident) {
                    if (off == 0) {
                        if constexpr (Short)
                            firstA = (i == begin && held_) ? heldA_ : a1_.DeQue<T>();
                        else
                            firstA = a1_.DeQue<T>();
                    } else {
                        secondA = a1_.DeQue<T>();
                    }
                }
                auto a = off == 0 ? firstA : secondA;
                // Raw FP32 uses two K=64 products per tile. The rotated
                // representation uses H^T H + C^T C. The three-term path
                // adds both cross products before the leading product.
                // Blended has a common slot layout in both forms.
                if constexpr (Three) {
                    if (UsePair(mode_, job.Row(), pitch_)) {
                        Multiply<half, true>(a, b, 128, 128, 128, 0, false, off != 0);
                        Multiply<half, true>(a, b, 128, 128, 128, 1, steps == 1 && off + 1 == n, true);
                        if (steps == 2) {
                            Multiply<half, true>(a, b, 128, 128, 128, 2, false, true);
                            Multiply<half, true>(a, b, 128, 128, 128, 3, off + 2 == n, true);
                        }
                    } else {
                        for (int t = 0; t < steps; ++t) {
                            Multiply<half, true>(a[2048], b, 128, 128, 128, 2 * t, false, off != 0);
                            Multiply<half, true>(a, b[2048], 128, 128, 128, 2 * t, false, true);
                        }
                        for (int t = 0; t < steps; ++t)
                            Multiply<half, true>(a, b, 128, 128, 128, 2 * t, off + t + 1 == n, true);
                    }
                } else if constexpr (Short) {
                    // 192 or 384 continuous rows, composed of 48-row chunks.
                    // The last 64 rows start at 128 * 16 in NZ storage.
                    Multiply<half, true>(a, b, 128, 128, 128, 0, false, off != 0);
                    if (steps == 2) {
                        Multiply<half, true>(a, b, 128, 128, 128, 1, false, true);
                        Multiply<half, true>(a, b, 128, 128, 128, 2, off + 2 == n, true);
                    } else {
                        Multiply<half, true>(a[2048], b[2048], 128, 128, 64, 0, true, true);
                    }
                } else {
                    Multiply<T, true>(a, b, 128, 128, (sizeof(T) == 2 ? 128 : 64), 0, false, off != 0);
                    Multiply<T, true>(a, b, 128, 128, (sizeof(T) == 2 ? 128 : 64), 1,
                                      steps == 1 && off + 1 == n, true);
                    if (steps == 2) {
                        Multiply<T, true>(a, b, 128, 128, (sizeof(T) == 2 ? 128 : 64), 2, false, true);
                        Multiply<T, true>(a, b, 128, 128, (sizeof(T) == 2 ? 128 : 64), 3, off + 2 == n,
                                          true);
                    }
                }
                b1_.FreeTensor(b);
                if (!keep)
                    a1_.FreeTensor(a);
            }
            resident = keep;
            Store(work_, StripeIndex(job.Row() * kStripe, job.Col() * kStripe, pitch_), kStripe, kStripe);
        }
    }
};
} // namespace llt
