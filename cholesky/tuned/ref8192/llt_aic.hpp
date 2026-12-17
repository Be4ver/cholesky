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
    GlobalTensor<uint32_t> jobs_, ranges_;
    TQue<TPosition::A1, 2> a1_;
    TQue<TPosition::B1, 2> b1_;
    TQue<TPosition::A2, 2> a2_;
    TQue<TPosition::B2, 2> b2_;
    TBuf<TPosition::CO1> acc_;
    int head_ = 0; // two 64 KiB L0C slots, indexed in float elements
    int pitch_, core_, cores_, slot_;
    int fixEvent_ = -1;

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
                                GM_ADDR jobs, GM_ADDR ranges, int pitch, int id, int cores) {
        work_ = work;
        factor_ = factor;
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
        SetAtomicAdd<float>();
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
            if (stripe + step < pitch_) {
                Load(b1_, work_, StripeIndex(k, stripe + step, pitch_), kPanel, kStripe);
            }
            auto b = b1_.DeQue<float>();
            Multiply<float, false>(a, b, kPanel, width, kPanel, 0, true);
            b1_.FreeTensor(b);
            Store(factor_, StripeIndex(k, col, pitch_), kPanel, width);
            if (slot_ == 0 && stripe == first)
                SetFlag<HardEvent::FIX_MTE2>(firstReady);
        }
        // Flag 5 only releases earlier epochs and the first diagonal
        // operand. A later FIX on this AIC needs a separate local fence
        // before UpdateRow reloads the just solved column stripes.
        if (slot_ != 0) {
            fixEvent_ = GetTPipePtr()->FetchEventID(HardEvent::FIX_MTE2);
            SetFlag<HardEvent::FIX_MTE2>(fixEvent_);
        }
        a1_.FreeTensor(a);
        // Only the diagonal tile is consumed before the FIX collective.
        if (slot_ == 0)
            WaitFlag<HardEvent::FIX_MTE2>(firstReady);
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
        if (first < pitch_ && !held_)
            Load(b1_, factor_, StripeIndex(row - Rows, first, pitch_), Rows, kStripe);
        auto a = a1_.DeQue<Element>();
        if (right) {
            // Rows=128. The right operand occupies the last 64 columns
            // of the already packed left operand in NZ order.
            Product<Rows>(a, a[Rows * kPanel], kPanel);
            Store(work_, StripeIndex(row, row + kPanel, pitch_), Rows, kPanel);
        }
        for (int col = first; col < pitch_; col += step) {
            if (held_)
                Load(b1_, factor_, StripeIndex(row - Rows, col, pitch_), Rows, kStripe);
            else if (col + step < pitch_) {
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

    __aicore__ inline void LoadPair(UpdateV2 job, int off, bool loadA = true) {
        const int steps = min(2, job.Count() - off);
        const int k = (job.Start() + off) * kStripe;
        Load(b1_, factor_, StripeIndex(k, job.Col() * 128, pitch_), 128 * steps, 128);
        if (loadA)
            Load(a1_, factor_, StripeIndex(k, job.Row() * 128, pitch_), 128 * steps, 128);
    }

    LocalTensor<float> heldA_, heldB_;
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
        if (begin_ == end_)
            return;
        const UpdateV2 job{firstWord_};
        // The raw U tile on a peer is globally visible at 5 of epoch 2*end+1.
        if (!CanPrefetch(job, epoch))
            return;
        Load(a1_, factor_, StripeIndex(job.Start() * 128, job.Row() * 128, pitch_), 128 * job.Count(), 128);
        heldA_ = a1_.DeQue<float>();
        Load(b1_, factor_, StripeIndex(job.Start() * 128, job.Col() * 128, pitch_), 128 * job.Count(), 128);
        heldB_ = b1_.DeQue<float>();
        held_ = true;
    }

    __aicore__ inline void Background() {
        const int begin = begin_, end = end_;
        if (begin == end)
            return;
        UpdateV2 next{firstWord_};
        if (!held_)
            LoadPair(next, 0);
        LocalTensor<float> firstA;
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
            {
                const int steps = n;
                if (i + 1 < end)
                    LoadPair(next, 0, !keep);
                SetRows(128 * steps);
                auto b = (i == begin && held_) ? heldB_ : b1_.DeQue<float>();
                if (!resident)
                    firstA = a1_.DeQue<float>();
                auto a = firstA;
                Multiply<float, true>(a, b, 128, 128, 64, 0, false);
                Multiply<float, true>(a, b, 128, 128, 64, 1, steps == 1, true);
                if (steps == 2) {
                    Multiply<float, true>(a, b, 128, 128, 64, 2, false, true);
                    Multiply<float, true>(a, b, 128, 128, 64, 3, true, true);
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
