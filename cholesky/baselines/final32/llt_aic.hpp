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
    int head_ = 0;  // two 64 KiB L0C slots, indexed in float elements
    int pitch_, core_, cores_, slot_;
    int rowEvent_ = -1;

    __aicore__ inline void SetRows(int rows) {
        static constexpr uint8_t pad[4]{};
        Load3DSetFMatrixCal(1, rows, pad);
        Load3DSetFMatrixBCal(1, rows, pad);
    }

    // Source rows in both stripe matrices are 128 elements apart.
    template<typename T, typename Queue>
    __aicore__ inline void Load(Queue &q, GlobalTensor<T> src, int index, int rows, int cols) {
        auto l1 = q.template AllocTensor<T>();
        const Nd2NzParams copy{1, static_cast<uint16_t>(rows), static_cast<uint16_t>(cols),
                               0, 128, static_cast<uint16_t>(rows), 1, 1};
        DataCopy(l1, src[index], copy);
        q.EnQue(l1);
    }

    template<typename T, bool TransposeA>
    __aicore__ inline void Multiply(LocalTensor<T> a, LocalTensor<T> b, int m, int n, int k,
                                   int part, bool last) {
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
        if (part == 0) {
            Mmad(acc, a2, b2, p);
        } else {
            p.cmatrixInitVal = false;
            Mmad(acc, a2, b2, acc, p);
        }
        a2_.FreeTensor(a2);
        b2_.FreeTensor(b2);
    }

    template<typename T>
    __aicore__ inline void Store(GlobalTensor<T> dst, int index, int m, int n) {
        FixpipeParamsV220 p;
        p.mSize = m;
        p.nSize = n;
        p.srcStride = m;
        p.dstStride = kStripe;
        p.unitFlag = 3;
        if constexpr (sizeof(T) == sizeof(half)) p.quantPre = QuantMode_t::F322F16;
        Fixpipe(dst[index], acc_.Get<float>()[head_], p);
        head_ ^= kStripe * kStripe;
    }

    // Each L0A/L0B ping-pong slot is 32 KiB. Split a 128-wide FP32
    // product along K, keeping the accumulator live through both steps.
    template<int Rows>
    __aicore__ inline void Product(LocalTensor<Element> a, LocalTensor<Element> b, int n) {
        if constexpr (Rows > kL0Step) {
            Multiply<Element, true>(a, b, Rows, n, kL0Step, 0, false);
            Multiply<Element, true>(a, b, Rows, n, kL0Step, 1, true);
        } else {
            Multiply<Element, true>(a, b, Rows, n, Rows, 0, true);
        }
    }

    __aicore__ inline void Prefetch(UpdateV2 job) {
        const int k = job.Start() * kStripe;
        const int rows = job.Count() * kStripe;
        Load(b1_, factor_, StripeIndex(k, job.Col() * kStripe, pitch_), rows, kStripe);
        Load(a1_, factor_, StripeIndex(k, job.Row() * kStripe, pitch_), rows, kStripe);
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
    __aicore__ inline void SetEpoch(int epoch) {
        slot_ = FirstStripeOffset(epoch, core_, cores_);
    }

    // U[k,col] = (-inv(Lkk)) * (-Schur[k,col]). Keep the FP32 inverse
    // in L1 across stripes, prefetch B, and for FP16 round only in FIX.
    __aicore__ inline void Solve(int k) {
        const int tail = k + kPanel;
        const int first = (tail & ~127) + slot_ * kStripe;
        if (first >= pitch_) return;
        SetAtomicNone();
        SetRows(kPanel);
        auto inverse = a1_.AllocTensor<float>();
        const Nd2NzParams params{1, 64, 64, 0, 64, 64, 1, 1};
        DataCopy(inverse, work_[InverseIndex(pitch_, core_)], params);
        a1_.EnQue(inverse);
        const int firstCol = max(tail, first);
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
            if (slot_ == 0 && stripe == first) SetFlag<HardEvent::FIX_MTE2>(firstReady);
        }
        a1_.FreeTensor(a);
        // Only the diagonal tile is consumed before the FIX collective.
        if (slot_ == 0) WaitFlag<HardEvent::FIX_MTE2>(firstReady);
        SetAtomicAdd<float>();
    }

    // Publish the next diagonal first. When row % 128 == 64, only the
    // bottom-right 64x64 square is needed. At a stripe boundary, update
    // the entire 128x128 diagonal tile, including its next panel.
    template<int Rows>
    __aicore__ inline void Diagonal(int row) {
        if (slot_ != 0) return;
        SetRows(Rows);
        Load(a1_, factor_, StripeIndex(row - Rows, row, pitch_), Rows, Rows);
        auto a = a1_.DeQue<Element>();
        Product<Rows>(a, a, Rows);
        a1_.FreeTensor(a);
        Store(work_, StripeIndex(row, row, pitch_), Rows, Rows);
    }

    // Overlap the rest of the row with the AIV diagonal recurrence.
    // Skip the entire diagonal stripe, including any unused lower half.
    template<int Rows>
    __aicore__ inline void UpdateRow(int row) {
        const int first = (row & ~127) + (slot_ == 0 ? cores_ : slot_) * kStripe;
        const int step = cores_ * kStripe;
        if (first >= pitch_) return;
        SetRows(Rows);
        Load(a1_, factor_, StripeIndex(row - Rows, row, pitch_), Rows, Rows);
        Load(b1_, factor_, StripeIndex(row - Rows, first, pitch_), Rows, kStripe);
        auto a = a1_.DeQue<Element>();
        for (int col = first; col < pitch_; col += step) {
            if (col + step < pitch_) {
                Load(b1_, factor_, StripeIndex(row - Rows, col + step, pitch_), Rows, kStripe);
            }
            auto b = b1_.DeQue<Element>();
            Product<Rows>(a, b, kStripe);
            b1_.FreeTensor(b);
            Store(work_, StripeIndex(row, col, pitch_), Rows, kStripe);
        }
        a1_.FreeTensor(a);
        // Background reads factors only. Let its MTE2 loads start now and
        // wait for this row only before the same AIC's next Solve.
        rowEvent_ = GetTPipePtr()->FetchEventID(HardEvent::FIX_MTE2);
        SetFlag<HardEvent::FIX_MTE2>(rowEvent_);
    }

    __aicore__ inline void WaitForRow() {
        if (rowEvent_ >= 0) {
            WaitFlag<HardEvent::FIX_MTE2>(rowEvent_);
            rowEvent_ = -1;
        }
    }

    __aicore__ inline void Background(int epoch) {
        if (epoch < 2 || epoch >= 2 * (pitch_ / kStripe) - 2) return;
        const int slot = (epoch - 2) * cores_ + slot_;
        const int begin = ranges_.GetValue(slot);
        const int end = ranges_.GetValue(slot + 1);
        if (begin == end) return;
        UpdateV2 next{jobs_.GetValue(begin)};
        Prefetch(next);
        for (int i = begin; i < end; ++i) {
            const UpdateV2 current = next;
            if (i + 1 < end) {
                next.word = jobs_.GetValue(i + 1);
                Prefetch(next);
            }
            const int rows = current.Count() * kStripe;
            const int parts = rows / kL0Step;
            SetRows(rows);
            auto b = b1_.DeQue<Element>();
            auto a = a1_.DeQue<Element>();
            for (int part = 0; part < parts; ++part) {
                Multiply<Element, true>(a, b, kStripe, kStripe, kL0Step, part, part + 1 == parts);
            }
            b1_.FreeTensor(b);
            a1_.FreeTensor(a);
            Store(work_, StripeIndex(current.Row() * kStripe, current.Col() * kStripe, pitch_),
                  kStripe, kStripe);
        }
    }
};
}  // namespace llt
