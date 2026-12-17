#pragma once

// Direct repair of a few small entries of L after a rejected positive path.
// The public result remains a Cholesky factor. No external right-hand side
// or reference is used. All readers in this phase see the original FP32 A.
namespace llt {
class Selective {
    static constexpr int cap = 4;
    static constexpr int block = 512;
    static constexpr int length = 2 * kMaxOrder + 24 * block;
    TBuf<TPosition::VECCALC> buf_;
    GlobalTensor<float> w_, a_, l_;
    int n_, pitch_, stride_, id_, lanes_;
    int rr_[cap], cc_[cap];

    __aicore__ inline LocalTensor<float> Slot(int i) {
        return buf_.Get<float>()[2 * kMaxOrder + i * block];
    }
    __aicore__ inline int Aligned(int i) { return (i + 7) & ~7; }
    __aicore__ inline void Barrier() {
        CrossCoreSetFlag<0, PIPE_MTE3>(2);
        CrossCoreWaitFlag(2);
    }
    __aicore__ inline void Status(int m) {
        if (id_ & 1) {
            auto v = Slot(21);
            Duplicate(v, float(m), 8);
            Drain<HardEvent::V_MTE3>();
            DataCopy(w_[ModeIndex(pitch_, lanes_ / 2, id_ / 2)], v, 8);
            Drain<HardEvent::MTE3_V>();
        }
    }

    // At this point AIC has completed all required FIX writes and all
    // AIVs have closed row emission. Compare each squared pivot with the
    // matching ORIGINAL diagonal, independent of row scaling. Each input
    // DMA reads 8x8 aligned words. Never consume an upper or padding value.
    __aicore__ inline bool WeakPivots(float pivotGuard) {
        auto z = Slot(22);
        auto flag = Slot(23);
        const DataCopyParams patch{8, 1, static_cast<uint16_t>(stride_ / 8 - 1), 0};
        bool weak = false;
        for (int i = id_ * 8; i < n_ && !weak; i += lanes_ * 8) {
            const int at = i * stride_ + i;
            DataCopy(z, a_[at], patch);
            DataCopy(z[64], l_[at], patch);
            Drain<HardEvent::MTE2_S>();
            for (int t = 0; t < min(8, n_ - i); t++) {
                const float x = z.GetValue(t * 9 + 64);
                const float d = z.GetValue(t * 9);
                if (!(x > 0.0f && x < 3.4e38f && x * x * pivotGuard >= d))
                    weak = true;
            }
            Drain<HardEvent::S_MTE2>();
        }
        Duplicate(flag, weak ? 1.f : 0.f, 8);
        Drain<HardEvent::V_MTE3>();
        DataCopy(w_[8 * id_], flag, 8);
        Barrier();
        DataCopy(z, w_, 8 * lanes_);
        Drain<HardEvent::MTE2_S>();
        bool any = false;
        for (int i = 0; i < lanes_; i++)
            if (z.GetValue(8 * i) > 0.f)
                any = true;
        Drain<HardEvent::S_MTE3>();
        Barrier(); // All readers release W[0:8*lanes] before reuse.
        return any;
    }

    // Each lane scans disjoint rows. Most rows need only a vector minimum.
    // At most four candidates are retained. A larger count selects a
    // complete double-single pass with no truncation of the correction set.
    __aicore__ inline int Locate() {
        auto x = buf_.Get<float>();
        auto tmp = x[kMaxOrder];
        auto val = Slot(0), records = Slot(1);
        int count = 0;
        constexpr float small = 0.0078125f;
        Duplicate(records, 0.0f, 16);
        Drain<HardEvent::V_S>();
        for (int i = id_ + 1; i < n_ && count <= cap; i += lanes_) {
            DataCopy(x, l_[i * stride_], Aligned(i));
            Drain<HardEvent::MTE2_V>();
            Abs(x, x, i);
            PipeBarrier<PIPE_V>();
            ReduceMin(val, x, tmp, i, false);
            Drain<HardEvent::V_S>();
            if (val.GetValue(0) < small) {
                for (int j = 0; j < i && count <= cap; j++) {
                    if (x.GetValue(j) < small) {
                        records.SetValue(1 + 2 * count, float(i));
                        records.SetValue(2 + 2 * count, float(j));
                        count++;
                    }
                }
                Drain<HardEvent::S_MTE2>();
            }
            Drain<HardEvent::V_MTE2>();
        }
        records.SetValue(0, float(count));
        Drain<HardEvent::S_MTE3>();
        DataCopy(w_[16 * id_], records, 16);
        Barrier();
        DataCopy(x, w_, lanes_ * 16);
        Drain<HardEvent::MTE2_S>();
        int total = 0;
        for (int j = 0; j < lanes_; j++) {
            const int z = int(x.GetValue(16 * j));
            for (int t = 0; t < z && total + t < cap; t++) {
                rr_[total + t] = int(x.GetValue(16 * j + 1 + 2 * t));
                cc_[total + t] = int(x.GetValue(16 * j + 2 + 2 * t));
            }
            total += z;
        }
        // The same W prefix is reused for the triangular solutions.
        Drain<HardEvent::S_MTE3>();
        Barrier();
        return total;
    }

    // L(0:c,0:c)^T x = L(t,0:c)^T. Update the unsolved prefix of x
    // using contiguous rows of the already available lower factor.
    __aicore__ inline void Solve(int t, int c) {
        if (!c)
            return;
        auto x = buf_.Get<float>();
        auto row = x[kMaxOrder];
        auto q = Slot(0);
        DataCopy(x, l_[t * stride_], Aligned(c));
        for (int k = c - 1; k >= 0; k--) {
            DataCopy(row, l_[k * stride_], Aligned(k + 1));
            Drain<HardEvent::MTE2_V>();
            const int off = k & ~7;
            uint64_t bit[2] = {uint64_t(1) << (k & 7), 0};
            Div(x[off], x[off], row[off], bit, 1, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            Brcb(q, x[off], 1, {1, 8});
            PipeBarrier<PIPE_V>();
            auto coeff = q[(k & 7) * 8];
            Muls(coeff, coeff, -1.0f, 8);
            PipeBarrier<PIPE_V>();
            if (k >= 64)
                MulAddDst(x, row, coeff, 64, k / 64, {1, 1, 0, 8, 8, 0});
            if (k & 63) {
                uint64_t mask[2] = {(uint64_t(1) << (k & 63)) - 1, 0};
                MulAddDst(x[k & ~63], row[k & ~63], coeff, mask, 1, {1, 1, 0, 8, 8, 0});
            }
            Drain<HardEvent::V_MTE2>();
        }
        Drain<HardEvent::V_MTE3>();
        DataCopy(w_[pitch_ * id_], x, Aligned(c));
        Drain<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void Split(LocalTensor<float> hi, LocalTensor<float> lo, LocalTensor<float> a,
                                 int n) {
        Muls(hi, a, 4097.f, n);
        PipeBarrier<PIPE_V>();
        Sub(lo, hi, a, n);
        PipeBarrier<PIPE_V>();
        Sub(hi, hi, lo, n);
        PipeBarrier<PIPE_V>();
        Sub(lo, a, hi, n);
        PipeBarrier<PIPE_V>();
    }
    // Error-free product of the leading FP32 factors, in the ordinary range.
    __aicore__ inline void Product(LocalTensor<float> p, LocalTensor<float> e, LocalTensor<float> a,
                                   LocalTensor<float> ah, LocalTensor<float> al, LocalTensor<float> b,
                                   LocalTensor<float> bh, LocalTensor<float> bl, int n) {
        Mul(p, a, b, n);
        Mul(e, ah, bh, n);
        PipeBarrier<PIPE_V>();
        Sub(e, e, p, n);
        PipeBarrier<PIPE_V>();
        MulAddDst(e, ah, bl, n);
        PipeBarrier<PIPE_V>();
        MulAddDst(e, al, bh, n);
        PipeBarrier<PIPE_V>();
        MulAddDst(e, al, bl, n);
        PipeBarrier<PIPE_V>();
    }

    // Slots 0 and 1 hold block independent compensated sums.
    __aicore__ inline void Sum(LocalTensor<float> p, LocalTensor<float> e, int n) {
        auto h = Slot(0), l = Slot(1), s = Slot(2), v = Slot(3), b = Slot(4);
        Add(s, h, p, n);
        PipeBarrier<PIPE_V>();
        Sub(v, s, h, n);
        PipeBarrier<PIPE_V>();
        Sub(b, s, v, n);
        PipeBarrier<PIPE_V>();
        Sub(b, h, b, n);
        Sub(v, p, v, n);
        PipeBarrier<PIPE_V>();
        Add(b, b, v, n);
        PipeBarrier<PIPE_V>();
        Add(b, b, e, n);
        PipeBarrier<PIPE_V>();
        Add(l, l, b, n);
        Adds(h, s, 0.0f, n);
        PipeBarrier<PIPE_V>();
    }
    // Accumulate a row of A times a solution vector and a scalar.
    __aicore__ inline void Apply(LocalTensor<float> v, int weight, int n) {
        auto xh = Slot(8), xl = Slot(9), p = Slot(10), e = Slot(11);
        auto ph = Slot(12), pl = Slot(13), q = Slot(14), f = Slot(15);
        Split(xh, xl, v, n);
        Product(p, e, Slot(5), Slot(6), Slot(7), v, xh, xl, n);
        Split(ph, pl, p, n);
        Product(q, f, p, ph, pl, Slot(weight), Slot(weight + 1), Slot(weight + 2), n);
        MulAddDst(f, e, Slot(weight), n);
        PipeBarrier<PIPE_V>();
        Sum(q, f, n);
    }

    // H is the leading c by c principal submatrix. Expand y^T H x
    // with the diagonal included once. The last two rows contribute
    // -A[c,0:c] y and -A[r,0:c] x. Only lower input entries are used.
    __aicore__ inline void Contract(int r, int c) {
        auto x = buf_.Get<float>(), y = x[kMaxOrder];
        if (c) {
            DataCopy(x, w_, Aligned(c));
            DataCopy(y, w_[pitch_], Aligned(c));
            Drain<HardEvent::MTE2_S>();
            Drain<HardEvent::MTE2_V>();
        }
        Duplicate(Slot(0), 0.0f, block);
        Duplicate(Slot(1), 0.0f, block);
        for (int i = id_; i < c + 2; i += lanes_) {
            const bool normal = i < c;
            const int arow = i <= c ? i : r;
            const int len = normal ? i + 1 : c;
            const float weight = normal ? y.GetValue(i) : -1.0f;
            Duplicate(Slot(16), weight, block);
            if (normal)
                Duplicate(Slot(19), x.GetValue(i), block);
            PipeBarrier<PIPE_V>();
            Split(Slot(17), Slot(18), Slot(16), block);
            if (normal)
                Split(Slot(20), Slot(21), Slot(19), block);
            for (int j = 0; j < len; j += block) {
                const int m = min(block, len - j);
                DataCopy(Slot(5), a_[arow * stride_ + j], Aligned(m));
                Drain<HardEvent::MTE2_V>();
                Split(Slot(6), Slot(7), Slot(5), m);
                if (i == c)
                    Apply(y[j], 16, m);
                else
                    Apply(x[j], 16, m);
                if (normal && j < i)
                    Apply(y[j], 19, min(m, i - j));
                Drain<HardEvent::V_MTE2>();
            }
        }
        PipeBarrier<PIPE_V>();
        for (int step = block / 2; step >= 8; step /= 2)
            Sum(Slot(0)[step], Slot(1)[step], step);
        Drain<HardEvent::V_MTE3>();
        const int dst = 2 * pitch_ + 16 * id_;
        DataCopy(w_[dst], Slot(0), 8);
        DataCopy(w_[dst + 8], Slot(1), 8);
        Drain<HardEvent::S_MTE2>();
        Drain<HardEvent::MTE3_V>();
    }

    // Finish one compensated sum. Preserve all neighbours in the
    // aligned 32-byte output block, including previously fixed values.
    __aicore__ inline void Commit(int r, int c) {
        auto partial = buf_.Get<float>();
        auto item = Slot(22);
        const int word = c & ~7, lane = c & 7;
        DataCopy(partial, w_[2 * pitch_], 16 * lanes_);
        DataCopy(item, a_[r * stride_ + word], 8);
        DataCopy(item[8], l_[c * stride_ + word], 8);
        DataCopy(item[16], l_[r * stride_ + word], 8);
        Drain<HardEvent::MTE2_S>();
        float h = item.GetValue(lane), lo = 0.0f;
        for (int i = 0; i < lanes_; i++) {
            for (int j = 0; j < 8; j++) {
                const float p = partial.GetValue(16 * i + j);
                const float e = partial.GetValue(16 * i + 8 + j);
                const float s = h + p;
                const float v = s - h;
                lo += ((h - (s - v)) + (p - v)) + e;
                h = s;
            }
        }
        item.SetValue(16 + lane, (h + lo) / item.GetValue(8 + lane));
        Drain<HardEvent::S_MTE3>();
        DataCopy(l_[r * stride_ + word], item[16], 8);
        Drain<HardEvent::MTE3_V>();
        Drain<HardEvent::S_MTE2>();
    }

  public:
    // Returns true if a full extended pass is needed. The value of
    // A[r,c] - b_r^T x - b_c^T y + y^T H x is stationary at the
    // exact solutions H x = b_c, H y = b_r. First-order solve errors
    // cancel even though both triangular solves are ordinary FP32.
    __aicore__ __attribute__((noinline)) bool Run(VectorPool &pool, GlobalTensor<float> a, GlobalTensor<float> l,
                               GlobalTensor<float> w, int order, int pitch, int id, int lanes, bool search,
                               float pivotGuard, bool reject) {
        pool.InitBuffer(buf_, length * sizeof(float));
        a_ = a;
        l_ = l;
        w_ = w;
        n_ = order;
        pitch_ = pitch;
        stride_ = MatrixPitch(pitch);
        id_ = id;
        lanes_ = lanes;
        if (reject || WeakPivots(pivotGuard)) {
            Status(kDeepReplay);
            Barrier();
            return true;
        }
        if (!search)
            return false;
        const int count = Locate();
        if (!count)
            return false;
        Status(count > cap ? kDeepReplay : kCorrected);
        if (count > cap) {
            Barrier();
            return true;
        }
        for (int t = 0; t < count; t++) {
            const int r = rr_[t], c = cc_[t];
            if (id_ < 2)
                Solve(id_ ? r : c, c);
            Barrier();
            Contract(r, c);
            Barrier();
            if (id_ == 0)
                Commit(r, c);
            Barrier();
        }
        return false;
    }
};
} // namespace llt
