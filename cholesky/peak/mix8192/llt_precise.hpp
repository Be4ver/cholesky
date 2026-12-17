#pragma once
// Included on the vector side after llt_aiv.hpp. All arithmetic uses
// FP32 instructions. Keep two parts in UB and four Schur planes in GM.
namespace llt {
class Accurate {
    static constexpr int width = 64;
    static constexpr int height = 64;
    static constexpr int tile = height * width;
    TBuf<TPosition::VECCALC> arena_;
    GlobalTensor<float> w_, u_, row_;
    int order_, pitch_, id_, lanes_;

    __aicore__ inline void Barrier() {
        CrossCoreSetFlag<0, PIPE_MTE3>(2);
        CrossCoreWaitFlag(2);
    }

    // A 12-bit leading significand makes each partial product exact
    // in the ordinary range. Avoid relying on a fused vector multiply-add.
    __aicore__ inline void Split(LocalTensor<float> h, LocalTensor<float> l, LocalTensor<float> x, int n) {
        Muls(h, x, 4097.0f, n);
        PipeBarrier<PIPE_V>();
        Sub(l, h, x, n);
        PipeBarrier<PIPE_V>();
        Sub(h, h, l, n);
        PipeBarrier<PIPE_V>();
        Sub(l, x, h, n);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Product(LocalTensor<float> p, LocalTensor<float> e, LocalTensor<float> x,
                                   LocalTensor<float> y, LocalTensor<float> xh, LocalTensor<float> xl,
                                   LocalTensor<float> yh, LocalTensor<float> yl) {
        Mul(p, x, y, width);
        Mul(e, xh, yh, width);
        PipeBarrier<PIPE_V>();
        Sub(e, e, p, width);
        PipeBarrier<PIPE_V>();
        MulAddDst(e, xh, yl, width, 1, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        MulAddDst(e, xl, yh, width, 1, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        MulAddDst(e, xl, yl, width, 1, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
    }

    // For each nonzero normal A_jj, let e=floor(log2(A_jj)).
    // D_jj=2^(10-floor(e/2)) makes D_jj*sqrt(A_jj) lie in [1024,2048).
    // Work with D A D in the accurate pass. Undo D on every output column
    // of U so the returned factor is for the original FP32 matrix.
    __aicore__ inline LocalTensor<float> Scales() {
        return arena_.Get<float>()[10 * tile];
    }

    __aicore__ inline void Equilibrate() {
        auto base = arena_.Get<float>();
        auto offsets = base[tile].ReinterpretCast<uint32_t>();
        for (int i = 0; i < width; i++)
            offsets.SetValue(i, i * (width + 1) * sizeof(float));
        Drain<HardEvent::S_V>();
        auto scales = Scales();
        for (int j = 0; j < pitch_; j += width) {
            DataCopy(base, w_[StripeIndex(j, j, pitch_)], DataCopyParams{64, 8, 8, 0});
            Drain<HardEvent::MTE2_V>();
            Gather(scales[j], base, offsets, 0, width);
            Drain<HardEvent::V_MTE2>();
        }
        Drain<HardEvent::V_S>();
        auto bits = scales.ReinterpretCast<uint32_t>();
        for (int j = 0; j < pitch_; j++) {
            const uint32_t b = (bits.GetValue(j) >> 23) & 255;
            bits.SetValue(j, (201u - ((b + 1) >> 1)) << 23);
        }
        Drain<HardEvent::S_V>();
        // Every active lane has finished reading the original diagonal
        // before PrepareBand may replace it with the first plane.
        Barrier();
    }

    __aicore__ inline void ApplyScale(LocalTensor<float> x, int i, int j) {
        auto b = arena_.Get<float>()[7 * tile];
        auto s = Scales();
        Brcb(b, s[i], 8, {1, 8});
        Mul(x, x, s[j], 64, 64, {1, 1, 1, 8, 8, 0});
        PipeBarrier<PIPE_V>();
        Mul(x, x, b, 64, 64, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Undo(LocalTensor<float> dst, LocalTensor<float> x, int j) {
        Div(dst, x, Scales()[j], 64, 64, {1, 1, 1, 8, 8, 0});
        PipeBarrier<PIPE_V>();
    }

    // Split the original negative Schur blocks before any atomic update.
    // The first 64 rows are consumed by the existing double-single loop.
    __aicore__ inline void PrepareBand() {
        const float shift = 12582912.f;
        auto x = arena_.Get<float>(), h = x[tile], l = x[2 * tile];
        const DataCopyParams load{64, 8, 8, 0}, store{64, 8, 0, 8};
        auto zero = x[3 * tile], mid = x[4 * tile];
        Duplicate(zero, 0.f, tile);
        int owner = id_;
        for (int c = 64; c < pitch_; c += 64) {
            const int slots = c / 64 + ((c & 127) == 0);
            for (; owner < slots; owner += lanes_) {
                const int pos = StripeIndex(64 * (owner + 1), c, pitch_);
                DataCopy(x, w_[pos], load);
                Drain<HardEvent::MTE2_V>();
                ApplyScale(x, 64 * (owner + 1), c);
                Adds(h, x, shift, tile);
                PipeBarrier<PIPE_V>();
                Adds(h, h, -shift, tile);
                PipeBarrier<PIPE_V>();
                Sub(l, x, h, tile);
                PipeBarrier<PIPE_V>();
                Adds(mid, l, 12288.f, tile);
                PipeBarrier<PIPE_V>();
                Adds(mid, mid, -12288.f, tile);
                PipeBarrier<PIPE_V>();
                Sub(l, l, mid, tile);
                Drain<HardEvent::V_MTE3>();
                const int corr = BandCorrection(64 * (owner + 1), c, pitch_);
                DataCopy(w_[corr], zero, store);
                DataCopy(u_[corr], mid, store);
                DataCopy(w_[pos], h, store);
                DataCopy(u_[pos], l, store);
                Drain<HardEvent::V_MTE2>();
                Drain<HardEvent::MTE3_V>();
            }
            owner -= slots;
        }
        Barrier();
    }

    template <bool Diagonal>
    __aicore__ inline void PivotRow(LocalTensor<float> x, LocalTensor<float> y,
                                    LocalTensor<float> a, LocalTensor<float> al, int k) {
        auto base = arena_.Get<float>()[7 * tile];
        auto d = base, lowD = base[64], r = base[128], lowR = base[192];
        auto rh = base[256], rl = base[320], p = base[384], e = base[448], tmp = base[512];
        auto q = base[576], qh = base[640], ql = base[704], corr = base[768];
        auto high = x, low = y;
        Drain<HardEvent::V_S>();
        const float bh = a.GetValue(k);
        const float bl = al.GetValue(k);
        Drain<HardEvent::S_V>();
        if constexpr (Diagonal) {
            const float hi = -bh, lo = -bl;
            Duplicate(d, hi, width);
            Duplicate(lowD, lo, width);
            PipeBarrier<PIPE_V>();
            Sqrt(r, d, width);
            PipeBarrier<PIPE_V>();
            Split(rh, rl, r, width);
            Product(p, e, r, r, rh, rl, rh, rl);
            // lowR = ((D_hi-r^2)+D_lo) / (2*r).
            Sub(lowR, d, p, width);
            Muls(tmp, r, 2.0f, width);
            PipeBarrier<PIPE_V>();
            Sub(lowR, lowR, e, width);
            PipeBarrier<PIPE_V>();
            Add(lowR, lowR, lowD, width);
            PipeBarrier<PIPE_V>();
            Div(lowR, lowR, tmp, width);
            PipeBarrier<PIPE_V>();
        } else {
            Duplicate(r, bh, width);
            Duplicate(lowR, bl, width);
            PipeBarrier<PIPE_V>();
            Split(rh, rl, r, width);
        }
        Muls(x, x, -1.0f, width);
        PipeBarrier<PIPE_V>();
        Div(q, x, r, width);
        PipeBarrier<PIPE_V>();
        Split(qh, ql, q, width);
        Product(p, e, q, r, qh, ql, rh, rl);
        // Correct the quotient using its residual against the two
        // parts of the pivot. The stored low part of W is negative.
        Sub(corr, x, p, width);
        Mul(tmp, q, lowR, width);
        PipeBarrier<PIPE_V>();
        Sub(corr, corr, e, width);
        PipeBarrier<PIPE_V>();
        Sub(corr, corr, y, width);
        PipeBarrier<PIPE_V>();
        Sub(corr, corr, tmp, width);
        PipeBarrier<PIPE_V>();
        Div(corr, corr, r, width);
        PipeBarrier<PIPE_V>();
        Add(high, q, corr, width);
        PipeBarrier<PIPE_V>();
        Sub(low, q, high, width);
        PipeBarrier<PIPE_V>();
        Add(low, low, corr, width);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RankLocal(LocalTensor<float> x, LocalTensor<float> y, LocalTensor<float> a,
                                     LocalTensor<float> al, LocalTensor<float> v, LocalTensor<float> vl,
                                     int offset, int rows) {
        const int elems = rows * width;
        auto base = arena_.Get<float>();
        auto p = base[2 * tile], e = base[3 * tile], b = base[4 * tile], s = base[5 * tile],
             c = base[6 * tile];
        auto tmp = base[7 * tile];
        auto ah = tmp[128], at = tmp[192], vh = tmp[384], vt = tmp[448];
        auto ar = tmp[512], lr = tmp[1024], hr = tmp[1536], tr = tmp[2048];
        Split(ah, at, a, height);
        Split(vh, vt, v, width);
        Brcb(ar, a, height / 8, {1, 8});
        Brcb(lr, al, height / 8, {1, 8});
        Brcb(hr, ah, height / 8, {1, 8});
        Brcb(tr, at, height / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        // Each of the eight blocks reads the same scalar broadcast on
        // the left, and a contiguous repeated row on the right.
        const int sh = offset * 8;
        Mul(p, ar[sh], v, width, rows, {1, 0, 1, 8, 1, 0});
        Mul(e, hr[sh], vh, width, rows, {1, 0, 1, 8, 1, 0});
        PipeBarrier<PIPE_V>();
        Sub(e, e, p, elems);
        PipeBarrier<PIPE_V>();
        MulAddDst(e, hr[sh], vt, width, rows, {1, 0, 1, 8, 1, 0});
        PipeBarrier<PIPE_V>();
        MulAddDst(e, tr[sh], vh, width, rows, {1, 0, 1, 8, 1, 0});
        PipeBarrier<PIPE_V>();
        MulAddDst(e, tr[sh], vt, width, rows, {1, 0, 1, 8, 1, 0});
        PipeBarrier<PIPE_V>();
        MulAddDst(e, lr[sh], v, width, rows, {1, 0, 1, 8, 1, 0});
        PipeBarrier<PIPE_V>();
        MulAddDst(e, ar[sh], vl, width, rows, {1, 0, 1, 8, 1, 0});
        // TwoSum(x,p) recovers the low summand even under cancellation.
        Add(s, x, p, elems);
        PipeBarrier<PIPE_V>();
        Sub(b, s, x, elems);
        PipeBarrier<PIPE_V>();
        Sub(c, s, b, elems);
        PipeBarrier<PIPE_V>();
        Sub(b, p, b, elems);
        Sub(c, x, c, elems);
        PipeBarrier<PIPE_V>();
        Add(c, c, b, elems);
        PipeBarrier<PIPE_V>();
        Add(c, c, e, elems);
        PipeBarrier<PIPE_V>();
        Add(y, c, y, elems);
        Adds(x, s, 0.f, elems);
        PipeBarrier<PIPE_V>();
    }

    // x <- x + part. Accumulate the low-order summand separately.
    __aicore__ inline void MergePart(LocalTensor<float> x, LocalTensor<float> y, LocalTensor<float> part) {
        auto base = arena_.Get<float>();
        auto b = base[4 * tile], s = base[5 * tile], c = base[6 * tile];
        Add(s, x, part, tile);
        PipeBarrier<PIPE_V>();
        Sub(b, s, x, tile);
        PipeBarrier<PIPE_V>();
        Sub(c, s, b, tile);
        PipeBarrier<PIPE_V>();
        Sub(b, part, b, tile);
        Sub(c, x, c, tile);
        PipeBarrier<PIPE_V>();
        Add(c, c, b, tile);
        Adds(x, s, 0.0f, tile);
        PipeBarrier<PIPE_V>();
        Add(y, y, c, tile);
        PipeBarrier<PIPE_V>();
    }

    template <bool Diagonal>
    __aicore__ inline void FactorLocal(int panel, int j, int size) {
        auto base = arena_.Get<float>();
        auto d = base[8 * tile], dl = base[9 * tile];
        auto x = Diagonal ? d : base;
        auto y = Diagonal ? dl : base[tile];
        const DataCopyParams copy{64, 8, 8, 0};
        const int at = StripeIndex(panel, j, pitch_);
        DataCopy(x, w_[at], copy);
        auto s1 = base[2 * tile], s2 = base[3 * tile];
        if (panel) {
            const int corr = BandCorrection(panel, j, pitch_);
            DataCopy(y, u_[at], copy);
            DataCopy(s1, w_[corr], copy);
            DataCopy(s2, u_[corr], copy);
        }
        Drain<HardEvent::MTE2_V>();
        if (panel) {
            MergePart(x, y, s1);
            MergePart(x, y, s2);
            auto b = base[4 * tile], s = base[5 * tile], c = base[6 * tile];
            Add(s, x, y, tile);
            PipeBarrier<PIPE_V>();
            Sub(b, s, x, tile);
            PipeBarrier<PIPE_V>();
            Sub(c, s, b, tile);
            PipeBarrier<PIPE_V>();
            Sub(b, y, b, tile);
            Sub(c, x, c, tile);
            PipeBarrier<PIPE_V>();
            Add(c, c, b, tile);
            PipeBarrier<PIPE_V>();
            Adds(x, s, 0.f, tile);
            Adds(y, c, 0.f, tile);
        } else {
            ApplyScale(x, panel, j);
            Duplicate(y, 0.f, tile);
        }
        PipeBarrier<PIPE_V>();
        FactorRows<Diagonal>(x, y, d, dl, size);
    }

    template <bool Diagonal>
    __aicore__ inline void FactorRows(LocalTensor<float> x, LocalTensor<float> y, LocalTensor<float> d,
                                      LocalTensor<float> dl, int size) {
#pragma clang loop unroll(disable)
        for (int k = 0; k < size; k++) {
            const int off = k * width;
            PivotRow<Diagonal>(x[off], y[off], d[off], dl[off], k);
            if (k + 1 < size)
                RankLocal(x[off + width], y[off + width], d[off], dl[off],
                          x[off], y[off], k + 1, size - k - 1);
        }
    }

    // P=128 has no room for digit panels. Keep the two diagonal tiles
    // and the single off-diagonal tile in UB at their points of use.
    __aicore__ inline void SmallRun() {
        if (!id_) {
            auto x = arena_.Get<float>(), y = x[tile], d = x[8 * tile], dl = x[9 * tile];
            const DataCopyParams store{64, 8, 0, 8}, load{64, 8, 8, 0};
            FactorLocal<true>(0, 0, min(order_, height));
            Undo(x, d, 0);
            Drain<HardEvent::V_MTE3>();
            DataCopy(u_[StripeIndex(0, 0, pitch_)], x, store);
            Drain<HardEvent::MTE3_MTE2>();
            Drain<HardEvent::MTE3_V>();
            if (order_ > height) {
                FactorLocal<false>(0, 64, height);
                auto tmp = x[2 * tile];
                Undo(tmp, x, 64);
                Drain<HardEvent::V_MTE3>();
                DataCopy(u_[StripeIndex(0, 64, pitch_)], tmp, store);
                Drain<HardEvent::MTE3_MTE2>();
                Drain<HardEvent::MTE3_V>();
                const int pos = StripeIndex(64, 64, pitch_);
                DataCopy(d, w_[pos], load);
                Drain<HardEvent::MTE2_V>();
                ApplyScale(d, 64, 64);
                Duplicate(dl, 0.f, tile);
                PipeBarrier<PIPE_V>();
#pragma clang loop unroll(disable)
                for (int row = 0; row < height; ++row) {
                    const int off = row * width;
                    RankLocal(d, dl, x[off], y[off], x[off], y[off], 0, height);
                }
                FactorRows<true>(d, dl, d, dl, order_ - height);
                Undo(d, d, 64);
                Drain<HardEvent::V_MTE3>();
                DataCopy(u_[pos], d, store);
                Drain<HardEvent::MTE3_V>();
            }
        }
        Barrier();
    }

    // Form g0, g1, g2 on lattices with steps 1, 1/32 and 1/1024.
    // Keep the normalized FP32 high part, the digit sum and the
    // double-single remainder aligned with the same 64-column slice.
    __aicore__ inline void PackLocal(int panel, int j, GlobalTensor<half> high16) {
        auto x = arena_.Get<float>(), y = x[tile], g = x[2 * tile];
        auto h = x[5 * tile].ReinterpretCast<half>();
        auto full = x[4 * tile], z = x[7 * tile], t = x[3 * tile];
        const DataCopyParams store{64, 8, 0, 8};
        constexpr float shift = 12582912.f;
        Adds(full, x, 0.f, tile);
        PipeBarrier<PIPE_V>();
        Undo(x, x, j);
        Drain<HardEvent::V_MTE3>();
        DataCopy(u_[StripeIndex(panel, j, pitch_)], x, store);
        Adds(g, full, shift, tile);
        PipeBarrier<PIPE_V>();
        Adds(g, g, -shift, tile);
        PipeBarrier<PIPE_V>();
        Cast(h, g, RoundMode::CAST_RINT, tile);
        Sub(z, full, g, tile);
        PipeBarrier<PIPE_V>();
        Adds(t, z, 393216.f, tile);
        PipeBarrier<PIPE_V>();
        Adds(t, t, -393216.f, tile);
        PipeBarrier<PIPE_V>();
        Cast(h[tile], t, RoundMode::CAST_RINT, tile);
        Add(g, g, t, tile);
        PipeBarrier<PIPE_V>();
        Sub(z, full, g, tile);
        PipeBarrier<PIPE_V>();
        Adds(t, z, 12288.f, tile);
        PipeBarrier<PIPE_V>();
        Adds(t, t, -12288.f, tile);
        PipeBarrier<PIPE_V>();
        Cast(h[tile * 2], t, RoundMode::CAST_RINT, tile);
        Add(g, g, t, tile);
        PipeBarrier<PIPE_V>();
        Drain<HardEvent::MTE3_V>();
        Sub(x, full, g, tile);
        PipeBarrier<PIPE_V>();
        Add(x, x, y, tile);
        Drain<HardEvent::V_MTE3>();
        const int span = BandSlots(pitch_);
        const int part = (panel / 64) % span;
        DataCopy(row_[StripeIndex(64 * (2 * span + part), j, pitch_)], full, store);
        DataCopy(row_[StripeIndex(64 * part, j, pitch_)], g, store);
        DataCopy(row_[StripeIndex(64 * (span + part), j, pitch_)], x, store);
        DataCopy(high16[BandDigits(j, pitch_, part)], h, DataCopyParams{192, 4, 0, 4});
        Drain<HardEvent::MTE3_MTE2>();
        Drain<HardEvent::MTE3_V>();
    }

    __aicore__ inline void LocalRun(GlobalTensor<half> high16) {
        PrepareBand();
        auto d = arena_.Get<float>()[8 * tile];
        for (int k = 0; k < order_; k += height) {
            const int size = min(order_ - k, height);
            const int first = k + width + id_ * width;
            const bool live = !id_ || first < pitch_;
            // Readers duplicate a diagonal solve to avoid broadcasting 32 KiB.
            // They must all finish loading u_ before lane 0 replaces its low part.
            if (live)
                FactorLocal<true>(k, k, size);
            Drain<HardEvent::V_MTE3>();
            Barrier();
            if (!id_) {
                auto tmp = arena_.Get<float>();
                Undo(tmp, d, k);
                Drain<HardEvent::V_MTE3>();
                DataCopy(u_[StripeIndex(k, k, pitch_)], tmp, DataCopyParams{64, 8, 0, 8});
                Drain<HardEvent::MTE3_MTE2>();
                Drain<HardEvent::MTE3_V>();
            }
            if (k + height >= order_) {
                Barrier();
                break;
            }
            for (int j = first; j < pitch_; j += lanes_ * width) {
                FactorLocal<false>(k, j, size);
                PackLocal(k, j, high16);
            }
            Barrier();
            CrossCoreSetFlag<2, PIPE_MTE3>(3);
            CrossCoreWaitFlag(8);
        }
    }

  public:
    __aicore__ __attribute__((noinline)) void Run(VectorPool &pool, GlobalTensor<float> w, GlobalTensor<float> u,
                                                   GlobalTensor<float> result, int order, int pitch, int id,
                                                   int lanes, GM_ADDR storage) {
        // Two working tiles, six scratch tiles, two diagonal tiles and
        // pitch FP32 scales. At order 8192 this uses the entire 192 KiB UB.
        pool.InitBuffer(arena_, (10 * tile + pitch) * sizeof(float));
        w_ = w;
        u_ = u;
        row_ = result;
        order_ = order;
        pitch_ = pitch;
        id_ = id;
        lanes_ = lanes;
        Equilibrate();
        if (order > 128) {
            GlobalTensor<half> high16;
            high16.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(storage));
            LocalRun(high16);
            return;
        }
        SmallRun();
    }
};
} // namespace llt
