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

// Input A has pitch logical rows, each padded to MatrixPitch(pitch).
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
    TBuf<TPosition::VECCALC> scratch_, mask_;

  public:
    __aicore__ inline void Run(VectorPool &pool, GlobalTensor<Element> a, GlobalTensor<float> work,
                               int pitch, int lane, int lanes, int cut) {
        constexpr int elements = kStripe * kPanel;
        pool.InitBuffer(read_, 2, elements * sizeof(Element));
        pool.InitBuffer(write_, 2, elements * sizeof(float));
        pool.InitBuffer(scratch_, elements * sizeof(Element));
        // Each Select repeat consumes 64 FP32 mask bits. Mirror the
        // valid lower half even when the unused upper half is all NaN.
        constexpr int maskWords = kBlock / 8;
        pool.InitBuffer(mask_, 64 * maskWords * sizeof(uint64_t));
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
        int i = 0, j = lane;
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
            read_.FreeTensor(x);
            auto z = write_.AllocTensor<float>();
            Muls(z, y, -1.0f, elements);
            write_.EnQue(z);
            z = write_.DeQue<float>();
            DataCopy(work[StripeIndex(j * kPanel, i * kStripe, pitch)], z, elements);
            write_.FreeTensor(z);
            i = di;
            j = dj;
        }
        // Drain MTE3 before the same UB is reused by the panel and output.
        Drain<HardEvent::MTE3_V>();
    }
};

// Each even AIV owns one private FP32 inverse slot for its paired AIC.
// Only lane zero publishes the diagonal factor. All lanes emit output.
class Panel {
    static constexpr int stride = kPanel; // one FP32 vector per row
    static constexpr int blocks = stride / 8;
    static constexpr int scales = 512; // after 64 contiguous 8-float broadcasts
    TQue<QuePosition::VECIN, 1> read_;
    TBuf<TPosition::VECCALC> tmp_, diagonal_, offsets_, mask_;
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
    __aicore__ inline void Factor64(LocalTensor<float> x, LocalTensor<float> coeff,
                                    LocalTensor<float> unit) {
        auto d = coeff[scales];
        auto scale = coeff[scales + 512];
        Duplicate(unit, 2.f, 4096);
#pragma clang loop unroll_count(4)
        for (int j = 0; j < kPanel; ++j) {
            auto row = x[j * stride];
            auto norm = unit[j * stride];
            Brcb(coeff, row, 8, {1, 8});
            uint64_t keep[2] = {~(uint64_t(1) << j), 0};
            Div(norm, row, coeff[j * 8], keep, 1, {1, 1, 0, 8, 8, 0});
            Muls(d[j * 8], coeff[j * 8], -1.f, 8 * (64 - j));
            if (j < 63) {
                MulAddDst(x[(j + 1) * stride], norm, d[8 * (j + 1)], 64, 63 - j, {1, 1, 0, blocks, 0, 1});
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
        pool.InitBuffer(read_, 1, stride * 64 * sizeof(float));
        pool.InitBuffer(tmp_, 2048 * sizeof(float));
        pool.InitBuffer(diagonal_, stride * 64 * sizeof(Element));
        pool.InitBuffer(offsets_, 64 * sizeof(uint32_t));
        pool.InitBuffer(mask_, 64 * sizeof(uint64_t));
        if ((lane_ & 1) == 0) {
            auto offsets = offsets_.Get<uint32_t>();
            auto lower = mask_.Get<uint64_t>();
            for (int j = 0; j < kPanel; ++j) {
                lower.SetValue(j, ~uint64_t(0) >> (63 - j));
                offsets.SetValue(j, j * 32); // Gather uses byte offsets
            }
            Drain<HardEvent::S_V>();
        }
    }

    __aicore__ inline void Run(int k, int cores) {
        if (lane_ & 1)
            return;
        // Only a lane with an active Solve needs a private inverse.
        // Lane 0 always factors the diagonal and publishes U, even on the tail.
        if (lane_) {
            const int tail = k + kPanel;
            const int slot = FirstStripeOffset(tail / kPanel, lane_ / 2, cores);
            if (tail >= order_ || (tail & ~127) + slot * kStripe >= pitch_)
                return;
        }
        auto x = read_.AllocTensor<float>();
        DataCopy(x, work_[StripeIndex(k, k, pitch_)], DataCopyParams{64, 8, 8, blocks - 8});
        read_.EnQue(x);
        x = read_.DeQue<float>();
        if (order_ - k < kPanel)
            SetDiagonal(x, order_ - k, -1.0f);
        auto coeff = tmp_.Get<float>();
        auto unit = diagonal_.Get<float>();
        Factor64(x, coeff, unit);
        if (lane_ == 0) {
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

// Transpose completed U with a one-epoch delay. Only the valid lower
// triangle of the separate result matrix is defined at the device boundary.
class RowOutput {
    TQue<QuePosition::VECIN, 1> read_;
    TQue<QuePosition::VECOUT, 1> write_;
    GlobalTensor<Element> factor_, output_;
    int pitch_, ioPitch_, lane_, lanes_;

  public:
    __aicore__ inline void Init(VectorPool &pool, GlobalTensor<Element> factor,
                                GlobalTensor<Element> output, int pitch, int lane, int lanes) {
        factor_ = factor;
        output_ = output;
        pitch_ = pitch;
        ioPitch_ = MatrixPitch(pitch);
        lane_ = lane;
        lanes_ = lanes;
        pool.InitBuffer(read_, 1, 64 * 128 * sizeof(Element));
        pool.InitBuffer(write_, 1, 64 * 128 * sizeof(Element));
    }

    int lateRow_, lateHalf_;
    __aicore__ inline void StartLater(int cut) {
        lateRow_ = cut;
        lateHalf_ = lane_ / 2;
    }
    // Only odd lanes stream deferred input. Flag 3 of epoch i+1
    // and its following FIX collective release the preceding writes.
    __aicore__ inline void Later(GlobalTensor<float> a, GlobalTensor<float> work) {
        const int n = pitch_ / 128;
        while (lateRow_ + 1 < n && lateHalf_ >= 2 * (n - 1 - lateRow_)) {
            lateHalf_ -= 2 * (n - 1 - lateRow_);
            lateRow_++;
        }
        if (lateRow_ + 1 >= n)
            return;
        const int col = (lateRow_ + 1 + lateHalf_ / 2) * 128;
        const int row = 128 * lateRow_ + 64 * (lateHalf_ & 1);
        lateHalf_ += lanes_ / 2;
        auto x = read_.AllocTensor<float>();
        DataCopy(x, a[col * ioPitch_ + row],
                 DataCopyParams{128, 8, static_cast<uint16_t>((ioPitch_ - 64) / 8), 0});
        read_.EnQue(x);
        x = read_.DeQue<float>();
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
        Muls(y, y, -1.0f, 8192);
        write_.EnQue(y);
        y = write_.DeQue<float>();
        DataCopy(work[StripeIndex(row, col, pitch_)], y, 8192);
        write_.FreeTensor(y);
    }
    // Match the physical solve owner for each stripe. Unlike the
    // diagonal, peer columns are not published by this epoch's 5.
    __aicore__ inline void Emit(int k) {
        if (k < 0)
            return;
        for (int col =
                 (k & ~127) +
                 (FirstStripeOffset(k / 64, lane_ / 2, lanes_ / 2) + (lane_ & 1) * (lanes_ / 2)) * kStripe;
             col < pitch_; col += OutputLanes(lanes_) * kStripe) {
            auto x = read_.AllocTensor<Element>();
            DataCopy(x, factor_[StripeIndex(k, col, pitch_)], 64 * 128);
            read_.EnQue(x);
            x = read_.DeQue<Element>();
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
            read_.FreeTensor(x);
            write_.EnQue(y);
            y = write_.DeQue<Element>();
            DataCopy(output_[col * ioPitch_ + k], y,
                     DataCopyParams{128, 64 / kBlock, 0, static_cast<uint16_t>((ioPitch_ - 64) / kBlock)});
            write_.FreeTensor(y);
        }
    }
};
} // namespace llt
