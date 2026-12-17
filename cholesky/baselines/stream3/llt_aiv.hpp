#pragma once

#include "kernel_operator.h"
#include "llt_layout.h"

namespace llt {
using namespace AscendC;
using VectorPool = TBufPool<TPosition::VECCALC, 16>;

template<HardEvent Event>
__aicore__ inline void Drain() {
    const auto event = GetTPipePtr()->FetchEventID(Event);
    SetFlag<Event>(event);
    WaitFlag<Event>(event);
}

// Input A has pitch logical rows, each padded to MatrixPitch(pitch).
// Read only the lower block triangle. Each transposed tile becomes a
// contiguous 64x128 FP32 patch of the negative Schur complement.
class Input {
    TQue<QuePosition::VECIN, 1> read_;
    TQue<QuePosition::VECOUT, 1> write_;
    TBuf<TPosition::VECCALC> scratch_, mask_;

public:
    __aicore__ inline void Run(VectorPool &pool, GlobalTensor<Element> a, GlobalTensor<float> work,
                              int pitch, int lane, int lanes) {
        constexpr int elements = kStripe * kPanel;
        pool.InitBuffer(read_, 2, elements * sizeof(Element));
        pool.InitBuffer(write_, 2, elements * sizeof(float));
        pool.InitBuffer(scratch_, elements * sizeof(Element));
        // Each Select repeat consumes 128 mask bits for half and 64 for
        // float. Mirror the valid lower triangle even for a NaN upper.
        constexpr int maskWords = kBlock / 8;
        pool.InitBuffer(mask_, 64 * maskWords * sizeof(uint64_t));
        auto upper = mask_.Get<uint64_t>();
        for (int r = 0; r < 64; ++r) {
            upper.SetValue(maskWords * r, ~uint64_t(0) << r);
            if constexpr (maskWords == 2) upper.SetValue(2 * r + 1, 0);
        }
        Drain<HardEvent::S_V>();
        const int ioPitch = MatrixPitch(pitch);
        const DataCopyParams tile{128, 64 / kBlock, static_cast<uint16_t>((ioPitch - 64) / kBlock), 0};
        // There are i*(i+1) patches before stripe i in the triangle.
        for (int i = 0; i < pitch / kStripe; ++i) {
            int first = (lane + lanes - (i * (i + 1)) % lanes) % lanes;
            for (int j = first; j < 2 * (i + 1); j += lanes) {
                auto x = read_.AllocTensor<Element>();
                DataCopy(x, a[i * kStripe * ioPitch + j * kPanel], tile);
                read_.EnQue(x);
                x = read_.DeQue<Element>();
                auto y = scratch_.Get<Element>();
                uint64_t src[16], dst[16];
                // b32 has two adjacent destination blocks per output row,
                // b16 has one. In either case an instruction reads 16 rows.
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
                    Select(y[offset], upper, y[offset], x[offset * kPanel],
                           SELMODE::VSEL_TENSOR_TENSOR_MODE, 64, 64, {1, 1, 1, 128 / kBlock, 128 / kBlock, 64 / kBlock});
                    PipeBarrier<PIPE_V>();
                }
                read_.FreeTensor(x);
                auto z = write_.AllocTensor<float>();
#ifdef LLT_FP32
                Muls(z, y, -1.0f, elements);
#else
                Cast(z, y, RoundMode::CAST_NONE, elements);
                Muls(z, z, -1.0f, elements);
#endif
                write_.EnQue(z);
                z = write_.DeQue<float>();
                DataCopy(work[StripeIndex(j * kPanel, i * kStripe, pitch)], z, elements);
                write_.FreeTensor(z);
            }
        }
        // Drain MTE3 before the same UB is reused by the panel and output.
        Drain<HardEvent::MTE3_V>();
    }
};

// Each even AIV owns one private FP32 inverse slot for its paired AIC.
// Only lane zero publishes the diagonal factor. All lanes emit output.
class Panel {
    static constexpr int stride = kPanel;  // one FP32 vector per row
    static constexpr int blocks = stride / 8;
    static constexpr int scales = 512;  // after 64 contiguous 8-float broadcasts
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

    // S = L L^T. Start with X = -S and let D[j] = L[j,j]^2. During
    // elimination the trailing square is symmetric. The normalized pivot
    // row normally has -1 on the diagonal. Using -2 for just the update
    // changes X[r,j] into -X[j,r] and starts column j of the inverse.
    // After restoring the diagonal and scaling rows by -sqrt(D), the
    // upper and lower triangles hold L^T and L^{-1} D, sharing sqrt(D).
    __aicore__ inline void Factor64(LocalTensor<float> x, LocalTensor<float> coeff) {
        auto d = coeff[scales];
        auto scale = coeff[scales + 512];
        #pragma clang loop unroll_count(4)
        for (int j = 0; j < kPanel; ++j) {
            auto row = x[j * stride];
            Brcb(coeff, row, 8, {1, 8});
            Muls(d[j * 8], coeff[j * 8], -1.0f, 8);
            Div(row, row, d[j * 8], 64, 1, {1, 1, 0, 8, 8, 0});
            if (j < 63) {
                uint64_t pivot[2] = {uint64_t(1) << j, 0};
                Duplicate(row, -2.0f, pivot, 1, 1, 8);
                MulAddDst(x[(j + 1) * stride], row, coeff[8 * (j + 1)],
                          64, 63 - j, {1, 1, 0, blocks, 0, 1});
            }
        }
        SetDiagonal(x, 0, -1.0f);
        Sqrt(scale, d, 512);
        Muls(scale, scale, -1.0f, 512);
        Mul(x, x, scale, 64, 64, {1, 1, 0, blocks, blocks, 1});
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
                offsets.SetValue(j, j * 32);  // Gather uses byte offsets
            }
            Drain<HardEvent::S_V>();
        }
    }

    __aicore__ inline void Run(int k) {
        if (lane_ & 1) return;
        auto x = read_.AllocTensor<float>();
        DataCopy(x, work_[StripeIndex(k, k, pitch_)], DataCopyParams{64, 8, 8, blocks - 8});
        read_.EnQue(x);
        x = read_.DeQue<float>();
        if (order_ - k < kPanel) SetDiagonal(x, order_ - k, -1.0f);
        auto coeff = tmp_.Get<float>();
        Factor64(x, coeff);
        if (lane_ == 0) {
            auto y = diagonal_.Get<Element>();
#ifdef LLT_FP32
            DataCopy(y, x, stride * 64);
#else
            Cast(y, x, RoundMode::CAST_RINT, stride * 64);
#endif
            Drain<HardEvent::V_MTE3>();
            DataCopy(factor_[StripeIndex(k, k, pitch_)], y, DataCopyParams{64, 64 / kBlock, 0, 64 / kBlock});
        }
        if (k + kPanel < order_) {
            // Divide L^{-1} D column-wise by -D. The paired AIC reads
            // this full-precision -L^{-1} before the slot can be reused.
            auto minusD = coeff[scales + 1024];
            Gather(minusD, coeff[scales], offsets_.Get<uint32_t>(), 0, kPanel);
            Muls(minusD, minusD, -1.0f, kPanel);
            Select(x, mask_.Get<uint64_t>(), x, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                   64, 64, {1, 1, 1, blocks, blocks, 8});
            Div(x, x, minusD, 64, 64, {1, 1, 1, blocks, blocks, 0});
            Drain<HardEvent::V_MTE3>();
            DataCopy(work_[InverseIndex(pitch_, lane_ / 2)], x, DataCopyParams{64, 8, blocks - 8, 0});
        }
        Drain<HardEvent::MTE3_V>();
        read_.FreeTensor(x);
    }
};

// Read completed panels with one epoch of lag. Output is the lower
// triangle in the original row-major buffer. The upper triangle is unused.
class SplitPanel {
    static constexpr int elems = 32 * kStripe;
    TQue<QuePosition::VECIN,1> input_;
    TQue<QuePosition::VECOUT,1> out_;
    TBuf<TPosition::VECCALC> tmp_;
    GlobalTensor<float> raw_;
    GlobalTensor<half> hi_, lo_;
    int pitch_;
public:
    __aicore__ inline void Init(VectorPool &pool, GM_ADDR panels, int pitch) {
        pitch_ = pitch;
        auto ptr = reinterpret_cast<__gm__ float *>(panels);
        auto shadows = reinterpret_cast<__gm__ half *>(ptr + pitch*pitch);
        raw_.SetGlobalBuffer(ptr);
        hi_.SetGlobalBuffer(shadows);
        lo_.SetGlobalBuffer(shadows + 128*128);
        pool.InitBuffer(input_, 1, elems*sizeof(float));
        pool.InitBuffer(out_, 1, 2*elems*sizeof(half));
        pool.InitBuffer(tmp_, elems*sizeof(float));
    }
    __aicore__ inline void Run(int k, int lane, int lanes) {
        for (int col = (k/128 + 2 + lane)*128; col < pitch_; col += lanes*128) {
            for (int j=0; j<2; ++j) {
                const int off = StripeIndex(k+32*j, col, pitch_);
                auto x = input_.AllocTensor<float>();
                DataCopy(x, raw_[off], elems);
                input_.EnQue(x);
                x = input_.DeQue<float>();
                auto h = out_.AllocTensor<half>();
                auto t = tmp_.Get<float>();
                Cast(h, x, RoundMode::CAST_RINT, elems);
                PipeBarrier<PIPE_V>();
                Cast(t, h, RoundMode::CAST_NONE, elems);
                PipeBarrier<PIPE_V>();
                Sub(t, x, t, elems);
                PipeBarrier<PIPE_V>();
                Cast(h[elems], t, RoundMode::CAST_RINT, elems);
                input_.FreeTensor(x);
                out_.EnQue(h);
                h = out_.DeQue<half>();
                const int packed = off + StripeIndex(k & ~127, col, pitch_);
                DataCopy(hi_[packed], h, elems);
                DataCopy(lo_[packed], h[elems], elems);
                out_.FreeTensor(h);
            }
        }
    }
};
class RowOutput {
    TQue<QuePosition::VECIN, 1> read_;
    TQue<QuePosition::VECOUT, 1> write_;
    GlobalTensor<Element> factor_, output_;
    int pitch_, ioPitch_, lane_, lanes_;

public:
    __aicore__ inline void Init(VectorPool &pool, GlobalTensor<Element> factor, GlobalTensor<Element> output,
                               int pitch, int lane, int lanes) {
        factor_ = factor;
        output_ = output;
        pitch_ = pitch;
        ioPitch_ = MatrixPitch(pitch);
        lane_ = lane;
        lanes_ = lanes;
        pool.InitBuffer(read_, 1, 64 * 128 * sizeof(Element));
        pool.InitBuffer(write_, 1, 64 * 128 * sizeof(Element));
    }

    __aicore__ inline void Emit(int k) {
        if (k < 0) return;
        for (int col = (k & ~127) + lane_ * kStripe; col < pitch_; col += lanes_ * kStripe) {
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
}  // namespace llt
