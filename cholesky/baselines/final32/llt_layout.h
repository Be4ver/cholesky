#pragma once
#include <cstdint>

// Shared host/device format. A slot is one (panel epoch, AIC) pair. Its
// [begin,end) range indexes immutable V2 records for this invocation.
namespace llt {
constexpr int kPanel = 64;
constexpr int kStripe = 128;
constexpr int kMaxCores = 20;
constexpr int kInverseElements = kPanel * kPanel;
#ifdef LLT_FP32
constexpr int kElementBytes = 4;
#else
constexpr int kElementBytes = 2;
#endif
// The descriptor length field has room for four tiles. Never exceed the
// capacity of one L1 slot. The host and device use the same build options.
#if defined(LLT_FP32) || defined(LLT_PAIR_UPDATES)
constexpr int kGroup = 2;
#else
constexpr int kGroup = 4;
#endif
constexpr int kCoordBits = 9;
constexpr uint32_t kCoordMask = (1u << kCoordBits) - 1;
constexpr int kLengthShift = 3 * kCoordBits;
constexpr int kVersionShift = kLengthShift + 2;
constexpr uint32_t kVersion = 2;
static_assert(kVersionShift == 29 && kStripe == 2 * kPanel);

// Element offsets must fit signed int on the device. 362 stripes is the
// largest 128-aligned square under that limit.
constexpr int kMaxOrder = 362 * kStripe;
static_assert(int64_t(kMaxOrder) * kMaxOrder + kMaxCores * kInverseElements <= INT32_MAX);
static_assert(kMaxOrder / kStripe <= kCoordMask);

#ifdef LLT_DEVICE_CODE
#define LLT_INLINE __aicore__ inline
#ifdef LLT_FP32
using Element = float;
#else
using Element = half;
#endif
constexpr int kBlock = 32 / sizeof(Element);  // elements per 32-byte DMA block
constexpr int kL1Tiles = (128 * 1024) / (kStripe * kStripe * sizeof(Element));
constexpr int kL0Step = (32 * 1024) / (kStripe * sizeof(Element));
static_assert(sizeof(Element) == kElementBytes);
static_assert(kGroup <= kL1Tiles && kStripe % kL0Step == 0);
#else
#define LLT_INLINE inline
#endif

// Advance by an odd number of 64-element panels between consecutive
// file rows on the device. The last supported pitch needs the original
// stride to keep all signed element offsets representable.
LLT_INLINE int MatrixPitch(int pitch) {
    return pitch < kMaxOrder ? pitch + kPanel : pitch;
}
static_assert(int64_t(kMaxOrder - kStripe) * (kMaxOrder - kStripe + kPanel) <= INT32_MAX);

// GM workspace stripes are [column / 128][row][column % 128]. An entire
// 128x128 tile, or 1..4 adjacent K tiles, can be transferred contiguously.
LLT_INLINE int StripeIndex(int row, int col, int pitch) {
    return (col & ~(kStripe - 1)) * pitch + row * kStripe + (col & (kStripe - 1));
}

struct UpdateV2 {
    uint32_t word;
    LLT_INLINE int Col() const { return word & kCoordMask; }
    LLT_INLINE int Row() const { return (word >> kCoordBits) & kCoordMask; }
    LLT_INLINE int Start() const { return (word >> (2 * kCoordBits)) & kCoordMask; }
    LLT_INLINE int Count() const { return 1 + ((word >> kLengthShift) & 3u); }
};

// Physical AIC c owns all column stripes s such that s % cores == c.
// Rotate its logical slot so slot 0 always handles the current diagonal.
LLT_INLINE int FirstStripeOffset(int epoch, int core, int cores) {
    return (core + cores - (epoch / 2) % cores) % cores;
}

// One contiguous FP32 inverse per AIC and its paired AIV, outside the
// stripe matrix. Only a matching counterparty may access that slot.
LLT_INLINE int InverseIndex(int pitch, int core) {
    return pitch * pitch + core * kInverseElements;
}

#undef LLT_INLINE

// Optional diagnostic output only. Each endpoint owns a 128-byte GM record.
// AIV endpoints occupy [0, 2*B), AIC endpoints [2*B, 3*B).
constexpr int kTraceWords = 32;
enum Phase {
    TOTAL, INPUT, PANEL, PANEL_BARRIER, OUTPUT, WAIT_UPDATE,
    WAIT_PANEL, SOLVE, CRITICAL, UPDATE_BARRIER, UPDATE_ROW, BACKGROUND, PHASE_COUNT
};
}  // namespace llt
