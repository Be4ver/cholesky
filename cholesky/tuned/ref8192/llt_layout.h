#pragma once
#include <cstdint>

// Shared host/device format. A slot is one (panel epoch, AIC) pair. Its
// [begin,end) range indexes immutable V2 records for this invocation.
namespace llt {
constexpr int kPanel = 64;
constexpr int kStripe = 128;
constexpr int kMaxCores = 20;
constexpr int kInverseElements = kPanel * kPanel;
constexpr int kElementBytes = 4;
// Up to 2 consecutive K tiles per V2 descriptor.
constexpr int kGroup = 2;
constexpr int kCoordBits = 9;
constexpr uint32_t kCoordMask = (1u << kCoordBits) - 1;
constexpr int kLengthShift = 3 * kCoordBits;
constexpr int kVersionShift = kLengthShift + 2;
constexpr uint32_t kVersion = 2;
static_assert(kVersionShift == 29 && kStripe == 2 * kPanel);

// Addresses are signed int element offsets. Private inverse slots follow W.
constexpr int kMaxOrder = 8192;
static_assert(2LL * (kMaxOrder + kPanel) * kMaxOrder + kMaxCores * (kInverseElements + 80) < INT32_MAX);
static_assert(kMaxOrder / kStripe <= kCoordMask);

#ifdef LLT_DEVICE_CODE
#define LLT_INLINE __aicore__ inline
using Element = float;
constexpr int kBlock = 32 / sizeof(Element); // elements per 32-byte DMA block
constexpr int kL1Tiles = (128 * 1024) / (kStripe * kStripe * sizeof(Element));
constexpr int kL0Step = (32 * 1024) / (kStripe * sizeof(Element));
static_assert(sizeof(Element) == kElementBytes);
static_assert(kL1Tiles == 2 && kStripe == 2 * kL0Step);
#else
#define LLT_INLINE inline
#endif

// Avoid a power-of-two stride between adjacent input/output rows.
LLT_INLINE int MatrixPitch(int pitch) {
    return pitch + kPanel;
}

// GM workspace stripes are [column / 128][row][column % 128]. An entire
// 128x128 tile, or adjacent K tiles, can be transferred contiguously.
constexpr int kPadRows = 64;
LLT_INLINE int Storage(int pitch) {
    return (pitch + kPadRows) * pitch;
}
LLT_INLINE int StripeIndex(int row, int col, int pitch) {
    return (col & ~(kStripe - 1)) * (pitch + kPadRows) + row * kStripe + (col & (kStripe - 1));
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
    return Storage(pitch) + core * kInverseElements;
}

LLT_INLINE int OutputSlot(int lane) {
    return lane;
}
LLT_INLINE int OutputLanes(int lanes) {
    return lanes;
}

// Input rows contain 128 values per Schur stripe. A half stripe spans
// 64 input columns. All diagonal stripes are always loaded first.
LLT_INLINE int InputSpan(int i, int cut) {
    return 2 * ((cut && i >= cut ? cut : i) + 1);
}
LLT_INLINE int InputColumn(int i, int j, int cut) {
    return cut && j >= 2 * cut ? 2 * i + (j & 1) : j;
}

constexpr int kDeferredBatches = 4;
LLT_INLINE int InitialStripes(int pitch, int cores) {
    const int s = pitch / 128;
    if (s < 10 || cores < 3)
        return 0;
    const int cut = s - cores * kDeferredBatches;
    return cut > 5 ? cut : 5;
}
// Last half of a tile is published by the end of this epoch.
LLT_INLINE int PublishAt(int stripes, int cores, int r, int c) {
    const int cut = InitialStripes(stripes * 128, cores);
    if (!cut || r < cut || r == c)
        return 0;
    int last = (r - cut) * (2 * stripes - cut - r - 1) + 2 * (c - r) - 1;
    return 1 + last / (cores * kDeferredBatches);
}
// After early FIX/5, the last raw tile in this group is globally
// released at 5 of 2*end+1. Its prefetch must follow that collective.
LLT_INLINE bool CanPrefetch(UpdateV2 job, int epoch) {
    return 2 * (job.Start() + job.Count()) < epoch - 1;
}
#undef LLT_INLINE

// Optional diagnostic output only. Each endpoint owns a 128-byte GM record.
// AIV endpoints occupy [0, 2*B), AIC endpoints [2*B, 3*B).
constexpr int kTraceWords = 32;
enum Phase {
    TOTAL,
    INPUT,
    PANEL,
    PANEL_BARRIER,
    OUTPUT,
    WAIT_UPDATE,
    WAIT_PANEL,
    SOLVE,
    CRITICAL,
    UPDATE_BARRIER,
    UPDATE_ROW,
    BACKGROUND,
    PHASE_COUNT
};
} // namespace llt
