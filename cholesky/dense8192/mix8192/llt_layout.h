#pragma once
#include <cstdint>

// Shared host/device format. A slot is one (panel epoch, AIC) pair. Its
// [begin,end) range indexes immutable V2 records for this invocation.
namespace llt {
// The CLI records the final status. 5, 8 and 9 are outcomes only.
// Each fresh pass selects its arithmetic before any operand prefetch.
enum UpdateMode : int {
    kFull = 1,
    kRotated = 2,
    kThree = 3,
    kCompact = 4,
    kReplayed = 5,
    kGrid = 6,
    kAccurate = 7,
    kCorrected = 8,
    kDeepReplay = 9,
    kShort = 10,
    kBlended = 11
};
constexpr int kPanel = 64;
constexpr int kStripe = 128;
constexpr int kMaxCores = 20;
constexpr int kInverseElements = kPanel * kPanel;
constexpr int kElementBytes = 4;
// Up to 3 consecutive K tiles per V2 descriptor.
constexpr int kGroup = 3;
constexpr int kCoordBits = 9;
constexpr uint32_t kCoordMask = (1u << kCoordBits) - 1;
constexpr int kLengthShift = 3 * kCoordBits;
constexpr int kVersionShift = kLengthShift + 2;
constexpr uint32_t kVersion = 2;
static_assert(kVersionShift == 29 && kStripe == 2 * kPanel);

// Addresses are signed int element offsets, including the half shadow
// views of U and W, and the private inverse and metadata areas following W.
constexpr int kMaxOrder = 8192;
static_assert(2LL * (kMaxOrder + kPanel) * kMaxOrder + kMaxCores * (kInverseElements + 80) + 31 <
              INT32_MAX);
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

// Late target rows use both cross corrections. An operand in a
// late column has both encodings. The AIC chooses before prefetch.
LLT_INLINE bool UsePair(int mode, int row, int pitch) {
    return mode == kBlended && 16 * row < 11 * (pitch / kStripe);
}
LLT_INLINE bool Boosted(int mode) { return mode == kBlended || mode == kThree; }
LLT_INLINE bool CheckEnergy(int mode) { return mode == kBlended || mode == kShort; }

// A and L use their natural FP32 row-major stride.
LLT_INLINE int MatrixPitch(int pitch) {
    return pitch;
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

// Half-element address for the shadow of the 128x128 U tile (k,col).
// Its logical destination is raw tile (P-col+k,P-128-col). For
// col>=k+256 this lies strictly below the block diagonal, in bounds,
// and the map is injective. Consecutive k remain contiguous in GM.
LLT_INLINE int ShadowIndex(int k, int col, int pitch) {
    return 2 * StripeIndex(pitch - col + k, pitch - kStripe - col, pitch);
}

// For a source column c>=k+256 the low triangle of digit scratch is
// available for 2*(c-128) half rows; the same space fits above its
// diagonal in the upper triangle. Each plane has stride 128.
LLT_INLINE int GridIndex(int k, int col, int pitch, int plane) {
    const int base = plane < 2 ? ShadowIndex(0, col, pitch) : 2 * StripeIndex(0, col, pitch);
    return base + (k + (plane & 1) * (col - 128)) * 128;
}

// One signed pair expands two original rows to three half rows.
// k is in original element rows, aligned to the 32-row split chunk.
LLT_INLINE int ShortIndex(int k, int col, int pitch) {
    return ShadowIndex(0, col, pitch) + k * 192;
}

// Only r>=2 and c>=r receive background contributions. The FP32
// correction for each such tile lives in the spare lower triangle of W.
// A local 64-column or 64-row offset preserves the same 128-wide stride.
LLT_INLINE int CorrectionIndex(int row, int col, int pitch) {
    const int tileRow = (row & ~127) - 128;
    const int tileCol = col & ~127;
    return ShadowIndex(tileRow, tileCol, pitch) / 2 + (row & 127) * 128 + (col & 127);
}

// The first pending half stripe uses each column stripe's 64 padding
// rows. Later corrections lie in unused lower 128x128 tiles.
LLT_INLINE int BandCorrection(int row, int col, int pitch) {
    return row == 64 ? StripeIndex(pitch, col, pitch) : CorrectionIndex(row, col, pitch);
}

// The auxiliary planes are scratch until all bands have been consumed. Per column
// stripe and band, reserve 192 FP32 rows followed by 192 FP16 rows.
// Pair two bands when the 576-row (FP32-equivalent) scratch fits.
LLT_INLINE int BandSpan(int pitch) {
    return pitch >= 512 ? 2 : 1;
}
// Two alternating pairs of bands. At pitch=1152, 4*288 rows fit.
// One pair remains read-only in Cube while the other is written.
LLT_INLINE int BandSlots(int pitch) {
    return pitch >= 1152 ? 4 : BandSpan(pitch);
}
LLT_INLINE int BandDigits(int col, int pitch, int part = 0) {
    return 2 * StripeIndex(192 * BandSlots(pitch), col & ~127, pitch)
           + 192 * 128 * part + (col & 127);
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

// MTE3 writes three blocks of 8 floats per AIV lane. After the last
// panel, the same area holds output bounds and the minimum squared pivot.
// Give each AIC a private 128-byte status line, published by its odd AIV.
LLT_INLINE int BoundsIndex(int pitch, int cores) {
    return InverseIndex(pitch, cores);
}
LLT_INLINE int ModeIndex(int pitch, int cores, int core) {
    return BoundsIndex(pitch, cores) + ((48 * cores + 31) & ~31) + 32 * core;
}

// Each triple owns a prefix of neutral rows written along with its
// first chunk. Length-dependent offsets never include a later panel.
constexpr int kSeedRows = 8;
LLT_INLINE int PackedRows(int n) {
    return n == 3 ? 512 : n == 2 ? 352 : 176;
}
LLT_INLINE int PrefixRows(int n) {
    return n == 3 ? 8 : n == 2 ? 0 : 4;
}
LLT_INLINE int ChunkRows(int r) {
    return r == 2 ? 42 : 43;
}
LLT_INLINE int ChunkStart(int r) {
    return kSeedRows + (r == 2 ? 344 : r == 1 ? 172 : 0);
}

LLT_INLINE int OutputSlot(int lane) {
    return lane & 1 ? lane / 2 : -1;
}
LLT_INLINE int OutputLanes(int lanes) {
    return lanes / 2;
}

// Split of the last half-panel happens after 8 of epoch 2*end.
// The next paired 3 and then collective 5 release it in epoch 2*end+1.
LLT_INLINE bool CanPrefetch(UpdateV2 job, int epoch) {
    return 2 * (job.Start() + job.Count()) < epoch - 1;
}

// In the optional streaming region the diagonal is always resident.
// Input rows contain 128 values per Schur stripe. A half stripe spans
// 64 input columns. Negative cut, if present, selects the complement.
LLT_INLINE int InputSpan(int i, int cut) {
    if (cut < 0)
        return 2 * (i + cut);
    return 2 * ((cut && i >= cut ? cut : i) + 1);
}
LLT_INLINE int InputColumn(int i, int j, int cut) {
    if (cut < 0)
        return j - 2 * cut;
    return cut && j >= 2 * cut ? 2 * i + (j & 1) : j;
}

constexpr int kDoubleEpochs = 26;
constexpr int kInputGroup = 8;
LLT_INLINE int InitialStripes(int pitch, int cores) {
    return pitch == 8192 && cores == 20 ? 16 : 0;
}
// The deferred input is grouped by block rows. Within a group, iterate
// over columns first and then increasing row numbers. Publish only after
// the core that owns the second half has issued its paired publication.
LLT_INLINE int PublishAt(int stripes, int cores, int r, int c) {
    const int cut = InitialStripes(stripes * 128, cores);
    if (!cut || r < cut || r == c)
        return 0;
    const int g = kInputGroup;
    const int a = cut + (r - cut) / g * g;
    const int t = c - a;
    const int inside = t < g ? t * (t - 1) / 2 : g * (g - 1) / 2 + (t - g) * g;
    const int last = (a - cut) * (2 * stripes - cut - a - 1) + 2 * (inside + r - a) + 1;
    const int batch = last / cores;
    const int issue = batch < 2 * kDoubleEpochs ? 1 + batch / 2 : 1 + batch - kDoubleEpochs;
    // Round conservatively to a stripe boundary. The next paired 3,
    // and hence collective 5, precede reads in every permitted epoch.
    return (issue + 1) & ~1;
}
// Invert the position in a triangular prefix plus a rectangular
// remainder. The column loop visits min(column, g) source block rows.
LLT_INLINE void DecodePair(int p, int &r, int &c) {
    constexpr int g = kInputGroup;
    if (p < g * (g - 1) / 2) {
        c = 1;
        while (p >= c) {
            p -= c;
            ++c;
        }
        r = p;
    } else {
        p -= g * (g - 1) / 2;
        c = g + p / g;
        r = p % g;
    }
}
LLT_INLINE int PanelWords(int pitch) {
    return 2 * Storage(pitch);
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
