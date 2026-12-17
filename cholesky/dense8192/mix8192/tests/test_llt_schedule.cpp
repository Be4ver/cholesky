// g++ -O2 -std=c++17 -I. tests/test_llt_schedule.cpp llt_custom_tiling.cpp -o test_schedule
#include "llt_schedule.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using namespace llt;

static void Require(bool value, const char *why) {
    if (!value) {
        std::fprintf(stderr, "FAIL %s\n", why);
        std::exit(1);
    }
}

// Simulate the actual DMA enumeration separately from the deadline
// formula. Every required 64x128 patch must have exactly one producer.
static void CheckInput(int stripes, int cores) {
    const int cut = InitialStripes(stripes * kStripe, cores);
    const int n = 2 * stripes;
    std::vector<int> owner(stripes * n, -1);
    auto assign = [&](int col, int row, int epoch) {
        Require(col >= 0 && col < stripes && row >= 0 && row < 2 * col + 2, "invalid input patch");
        int &v = owner[col * n + row];
        Require(v == -1, "duplicate input writer");
        v = epoch;
    };
    for (int col = 0; col < stripes; ++col)
        for (int j = 0; j < InputSpan(col, cut); j++)
            assign(col, InputColumn(col, j, cut), 0);
    if (cut) {
        Require((stripes - cut) % kInputGroup == 0, "incomplete group");
        int ordinal = 0;
        for (int base = cut; base < stripes; base += kInputGroup)
            for (int col = base + 1; col < stripes; ++col)
                for (int row = base; row < std::min(base + kInputGroup, col); ++row)
                    for (int half = 0; half < 2; ++half) {
                        const int batch = (ordinal++) / cores;
                        int e = batch < 2*kDoubleEpochs ? batch / 2 + 1 : batch - kDoubleEpochs + 1;
                        Require(e < n - 1, "late patch");
                        assign(col, 2*row+half, (e+1)&~1);
                    }
    }
    for (int i = 0; i < stripes; i++)
        for (int j = i; j < stripes; j++) {
            int a = owner[j * n + 2 * i], b = owner[j * n + 2 * i + 1];
            Require(a >= 0 && b >= 0 && a <= b, "uninitialized input");
            Require(b == PublishAt(stripes, cores, i, j), "input deadline mismatch");
            Require(i != j || b == 0, "deferred diagonal");
        }
    if (cut)
        for (int c = cut + 1; c < stripes; c++) {
            Require(InputSpan(c, -cut) == 2 * (c - cut), "complement size");
            for (int j = 0; j < InputSpan(c, -cut); j++)
                Require(InputColumn(c, j, -cut) == j + 2 * cut, "complement address");
        }
}

static void Check(int n, int cores) {
    CheckInput(n, cores);
    const Schedule plan = BuildSchedule(n, cores);
    const int stages = std::max(0, n - 2);
    Require(plan.ranges.size() == size_t(2 * stages * cores + 1), "range count");
    Require(plan.ranges.front() == 0 && plan.ranges.back() == plan.jobs.size(), "range endpoints");
    std::vector<char> seen(size_t(n) * n * n);
    size_t covered = 0;
    const int pitch = n * kStripe;
    for (int epoch = 2; epoch < 2 + stages * 2; ++epoch) {
        for (int id = 0; id < cores; ++id) {
            const int slot = (epoch - 2) * cores + id;
            const auto begin = plan.ranges[slot], end = plan.ranges[slot + 1];
            Require(begin <= end && end <= plan.jobs.size(), "monotone ranges");
            for (auto pos = begin; pos < end; ++pos) {
                UpdateV2 job{plan.jobs[pos]};
                const int i = job.Row(), j = job.Col(), k0 = job.Start(), len = job.Count();
                // The final FP32 half of block k is solved at epoch 2*(k+1).
                // Its optional shadow is published by the following collective.
                const int releaseEpoch = 2 * (k0 + len) + 1;
                Require(releaseEpoch <= epoch, "operand not ready");
                Require(CanPrefetch(job, epoch) == (releaseEpoch < epoch), "incorrect prefetch decision");
                if (CanPrefetch(job, epoch))
                    Require(CanPrefetch(UpdateV2{plan.jobs[begin]}, epoch), "missed first prefetch");

                Require((job.word >> kVersionShift) == kVersion, "version");
                Require(i >= 2 && i <= j && j < n && len >= 1 && len <= kGroup, "tile shape");
                const int step = std::min(len, 2);
                Require(step * 128 * 128 * sizeof(float) <= 128 * 1024, "FP32 L1 overflow");
                Require(step * 256 * 128 * sizeof(uint16_t) <= 128 * 1024, "FP16 pair L1 overflow");
                Require(len <= kGroup && k0 % kGroup == 0, "group alignment");
                Require(len * 128 * 128 * sizeof(uint16_t) <= 128 * 1024, "grid L1 overflow");
                for (int k = k0; k < k0 + len; ++k) {
                    if (UsePair(kBlended, i, pitch))
                        Require(UsePair(kBlended, k + 2, pitch), "two-term operand skipped at late K");
                    else
                        Require(!UsePair(kBlended, i, pitch) && !UsePair(kBlended, j, pitch),
                                "both operands need the extra three-term encoding");
                }
                {
                    Require(k0 % 3 == 0, "K triple alignment");
                    Require(PackedRows(len) % 16 == 0 && PackedRows(len) * 128 * 2 <= 128 * 1024,
                            "packed L1 size");
                    Require(PrefixRows(len) + PackedRows(len) ==
                                ChunkStart(len - 1) + 4 * ChunkRows(len - 1),
                            "read of unpublished rows");
                    Require(PrefixRows(len) >= 0 && PrefixRows(len) <= kSeedRows, "neutral prefix");
                    for (int t = 0; t < len; t++) {
                        Require(ChunkStart(t) + ChunkRows(t) * 4 <= (t + 1) * 256, "triple GM bounds");
                        if (t)
                            Require(ChunkStart(t) == ChunkStart(t - 1) + 4 * ChunkRows(t - 1), "no gaps");
                    }
                }
                Require(PublishAt(n, cores, i, j) < epoch, "uninitialized Schur tile at background");
                Require(2 * (k0 + len) < epoch, "read before panel release");
                // The next critical update of stripe i is epoch 2*i. Its
                // collective FIX also drains the last background atomics.
                Require(epoch < 2 * i, "update past deadline");
                Require(StripeIndex(k0 * 128, i * 128, pitch) + len * 16384 <= Storage(pitch), "A bound");
                Require(StripeIndex(k0 * 128, j * 128, pitch) + len * 16384 <= Storage(pitch), "B bound");
                Require(StripeIndex(i * 128, j * 128, pitch) + 16384 <= Storage(pitch), "C bound");
                for (int k = k0; k < k0 + len; ++k) {
                    Require(k < i - 1, "critical update duplicated");
                    Require(!seen[(i * n + j) * n + k]++, "duplicate update");
                    ++covered;
                }
            }
        }
    }
    for (int row = 2; row < n; ++row)
        for (int col = row; col < n; ++col)
            for (int k = 0; k < row - 1; ++k)
                Require(seen[(row * n + col) * n + k] == 1, "missing update");

    // A row has (row-1) background K tiles and (n-row) outputs. Every
    // output needs exactly ceil((row-1)/kGroup) writes, including its tail.
    size_t writes = 0;
    for (int row = 2; row < n; ++row)
        writes += size_t(n - row) * ((row - 1 + kGroup - 1) / kGroup);
    Require(plan.jobs.size() == writes, "not maximally grouped within L1 capacity");
    if (n == 64 && cores == 20) {
        std::printf("8192: %zu contributions, %zu FP32 writes\n", covered, plan.jobs.size());
        Require(covered == 41664, "8192 aggregation");
    }
}

// Every physical AIC reads its own previous off-diagonal writes after
// FIX_MTE2. The early release covers only the first 64x64 diagonal.
// When rows=128 the remaining right half must be drained by the same owner.
static void CheckOwners(int order, int cores) {
    const int pitch = (order + kStripe - 1) / kStripe * kStripe;
    const int stripes = pitch / kStripe;
    const int panels = (order + kPanel - 1) / kPanel;
    const int ioPitch = MatrixPitch(pitch);
    for (int r = 0; r < stripes; r++)
        for (int c = r; c < stripes; c++) {
            int first = PublishAt(stripes, cores, r, c);
            Require(first == 0 || (first < panels && first < 2 * r),
                    "uninitialized Schur before critical row");
        }
    Require(ioPitch >= pitch && ioPitch % kPanel == 0, "invalid I/O pitch");
    Require(int64_t(ioPitch) * pitch <= INT32_MAX, "matrix bound");
    Require((ioPitch - kPanel) * kElementBytes / 32 <= UINT16_MAX, "DMA stride overflow");
    // RowOutput is delayed by one epoch. Its owners must partition
    // all valid stripes exactly, including both half-stripe tails.
    for (int row = 0; row < panels; ++row) {
        const int base = row / 2;
        std::vector<int> writers(stripes);
        for (int lane = 0; lane < 2 * cores; ++lane) {
            int slot = OutputSlot(lane);
            if (slot < 0)
                continue;
            slot = FirstStripeOffset(row, slot, cores);
            for (int j = base + slot; j < stripes; j += OutputLanes(2 * cores))
                Require((j % cores) == (lane / 2) && !writers[j]++, "incorrect emit owner");
        }
        for (int j = base; j < stripes; ++j)
            Require(writers[j] == 1, "missing emit");
    }
    std::vector<int> previous(stripes, -1);
    for (int epoch = 1; epoch < panels; ++epoch) {
        const int row = epoch * kPanel;
        const int base = row / kStripe;
        const int rows = (epoch & 1) ? kPanel : kStripe;
        std::vector<int> current(stripes, -1);
        int diagonalOwners = 0;
        for (int id = 0; id < cores; ++id) {
            const int slot = FirstStripeOffset(epoch, id, cores);
            Require(slot >= 0 && slot < cores, "slot out of bounds");
            if (slot == 0) {
                Require(base < stripes && id == base % cores, "5 needs a live diagonal owner");
                ++diagonalOwners;
            }
            const int scratch = InverseIndex(pitch, id);
            Require(scratch >= Storage(pitch) && scratch + kInverseElements <= InverseIndex(pitch, cores),
                    "inverse bound");
            for (int s = base + slot; s < stripes; s += cores) {
                Require(current[s] == -1, "duplicate solve");
                Require(id == s % cores, "changed physical stripe owner");
                int firstSplit = (epoch - 1) / 2 + 2;
                if (s >= firstSplit)
                    Require(s >= firstSplit + (id + cores - firstSplit % cores) % cores &&
                                (s - firstSplit) % cores == (id + cores - firstSplit % cores) % cores,
                            "split before owner 8");
                Require(epoch == 1 || id == previous[s], "prefetch before local row drain");
                const int tail = (epoch - 1) * kPanel + kPanel;
                const int start = (tail & ~127) + FirstStripeOffset(tail / kPanel, id, cores) * kStripe;
                Require(tail < order && start < pitch && s * kStripe >= start, "skipped required inverse");
                if (s == base + slot)
                    Require(s * kStripe == start, "first prefetch is not first solve");
                current[s] = id;
                int col = std::max(row, s * kStripe);
                int width = (s + 1) * kStripe - col;
                Require(width == 64 || width == 128, "invalid solve width");
                Require(StripeIndex(row - 64, col, pitch) + 63 * 128 + width <= Storage(pitch),
                        "solve bound");
                if (slot == 0 && s == base) {
                    Require(col == row && width == rows, "diagonal has another writer");
                    Require(StripeIndex(row, row, pitch) + 63 * 128 + 64 <= Storage(pitch),
                            "early diagonal bound");
                    Require(64 * rows * sizeof(float) <= 32 * 1024, "early diagonal L0 overflow");
                    if (rows == 128) {
                        Require(StripeIndex(row, row + 64, pitch) == StripeIndex(row, row, pitch) + 64,
                                "deferred columns overlap first diagonal");
                        Require(StripeIndex(row, row + 64, pitch) + 127 * 128 + 64 <= Storage(pitch),
                                "right half of diagonal out of range");
                        if (epoch + 1 < panels)
                            Require(FirstStripeOffset(epoch + 1, id, cores) == 0,
                                    "next solve must drain deferred right half");
                    }
                } else {
                    Require(col >= row + rows, "row update raced with panel");
                    Require(StripeIndex(row, col, pitch) + rows * 128 <= Storage(pitch), "row bound");
                }
            }
        }
        for (int s = base; s < stripes; ++s)
            Require(current[s] >= 0, "missing stripe");
        Require(diagonalOwners == 1, "missing or duplicate diagonal owner");
        previous.swap(current);
    }
}

static void CheckPackOwners(int n, int cores) {
    for (int k = 0; k + 2 < n; ++k) {
        std::vector<int> writers(n);
        for (int id = 1; id < 2 * cores; id += 2) {
            const int first = k + 2;
            const int slot = (id / 2 + cores - first % cores) % cores;
            for (int j = first + slot; j < n; j += cores) {
                Require(j % cores == id / 2, "AIV splits another AIC's column before collective");
                ++writers[j];
            }
        }
        for (int j = 0; j < n; ++j)
            Require(writers[j] == int(j >= k + 2), "shadow writer count");
    }
}

static void CheckShadow(int n) {
    const int pitch = n * kStripe;
    // Both workspaces have the same upper tile domain. One raw tile
    // holds two 128x128 half tiles, or part of the compact representation.
    std::vector<int> used(n * n);
    for (int b = 1; b <= kMaxCores; ++b) {
        Require(BoundsIndex(pitch, b) + 48 * b <= ModeIndex(pitch, b, 0), "bounds overlap");
        Require(ModeIndex(pitch, b, 0) % 32 == 0, "unaligned mode");
        Require(ModeIndex(pitch, b, b) == Storage(pitch) + (kInverseElements + 80) * b + 16 * (b & 1),
                "W extent");
    }
    for (int j = 0; j < n; ++j)
        for (int i = 0; i <= j; ++i)
            used[j * n + i] = 1; // all factor, diagonal and output reads
    for (int j = 2; j < n; ++j) {
        for (int k = 0; k + 1 < j; ++k) {
            int off = ShadowIndex(128 * k, 128 * j, pitch);
            int col = (off / 2) / (pitch + kPadRows) / 128;
            int row = ((off / 2) % (128 * (pitch + kPadRows))) / 16384;
            Require(col >= 0 && row > col && row < n, "shadow range");
            Require(2 * StripeIndex(row * 128, col * 128, pitch) == off, "shadow alignment");
            Require(!used[col * n + row]++, "overlapping shadow");
            Require(off + 32768 <= 2 * Storage(pitch), "shadow bound");
            if (k)
                Require(ShadowIndex(128 * (k - 1), 128 * j, pitch) + 32768 == off, "K contiguity");
            const int r = k % 3;
            const int base = ShadowIndex(128 * (k - r), 128 * j, pitch);
            int start = base + ChunkStart(r) * 128;
            int end = start + 4 * ChunkRows(r) * 128;
            Require(end <= off + 32768 && end <= 2 * Storage(pitch), "compact bounds");
            Require(base + 128 * (PrefixRows(r + 1) + PackedRows(r + 1)) == end, "read beyond publication");
        }
    }
}

// Check W's correction and, separately, all four FP16 planes in the
// scratch result. Count every 128x128 half tile at its physical address.
static void CheckGrid(int n) {
    const int pitch = n * kStripe;
    std::vector<int> corrections(n * n), compact(2 * n * n);
    for (int c = 2; c < n; ++c) {
        for (int r = 2; r <= c; ++r) {
            const int offset = CorrectionIndex(128 * r, 128 * c, pitch);
            const int row = n - c + r - 1, col = n - c - 1;
            Require(row > col && row < n && col >= 0, "correction lower tile");
            Require(offset == StripeIndex(128 * row, 128 * col, pitch), "correction address");
            Require(offset + 16384 <= Storage(pitch), "correction extent");
            Require(!corrections[n * col + row]++, "correction aliases another tile");
            for (int dr : {0, 64, 127})
                for (int dc : {0, 64, 127})
                    Require(CorrectionIndex(128 * r + dr, 128 * c + dc, pitch)
                            == offset + 128 * dr + dc, "correction local offset");
        }
        for (int k = 0; k + 1 < c; ++k) {
            const int lo = ShortIndex(128 * k, 128 * c, pitch);
            Require(lo == ShadowIndex(0, c * 128, pitch) + 192 * 128 * k, "short origin");
            for (int part = 0; part < 4; ++part) {
                const int address = ShortIndex(128 * k + 32 * part, c * 128, pitch);
                Require(address == lo + 48 * 128 * part, "short chunk not contiguous");
            }
            Require(lo + 192 * 128 <= ShadowIndex(128 * k, c * 128, pitch) + 2 * 16384,
                    "short tile reaches an unallocated row");
            if (k + 2 < c)
                Require(lo + 192 * 128 == ShortIndex(128 * (k + 1), 128 * c, pitch),
                        "short second tile");
            for (int plane = 0; plane < 4; ++plane) {
                const int col = plane < 2 ? n - c - 1 : c;
                const int first = plane < 2 ? 2 * (n - c) : 0;
                const int cell = first + k + (plane & 1) * (c - 1);
                const int h = GridIndex(k * 128, c * 128, pitch, plane);
                Require(cell >= 0 && cell < 2 * n, "grid stripe extent");
                Require(plane < 2 ? cell >= 2 * (col + 1) : cell < 2 * col, "grid triangle");
                Require(h == 2 * StripeIndex(0, 128 * col, pitch) + cell * 16384, "grid plane");
                Require(h >= 0 && h + 16384 <= 2 * Storage(pitch), "grid extent");
                Require(!compact[2 * n * col + cell]++, "grid plane overlap");
                for (int part = 0; part < 4; ++part)
                    Require(GridIndex(k * 128 + part * 32, c * 128, pitch, plane) == h + part * 4096,
                            "grid producer and consumer disagree");
                if (k + 2 < c)
                    Require(GridIndex((k + 1) * 128, c * 128, pitch, plane) == h + 16384,
                            "non-contiguous grid read");
            }
        }
    }
}


// Exercise the extended-precision loop without requiring the NPU. In
// particular, no pending 64x64 tile can alias a live panel or its
// auxiliary values, and a paired update must consume exactly two bands.
static void CheckAssist(int n, int cores) {
    const int pitch = n * 128;
    const int h = pitch / 64;
    if (pitch <= 128)
        return;
    const int span = BandSpan(pitch);
    const int buffers = BandSlots(pitch);
    Require(buffers == (pitch >= 1152 ? 4 : span), "wrong band buffer count");
    const int storage = Storage(pitch);
    Require(span == (pitch < 512 ? 1 : 2), "band group width");
    Require(288 * buffers <= pitch + 64, "temporary digit planes exceed scratch");
    for (int col = 0; col < pitch; col += 128) {
        const int base = StripeIndex(0, col, pitch);
        for (int part = 0; part < buffers; ++part) {
            const int first = 2 * (base + 192 * buffers * 128) + part * 192 * 128;
            Require(BandDigits(col, pitch, part) == first, "digit plane offset");
            Require(BandDigits(col + 64, pitch, part) == first + 64, "digit column offset");
            Require(first + 192 * 128 <= 2 * (base + 128 * (pitch + 64)), "digits cross stripe");
            Require(first + 192 * 128 <= 2 * storage, "digit extent");
        }
    }
    std::vector<int> seen(h * h);
    std::vector<int> reserved((h + 1) * h);
    // Reproduce the AIV distribution, including the unused half below
    // the diagonal of a full 128x128 write. Each atomic is initialized.
    for (int id = 0; id < 2 * cores; ++id) {
        int owner = id;
        for (int j = 1; j < h; ++j) {
            const int slots = j + (j % 2 == 0);
            for (; owner < slots; owner += 2 * cores) {
                const int i = owner + 1;
                Require(i < h && !seen[i * h + j]++, "duplicate preparation");
                const int at = BandCorrection(i * 64, j * 64, pitch);
                const int r = (at % ((pitch + 64) * 128)) / (64 * 128);
                const int c = 2 * (at / ((pitch + 64) * 128)) + (at % 128) / 64;
                Require(r == h || r / 2 > c / 2, "auxiliary value outside spare storage");
                Require(at + 63 * 128 + 64 <= storage, "auxiliary extent");
                Require(!reserved[r * h + c]++, "overlapping auxiliary values");
            }
            owner -= slots;
        }
    }
    std::vector<int> covered(h * h), owner(buffers, -1);
    for (int end = 1; end < h; ++end) {
        const int row0 = end / 2;
        const bool partial = span == 2 && end % 2;
        owner[(end - 1) % buffers] = end - 1;
        for (int phase = 0; phase < 2; ++phase) {
            if (phase && (buffers == span || !row0))
                break;
            const int limit = phase ? 2 * row0 : end;
            const int count = phase ? 2 : (partial ? 1 : span);
            const int part = (limit - count) % buffers;
            Require(part + count <= buffers, "overlapping digit slots");
            for (int k = 0; k < count; ++k) {
                Require(owner[part + k] == limit - count + k, "reused live band buffer");
                if (phase)
                    Require(part + k != end % buffers, "collision with next pack");
            }
            const int rest = n - row0 - 1;
            const int cut = row0 + 1 + (rest * 3 + 9) / 10;
            const int start = phase ? (partial ? cut : row0 + 1) : row0;
            const int stop = phase ? (partial ? n : cut)
                                   : (partial || buffers > span ? row0 + 1 : n);
            for (int core = 0; core < cores; ++core) {
                int cursor = core;
                for (int col = start; col < n; ++col) {
                    int length = std::min(stop, col + 1) - start;
                    for (; cursor < length; cursor += cores) {
                        const int row = start + cursor;
                        const int i0 = std::max(2 * row, limit), j0 = std::max(2 * col, limit);
                        const int offset = BandCorrection(64 * i0, 64 * j0, pitch);
                        if (phase)
                            Require(i0 >= end + (partial ? 3 : 2), "far update overlaps next consumer");
                        for (int i = i0; i < 2 * row + 2; ++i) {
                            for (int j = j0; j < 2 * col + 2; ++j) {
                                Require(seen[i * h + j] == 1, "atomic into uninitialized tile");
                                Require(BandCorrection(i * 64, j * 64, pitch)
                                            == offset + (i - i0) * 8192 + (j - j0) * 64,
                                        "microtile correction stride");
                                if (j < i)
                                    continue;
                                Require(covered[i * h + j] == limit - count, "noncontiguous band updates");
                                covered[i * h + j] += count;
                            }
                        }
                    }
                    cursor -= length;
                }
            }
            if (!phase)
                for (int j = end; j < h; ++j)
                    Require(covered[end * h + j] == end, "incomplete band before pivot");
        }
    }
}

// InitAngles broadcasts two copies of each coefficient to 16
// consecutive FP32 slots. The 64-element repeats of the 32x128
// expansion advance the third operand by 8 elements each.
static void CheckAngles() {
    int used[128]{};
    for (int k = 0; k < 128; k += kPanel)
        for (int part = 0; part < 2; ++part) {
            const int base = ((k & 127) + 32 * part) * 16;
            for (int repeat = 0; repeat < 64; ++repeat) {
                const int j = (base + 8 * repeat) / 16;
                const int code = (37 * j) & 127;
                Require(j == k + 32 * part + repeat / 2, "wrong row of rotating pair");
                Require(base + 8 * repeat + 8 <= 2048, "broadcast range");
                Require(2048 + base + 8 * repeat + 8 <= 4096, "inverse range");
                ++used[code];
            }
        }
    for (int count : used)
        Require(count == 2, "angle order is not a permutation");
}

// For each normal FP32 diagonal exponent (positive or negative), the
// chosen q_j = 2^z is itself normal. The scaled diagonal is in [2^20,2^22).
static void CheckEquilibration() {
    for (int b = 1; b < 255; ++b) {
        const int encoded = 201 - ((b + 1) >> 1);
        const int e = b - 127 + 2 * (encoded - 127);
        Require(0 < encoded && encoded < 255 && (e == 20 || e == 21), "invalid diagonal scale");
    }
    static_assert((10 * 64 * 64 + kMaxOrder) * sizeof(float) == 192 * 1024);
}

static void CheckMemory() {
    constexpr int ub = 192 * 1024;
    constexpr int input = 5 * 32768 + 512 + (4096 + 2048 + 256) * 4;
    constexpr int panel = (4096 + 2048 + 16 + 4096) * 4 + 64 * 4 + 64 * 8;
    constexpr int checks = (2 * 2048 + 1024 + 64) * 4 + 512;
    static_assert(input <= ub);
    static_assert(panel + checks + 2 * 32768 + 4 * 16384 <= ub); // odd AIV
    static_assert(panel + checks + 4 * 32768 <= ub);             // even AIV
    static_assert((10 * 64 * 64 + kMaxOrder) * 4 <= ub);
    static_assert((2 * kMaxOrder + 24 * 512) * 4 <= ub);
    static_assert(2 * 192 * 128 * 2 <= 128 * 1024);              // signed pair L1
    static_assert(512 * 128 * 2 == 128 * 1024);                  // positive triple L1
    static_assert(2 * 2 * 128 * 1024 <= 512 * 1024);
    static_assert(2 * 128 * 128 * 4 <= 128 * 1024);
    for (int i = 1; i <= kMaxCores; i++) {
        // Selective repair uses scratch space only after the last 5 and 8.
        Require(ModeIndex(kStripe, i, 0) >= Storage(kStripe) + i * kInverseElements,
                "status intersects scratch");
    }
}
// Independent coverage check for the 8192 specialization. The ordinal
// schedule below is compared to the inverse mapping in the AIV reader,
// not to an input matrix or a precomputed table.
static void CheckDense8192() {
    constexpr int s = 64, cores = 20, lanes = 2 * cores;
    constexpr int order = s * kStripe;
    Require(kMaxOrder == order && MatrixPitch(order) == order, "contiguous FP32");
    int first = InitialStripes(order, cores);
    Require((s - first) % kInputGroup == 0, "input groups");
    std::vector<int> expected;
    for (int a = first; a < s; a += kInputGroup)
        for (int c = a + 1; c < s; ++c)
            for (int r = a; r < std::min(c, a + kInputGroup); ++r)
                for (int half = 0; half < 2; ++half)
                    expected.push_back(128 * c + 2 * r + half);
    for (int b = 0; b < cores; ++b) {
        int a = first, offset = b;
        for (int pos = b; pos < int(expected.size()); pos += cores) {
            constexpr int g = kInputGroup;
            while (a < s && offset >= g * (2 * (s - a) - g - 1)) {
                offset -= g * (2 * (s - a) - g - 1);
                a += g;
            }
            Require(a < s, "deferred input underflow");
            int r, c;
            DecodePair(offset / 2, r, c);
            const int addr = 128 * (a + c) + 2 * (a + r) + (offset & 1);
            Require(addr == expected[pos], "incorrect grouped input coordinate");
            Require(PublishAt(s, cores, a + r, a + c) < 2 * (a + r), "late input");
            offset += cores;
        }
    }
    std::vector<int> cleared(order);
    std::vector<int> owners(128 * s);
    for (int lane = 0; lane < lanes; ++lane) {
        const int lag = (lane / 2) % 8;
        for (int i = 0; i < 127; ++i) {
            if (lane < 8) continue;
            const int a = i * 32 + lane - 8;
            if (a < 4032) {
                ++cleared[a];
                ++cleared[8063 - a];
            }
        }
        auto emit = [&](int k, int epoch) {
            if (k < 0) return;
            Require(k < 128 && epoch >= std::min(128, k + 2), "premature output");
            if (!(lane & 1)) return;
            const int slot = FirstStripeOffset(k, lane / 2, cores);
            for (int c = k / 2 + slot; c < s; c += cores) {
                Require(c % cores == lane / 2, "cross-owner store");
                ++owners[k * s + c];
            }
        };
        for (int i = 1; i < 128; ++i)
            emit(i - 2 - lag, i);
        for (int i = 126 - lag; i < 128; ++i)
            emit(i, 128);
        std::vector<int> flush(128);
        for (int k = 0; k < 128; ++k) ++flush[(k + lag) % 128];
        Require(std::count(flush.begin(), flush.end(), 1) == 128, "final pass permutation");
    }
    for (int r = 0; r < order; ++r)
        Require(cleared[r] == (r < 8064), "upper block zero writer");
    for (int k = 0; k < 128; ++k)
        for (int j = 0; j < s; ++j)
            Require(owners[k * s + j] == (j >= k / 2), "lower block output owner");
    std::puts("PASS dense 8192: grouped input, output delay, upper zeros, final permutation");
}

int main() {
    CheckDense8192();
    CheckMemory();
    CheckAngles();
    CheckEquilibration();
    for (int n = 1; n <= kMaxOrder / kStripe; ++n) {
        CheckShadow(n);
        CheckGrid(n);
    }
    for (int cores = 1; cores <= kMaxCores; ++cores) {
        for (int n = 1; n <= kMaxOrder / kStripe; ++n) {
            Check(n, cores);
            CheckAssist(n, cores);
            CheckPackOwners(n, cores);
        }
        for (int order = 1; order <= kMaxOrder; order += 31)
            CheckOwners(order, cores);
        CheckOwners(kMaxOrder - kStripe, cores);
        CheckOwners(kMaxOrder, cores);
    }
    for (int b : {0, 21}) {
        try {
            BuildSchedule(1, b);
            Require(false, "invalid core count");
        } catch (const std::invalid_argument &) {
        }
    }
    for (int n : {0, kMaxOrder / kStripe + 1}) {
        try {
            BuildSchedule(n, kMaxCores);
            Require(false, "invalid stripe count");
        } catch (const std::invalid_argument &) {
        }
    }
    std::puts("PASS input streaming, schedule, prefetch owners, deferred diagonal, tails, coefficient bounds, diagonal scales, four grid planes and extended band ownership");
}
