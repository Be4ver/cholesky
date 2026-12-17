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
    if (cut)
        for (int core = 0; core < cores; ++core) {
            int row = cut, offset = core;
            // Test the shortest possible tail within this padded shape.
            for (int e = 1; e < n - 1; ++e) {
                const int copies = kDeferredBatches;
                for (int t = 0; t < copies; t++) {
                    while (row + 1 < stripes && offset >= 2 * (stripes - row - 1)) {
                        offset -= 2 * (stripes - row - 1);
                        row++;
                    }
                    if (row + 1 == stripes)
                        break;
                    assign(row + 1 + offset / 2, 2 * row + (offset & 1), e);
                    offset += cores;
                }
            }
        }
    for (int i = 0; i < stripes; i++)
        for (int j = i; j < stripes; j++) {
            int a = owner[j * n + 2 * i], b = owner[j * n + 2 * i + 1];
            Require(a >= 0 && b >= 0 && a <= b, "uninitialized input");
            Require(b == PublishAt(stripes, cores, i, j), "input deadline mismatch");
            Require(i != j || b == 0, "deferred diagonal");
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
                // Early 5 releases all of that solve only on the following epoch.
                const int releaseEpoch = 2 * (k0 + len) + 1;
                Require(releaseEpoch <= epoch, "operand not ready");
                Require(CanPrefetch(job, epoch) == (releaseEpoch < epoch), "incorrect prefetch decision");
                if (CanPrefetch(job, epoch))
                    Require(CanPrefetch(UpdateV2{plan.jobs[begin]}, epoch), "missed first prefetch");

                Require((job.word >> kVersionShift) == kVersion, "version");
                Require(i >= 2 && i <= j && j < n && len >= 1 && len <= kGroup, "tile shape");
                const int step = std::min(len, 2);
                Require(step * 128 * 128 * sizeof(float) <= 128 * 1024, "FP32 L1 overflow");
                Require(PublishAt(n, cores, i, j) < epoch, "deferred input after background");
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
            int at = PublishAt(stripes, cores, r, c);
            Require(!at || (at < panels && at < 2 * r), "deferred input after critical");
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
            int slot = FirstStripeOffset(row, lane / 2, cores) + (lane & 1) * cores;
            if (slot < 0)
                continue;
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

int main() {
    for (int cores = 1; cores <= kMaxCores; ++cores) {
        for (int n = 1; n <= kMaxOrder / kStripe; ++n)
            Check(n, cores);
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
    std::puts("PASS input streaming, schedule, prefetch owners, deferred diagonal, tails and layout");
}
