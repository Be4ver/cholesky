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

static void Check(int n, int cores) {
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
                Require((job.word >> kVersionShift) == kVersion, "version");
                Require(i >= 2 && i <= j && j < n && len >= 1 && len <= kGroup, "tile shape");
                Require(len * kStripe * kStripe * sizeof(uint16_t) <= 128 * 1024, "L1 overflow");
                Require(2 * (k0 + len) < epoch, "read before panel release");
                // The next critical update of stripe i is epoch 2*i. Its
                // collective FIX also drains the last background atomics.
                Require(epoch < 2 * i, "update past deadline");
                Require(StripeIndex(k0 * 128, i * 128, pitch) + len * 16384 <= pitch * pitch, "A bound");
                Require(StripeIndex(k0 * 128, j * 128, pitch) + len * 16384 <= pitch * pitch, "B bound");
                Require(StripeIndex(i * 128, j * 128, pitch) + 16384 <= pitch * pitch, "C bound");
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
// FIX_MTE2. Only the first stripe is globally complete at the early release.
static void CheckOwners(int order, int cores) {
    const int pitch = (order + kStripe - 1) / kStripe * kStripe;
    const int stripes = pitch / kStripe;
    const int panels = (order + kPanel - 1) / kPanel;
    const int ioPitch = MatrixPitch(pitch);
    Require(ioPitch >= pitch && ioPitch % kPanel == 0, "invalid I/O pitch");
    Require(int64_t(ioPitch) * pitch <= INT32_MAX, "matrix bound");
    Require((ioPitch - kPanel) * kElementBytes / 32 <= UINT16_MAX, "DMA stride overflow");
    std::vector<int> previous(stripes, -1);
    for (int epoch = 1; epoch < panels; ++epoch) {
        const int row = epoch * kPanel;
        const int base = row / kStripe;
        const int rows = (epoch & 1) ? kPanel : kStripe;
        std::vector<int> current(stripes, -1);
        for (int id = 0; id < cores; ++id) {
            const int slot = FirstStripeOffset(epoch, id, cores);
            Require(slot >= 0 && slot < cores, "slot out of bounds");
            const int scratch = InverseIndex(pitch, id);
            Require(scratch >= pitch * pitch && scratch + kInverseElements <= InverseIndex(pitch, cores),
                    "inverse bound");
            for (int s = base + slot; s < stripes; s += cores) {
                Require(current[s] == -1, "duplicate solve");
                Require(id == s % cores, "changed physical stripe owner");
                Require(previous[s] == -1 || id == previous[s], "remote off-diagonal read");
                current[s] = id;
                int col = std::max(row, s * kStripe);
                int width = (s + 1) * kStripe - col;
                Require(width == 64 || width == 128, "invalid solve width");
                Require(StripeIndex(row - 64, col, pitch) + 63 * 128 + width <= pitch * pitch,
                        "solve bound");
                if (slot == 0 && s == base) {
                    Require(col == row && width == rows, "diagonal has another writer");
                    Require(StripeIndex(row, row, pitch) + (rows - 1) * 128 + rows <= pitch * pitch,
                            "diagonal update bound");
                } else {
                    Require(col >= row + rows, "row update raced with panel");
                    Require(StripeIndex(row, col, pitch) + rows * 128 <= pitch * pitch, "row bound");
                }
            }
        }
        for (int s = base; s < stripes; ++s) Require(current[s] >= 0, "missing stripe");
        previous.swap(current);
    }
}

int main() {
    for (int cores : {1, 2, 3, 7, 13, 19, 20}) {
        for (int n = 1; n <= 66; ++n) Check(n, cores);
        for (int n : {81, 93, 128}) Check(n, cores);
        for (int order = 1; order < 8500; order += 31) CheckOwners(order, cores);
        CheckOwners(kMaxOrder - kStripe, cores);
        CheckOwners(kMaxOrder, cores);
    }
    for (int b : {0, 21}) {
        try { BuildSchedule(1, b); Require(false, "invalid core count"); }
        catch (const std::invalid_argument &) {}
    }
    for (int n : {0, kMaxOrder / kStripe + 1}) {
        try { BuildSchedule(n, kMaxCores); Require(false, "invalid stripe count"); }
        catch (const std::invalid_argument &) {}
    }
    std::puts("PASS schedule coverage, ordering, tail mapping and layout");
}
