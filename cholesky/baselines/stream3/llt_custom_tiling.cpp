#include "llt_schedule.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace llt {
namespace {
struct PendingRow {
    int k;
    int col;
};

uint32_t Pack(int k, int row, int col, int count) {
    return (kVersion << kVersionShift) | (uint32_t(count - 1) << kLengthShift) |
           (uint32_t(k) << (2 * kCoordBits)) | (uint32_t(row) << kCoordBits) | uint32_t(col);
}
}  // namespace

Schedule BuildSchedule(int stripes, int cores) {
    if (stripes < 1 || stripes > kMaxOrder / kStripe || cores < 1 || cores > kMaxCores) {
        throw std::invalid_argument("invalid Cholesky tiling dimensions");
    }
    Schedule result;
    result.ranges.push_back(0);
    if (stripes < 3) return result;

    // Critical updates already cover k = row - 1. Background work covers
    // exactly 0 <= k < row - 1, row <= col < stripes. Stage s may read
    // k <= s and must finish row s + 2 before its next critical update.
    const int stages = stripes - 2;
    const int slots = 2 * cores;
    int remaining = stripes * (stripes - 1) * (stripes - 2) / 6;
    result.jobs.reserve(remaining / kGroup + stripes * stripes);
    result.ranges.reserve(stages * slots + 1);
    std::vector<PendingRow> rows(stripes);
    for (int i = 2; i < stripes; ++i) rows[i] = {0, i};

    // Spread available K contributions over the remaining two-panel stages.
    std::array<std::vector<uint32_t>, kGroup> byLength;
    std::vector<std::vector<uint32_t>> bins(slots);
    std::vector<int> load(slots);

    for (int s = 0; s < stages; ++s) {
        const int left = stages - s;
        int budget = (remaining + left - 1) / left;
        for (int i = s + 2; i < stripes && (budget > 0 || i == s + 2); ++i) {
            auto &row = rows[i];
            while (row.k < i - 1 && (budget > 0 || i == s + 2)) {
                // Only the tail of a row may be short. All K tiles in a
                // group must already have been released by the FIX barrier.
                const int len = std::min(kGroup, i - 1 - row.k);
                if (row.k + len > s + 1) break;
                byLength[len - 1].push_back(Pack(row.k, i, row.col, len));
                remaining -= len;
                budget -= len;
                if (++row.col == stripes) {
                    row.k += len;
                    row.col = i;
                }
            }
        }

        // Reserve a share for row updates and the next diagonal before
        // assigning background jobs. These weights are relative costs,
        // fitted on 910B3. Each stage covers one even and one odd epoch.
        for (int q = 0; q < slots; ++q) {
            const int slot = q % cores;
            const int width = (stripes - s - 2 - slot + cores) / cores;
            const bool odd = q >= cores;
            const bool nextDiagonal = slot == (odd ? 1 % cores : 0);
            load[q] = (odd ? 3 : 5) * width + (nextDiagonal ? (odd ? 16 : 12) : 0);
        }
        // Longest groups first. The extra unit models one Fixpipe per
        // group. Distinct groups may share C, so all writes use FP32 add.
        for (int len = kGroup; len > 0; --len) {
            auto &jobs = byLength[len - 1];
            for (uint32_t job : jobs) {
                const auto update = UpdateV2{job};
                const int delay = update.Start() + len == s + 1 ? cores : 0;
                auto least = std::min_element(load.begin() + delay, load.end());
                bins[least - load.begin()].push_back(job);
                *least += 4 * len + 1;
            }
            jobs.clear();
        }
        for (auto &bin : bins) {
            result.jobs.insert(result.jobs.end(), bin.begin(), bin.end());
            result.ranges.push_back(static_cast<uint32_t>(result.jobs.size()));
            bin.clear();
        }
    }
    if (remaining != 0) throw std::logic_error("incomplete Cholesky schedule");
    return result;
}
}  // namespace llt
