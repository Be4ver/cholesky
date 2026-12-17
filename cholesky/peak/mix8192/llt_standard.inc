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
} // namespace

static Schedule BuildDefaultSchedule(int stripes, int cores) {
    if (stripes < 1 || stripes > kMaxOrder / kStripe || cores < 1 || cores > kMaxCores) {
        throw std::invalid_argument("invalid Cholesky tiling dimensions");
    }
    Schedule result;
    result.ranges.push_back(0);
    if (stripes < 3)
        return result;

    // Critical updates already cover k = row - 1. Background work covers
    // exactly 0 <= k < row - 1, row <= col < stripes. Stage s has
    // epochs 2s+2 and 2s+3. The latter must finish row s+2.
    const int stages = stripes - 2;
    const int slots = 2 * cores;
    int remaining = stripes * (stripes - 1) * (stripes - 2) / 6;
    result.jobs.reserve(remaining / kGroup + stripes * stripes);
    result.ranges.reserve(stages * slots + 1);
    std::vector<PendingRow> rows(stripes);
    for (int i = 2; i < stripes; ++i)
        rows[i] = {0, i};

    // One budget per epoch. Use the ready prefix of K, with the short
    // group last. Align K starts to the selected group length.
    const int totalEpochs = 2 * stages;
    const int mean = (remaining + stages - 1) / stages;
    std::vector<std::vector<uint32_t>> bins(cores);
    std::vector<int> load(cores);
    std::array<std::vector<uint32_t>, kGroup> byLength;
    for (int t = 0; t < totalEpochs; ++t) {
        const int s = t / 2;
        const int odd = t % 2;
        const int left = totalEpochs - t;
        // epoch=t+2. End K (exclusive) must satisfy 2*end < epoch.
        const int ready = (t + 1) / 2;
        int budget = (remaining + left - 1) / left;
        // Integer weights and slack were swept on the 20-AIC device.
        // The hard deadline below takes precedence over the weights.
        // Reserve slack for short deadlines and the final few panels.
        budget += mean * (odd ? 26 : 22) / 200;
        for (int i = s + 2; i < stripes && (budget > 0 || (odd && i == s + 2)); ++i) {
            auto &row = rows[i];
            while (row.k < i - 1 && (budget > 0 || (odd && i == s + 2))) {
                const int len = std::min(kGroup, i - 1 - row.k);
                if (PublishAt(stripes, cores, i, row.col) >= t + 2)
                    break;
                if (row.k + len > ready)
                    break;
                byLength[len - 1].push_back(Pack(row.k, i, row.col, len));
                budget -= len;
                remaining -= len;
                if (++row.col == stripes) {
                    row.k += len;
                    row.col = i;
                }
            }
        }
        // Estimate the other work this slot does, before allocating
        // background K. The two types of epoch have different row costs.
        for (int q = 0; q < cores; ++q) {
            const int width = (stripes - s - 2 - q + cores) / cores;
            load[q] =
                (odd ? 7 : 5) * width + (q == odd % cores ? (odd ? 28 : 14) : 0) + (!odd && !q ? 6 : 0);
        }
        for (int len = kGroup; len > 0; --len) {
            const auto &jobs = byLength[len - 1];
            size_t cursor = 0;
            for (auto word : jobs) {
                auto least = std::min_element(load.begin(), load.end());
                bins[least - load.begin()].push_back(word);
                *least += 4 * len + 8;
            }
            // Permute records within this length only. This keeps
            // the assigned work constant and increases left-tile reuse.
            for (auto &bin : bins)
                for (auto &word : bin)
                    if (UpdateV2{word}.Count() == len)
                        word = jobs[cursor++];
            byLength[len - 1].clear();
        }
        for (int q = 0; q < cores; ++q) {
            auto &bin = bins[q];
            if (!(q & 1))
                std::reverse(bin.begin(), bin.end());
            // An A run has a single release time. Rotating at the first
            // already released job preserves whole runs and slot load.
            auto readyJob = std::find_if(bin.begin(), bin.end(),
                                         [t](uint32_t word) { return CanPrefetch(UpdateV2{word}, t + 2); });
            if (readyJob != bin.begin() && readyJob != bin.end())
                std::rotate(bin.begin(), readyJob, bin.end());
            result.jobs.insert(result.jobs.end(), bin.begin(), bin.end());
            result.ranges.push_back(static_cast<uint32_t>(result.jobs.size()));
            bin.clear();
        }
    }

    if (remaining != 0)
        throw std::logic_error("incomplete Cholesky schedule");
    return result;
}
} // namespace llt
