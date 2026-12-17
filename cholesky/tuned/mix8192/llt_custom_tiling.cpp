// Optimized schedule for 64 stripes and 20 AICs. The device ABI, task
// lengths and release deadlines are identical to the reference schedule.
#include "llt_schedule.h"
#include "llt_standard.inc"

#include <cstdlib>
#include <limits>

namespace llt {
namespace {
constexpr int kStripes = 64, kCores = 20;
constexpr int kStages = kStripes - 2, kEpochs = 2 * kStages;
static_assert(kStripes * kStripe <= kMaxOrder && kCores <= kMaxCores);
static_assert(kGroup == 2 || kGroup == 3);

// Fitted independently with the FP32 (2 tiles) and mixed (3 tiles)
// kernels. Scores are dimensionless, not latency estimates.
struct Cost {
    int evenWidth, oddWidth, evenDiag, oddDiag;
    int job, advance, parity, slope, delay, pulse, overhead;
    int window, near, spread, late, square;
};
constexpr Cost kMixed = {14, 8, 6, 26, 2, 24, 2, -9, 0, 0, 0, 4, 5, 0, 0, 2};
constexpr Cost kPure = {17, 1, 9, 19, 10, 19, 4, 0, 0, -4, 1, 10, 9, 8, 0, 0};
constexpr Cost kCost = kGroup == 3 ? kMixed : kPure;
constexpr int Budget(int len) { return 4 * len + kCost.overhead; }
constexpr int Price(int len) { return 4 * len + kCost.job; }
constexpr int kWindow = kCost.window * Budget(kGroup);

using Loads = std::array<int, kCores>;
using Histogram = std::array<int, kGroup>;
using Words = std::vector<uint32_t>;

struct Offers {
    Words words;
    std::vector<int> prefix;
    int must;

    // Consume a prefix in earliest-deadline order. Do not split K groups,
    // read an unpublished split, or write an uninitialized Schur tile.
    void Collect(const std::array<PendingRow, kStripes> &rows, int t, int target) {
        words.clear();
        prefix.clear();
        prefix.push_back(0);
        must = 0;
        const int epoch = t + 2;
        for (int r = t / 2 + 2; r < kStripes; ++r) {
            const bool due = (t & 1) && r == t / 2 + 2;
            if (!due && prefix.back() >= target + kWindow)
                break;
            auto [k, c] = rows[r];
            while (k < r - 1 && (due || prefix.back() < target + kWindow)) {
                const int len = std::min(kGroup, r - 1 - k);
                const int release = 2 * (k + len) + (due ? 0 : kCost.delay);
                if (release >= epoch || PublishAt(kStripes, kCores, r, c) >= epoch)
                    break;
                words.push_back(Pack(k, r, c, len));
                prefix.push_back(prefix.back() + Budget(len));
                if (++c == kStripes) {
                    k += len;
                    c = r;
                }
            }
            if (due) {
                if (k != r - 1)
                    throw std::logic_error("missed critical row deadline");
                must = static_cast<int>(words.size());
            }
        }
    }

    // Score one legal cut after list scheduling longest jobs first. Sum the
    // idle capacity at the collective and penalize deviation from the budget.
    static int64_t Score(const Histogram &hist, Loads loads, int diff) {
        for (int len = kGroup; len; --len)
            for (int j = hist[len - 1]; j; --j)
                *std::min_element(loads.begin(), loads.end()) += Price(len);
        const int peak = *std::max_element(loads.begin(), loads.end());
        int64_t idle = 0, squares = 0;
        for (int load : loads) {
            const int slack = peak - load;
            idle += slack;
            squares += slack * slack;
        }
        return Budget(kGroup) * (16 * idle + kCost.spread * squares / Price(kGroup))
             + int64_t(Price(kGroup)) * (kCost.near * diff
                + int64_t(kCost.square) * diff * diff / (kCores * Budget(kGroup)));
    }

    int Select(const Loads &loads, int target) const {
        const int count = static_cast<int>(words.size());
        const int middle = static_cast<int>(std::lower_bound(prefix.begin(), prefix.end(), target)
                                            - prefix.begin());
        int first = std::max(must, std::min(count, middle));
        if (first == 0)
            return 0;
        while (first > std::max(1, must) && prefix[first - 1] >= target - kWindow)
            --first;
        Histogram hist{};
        int cut = first;
        int64_t best = std::numeric_limits<int64_t>::max();
        for (int p = 1; p <= count; ++p) {
            ++hist[UpdateV2{words[p - 1]}.Count() - 1];
            if (p < first)
                continue;
            const int64_t score = Score(hist, loads, std::abs(prefix[p] - target));
            if (score < best) {
                best = score;
                cut = p;
            }
        }
        return cut;
    }
};

int Target(int t, int mean, int remaining) {
    const int stage = t / 2, left = kEpochs - t;
    int add = kCost.advance + ((t & 1) ? kCost.parity : -kCost.parity);
    add += kCost.slope * (kStages - 1 - 2 * stage) / kStages;
    if (3 * stage >= 2 * kStages)
        add += kCost.late;
    if (stage % kGroup == kGroup - 1 && (t & 1))
        add += kCost.pulse;
    return std::max(0, (remaining + left - 1) / left + mean * add / 200);
}

Loads InitialLoads(int t) {
    Loads loads{};
    const int stage = t / 2, odd = t & 1;
    for (int q = 0; q < kCores; ++q) {
        const int width = (kStripes - stage - 2 - q + kCores) / kCores;
        loads[q] = (odd ? kCost.oddWidth : kCost.evenWidth) * width;
    }
    loads[odd] += odd ? kCost.oddDiag : kCost.evenDiag;
    return loads;
}
} // namespace

Schedule BuildSchedule(int stripes, int cores) {
    if (stripes != kStripes || cores != kCores)
        return BuildDefaultSchedule(stripes, cores);

    Schedule result;
    std::array<PendingRow, kStripes> rows{};
    std::array<Words, kGroup> byLength;
    std::array<Words, kCores> bins;
    Offers offers;
    int tasks = 0, remaining = 0;
    for (int r = 2; r < stripes; ++r) {
        rows[r] = {0, r};
        for (int k = 0; k < r - 1; k += kGroup) {
            tasks += stripes - r;
            remaining += (stripes - r) * Budget(std::min(kGroup, r - 1 - k));
        }
    }
    const int mean = (remaining + kStages - 1) / kStages;
    result.jobs.reserve(tasks);
    result.ranges.reserve(kEpochs * cores + 1);
    result.ranges.push_back(0);
    for (int t = 0; t < kEpochs; ++t) {
        Loads loads = InitialLoads(t);
        const int target = Target(t, mean, remaining);
        offers.Collect(rows, t, target);
        const int selected = offers.Select(loads, target);
        remaining -= offers.prefix[selected];
        for (int i = 0; i < selected; ++i) {
            const UpdateV2 job{offers.words[i]};
            auto &r = rows[job.Row()];
            if (job.Col() != r.col || job.Start() != r.k)
                throw std::logic_error("noncontiguous K update");
            if (++r.col == stripes) {
                r.k += job.Count();
                r.col = job.Row();
            }
            byLength[job.Count() - 1].push_back(job.word);
        }

        // Match the length histogram used to score the cut. Preserve runs
        // of a common left operand by permuting equal-length records only.
        for (int len = kGroup; len; --len) {
            auto &jobs = byLength[len - 1];
            for (auto word : jobs) {
                auto it = std::min_element(loads.begin(), loads.end());
                bins[it - loads.begin()].push_back(word);
                *it += Price(len);
            }
            size_t cursor = 0;
            for (auto &bin : bins)
                for (auto &word : bin)
                    if (UpdateV2{word}.Count() == len)
                        word = jobs[cursor++];
            jobs.clear();
        }
        for (int q = 0; q < cores; ++q) {
            auto &bin = bins[q];
            if (!(q & 1))
                std::reverse(bin.begin(), bin.end());
            auto early = std::find_if(bin.begin(), bin.end(),
                                      [t](uint32_t w) { return CanPrefetch(UpdateV2{w}, t + 2); });
            if (early != bin.end() && early != bin.begin())
                std::rotate(bin.begin(), early, bin.end());
            result.jobs.insert(result.jobs.end(), bin.begin(), bin.end());
            result.ranges.push_back(static_cast<uint32_t>(result.jobs.size()));
            bin.clear();
        }
    }
    if (remaining || static_cast<int>(result.jobs.size()) != tasks)
        throw std::logic_error("incomplete Cholesky schedule");
    return result;
}
} // namespace llt
