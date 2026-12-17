#pragma once
// One MIX launch per matrix. Build against exactly one release mix8192
// library using the llt_direct_api target in this directory.
#include "acl/acl.h"
#include "aclrtlaunch_custom_llt.h"
#include "llt_schedule.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(LLT_DIRECT_DENSE) || (LLT_DIRECT_DENSE != 0 && LLT_DIRECT_DENSE != 1)
#error "Use the llt_direct_api CMake target for the selected solver"
#endif

namespace llt910 {
class DirectPlan {
    static_assert(llt::kMaxOrder == 8192 && llt::kGroup == 3 && llt::kStripe == 128);
    static_assert(llt::kElementBytes == 4 && llt::kMaxCores == 20 && sizeof(float) == 4);
    static constexpr int n = 8192, cores = 20;
    size_t work_, panels_, jobs_, ranges_, total_;
    llt::Schedule schedule_;
    uint8_t *base_ = nullptr;

    static void Require(bool ok, const char *message) {
        if (!ok)
            throw std::invalid_argument(message);
    }
    static void Check(int64_t rc, const char *call) {
        if (rc != ACL_SUCCESS)
            throw std::runtime_error(std::string(call) + " returned " + std::to_string(rc));
    }
    static size_t Append(size_t &pos, size_t bytes) {
        const size_t start = pos;
        pos += (bytes + 511) & ~size_t(511);
        return start;
    }
    static void Address(const void *p, size_t bytes, size_t alignment) {
        const auto x = reinterpret_cast<uintptr_t>(p);
        Require(p && x % alignment == 0 && x <= UINTPTR_MAX - bytes, "null, misaligned or wrapping extent");
    }
    static bool Separate(const void *a, size_t x, const void *b, size_t y) {
        const auto l = reinterpret_cast<uintptr_t>(a), r = reinterpret_cast<uintptr_t>(b);
        return l + x <= r || r + y <= l;
    }
  public:
    static constexpr int Order() { return n; }
    static constexpr int Cores() { return cores; }
    static constexpr bool FullLowerMatrix() { return LLT_DIRECT_DENSE != 0; }
    static constexpr int Stride() { return FullLowerMatrix() ? n : n + 64; }
    static constexpr size_t MatrixBytes() { return size_t(n) * Stride() * sizeof(float); }
    size_t WorkspaceBytes() const { return total_; }

    DirectPlan() : schedule_(llt::BuildSchedule(n / 128, cores)) {
        Require(llt::MatrixPitch(n) == Stride(), "incompatible solver layout");
#if LLT_DIRECT_DENSE
        static_assert(llt::kDoubleEpochs == 26 && llt::kInputGroup == 8);
        const size_t panelWords = llt::PanelWords(n);
#else
        static_assert(llt::kDoubleEpochs == 18);
        const size_t panelWords = llt::Storage(n);
#endif
        size_t pos = 0;
        work_ = Append(pos, size_t(llt::ModeIndex(n, cores, cores)) * sizeof(float));
        panels_ = Append(pos, panelWords * sizeof(float));
        jobs_ = Append(pos, schedule_.jobs.size() * sizeof(uint32_t));
        ranges_ = Append(pos, schedule_.ranges.size() * sizeof(uint32_t));
        total_ = pos;
    }
    DirectPlan(const DirectPlan &) = delete;
    DirectPlan &operator=(const DirectPlan &) = delete;

    // Setup only. The caller owns the device memory and ACL context.
    // Finish earlier uses before rebinding. Use one plan per active stream.
    void Bind(void *memory, size_t bytes) {
        Address(memory, bytes, 32);
        Require(bytes >= total_, "insufficient workspace");
        auto *b = static_cast<uint8_t *>(memory);
        base_ = nullptr;
        auto upload = [b](size_t offset, const std::vector<uint32_t> &src) {
            const size_t count = src.size() * sizeof(uint32_t);
            Check(aclrtMemcpy(b + offset, count, src.data(), count, ACL_MEMCPY_HOST_TO_DEVICE), "schedule");
        };
        Check(aclrtMemset(b, jobs_, 0, jobs_), "initialize workspace");
        upload(jobs_, schedule_.jobs);
        upload(ranges_, schedule_.ranges);
        base_ = b;
    }

    // A and L must each have at least MatrixBytes() on the current device.
    // Only A's lower triangle is authoritative. In the pitched variant
    // only L's lower triangle is defined. Dense returns exact +0 above it.
    void Enqueue(aclrtStream stream, const float *a, float *l) const {
        Require(base_, "bind a workspace first");
        const size_t bytes = MatrixBytes();
        Address(a, bytes, 32);
        Address(l, bytes, 32);
        Require(Separate(a, bytes, l, bytes) && Separate(a, bytes, base_, total_)
                && Separate(l, bytes, base_, total_), "A, L and workspace must be disjoint");
        Check(ACLRT_LAUNCH_KERNEL(custom_llt)(cores, stream, n, n, const_cast<void *>(static_cast<const void *>(a)), l,
              base_ + work_, base_ + panels_, base_ + jobs_, base_ + ranges_, nullptr), "custom_llt");
    }

    // Optional diagnostic. Call only after synchronizing the last launch.
    int ReadMode() const {
        Require(base_, "no bound workspace");
        std::vector<float> flags(32 * cores);
        const auto *p = base_ + work_ + sizeof(float) * size_t(llt::ModeIndex(n, cores, 0));
        const size_t count = flags.size() * sizeof(float);
        Check(aclrtMemcpy(flags.data(), count, p, count, ACL_MEMCPY_DEVICE_TO_HOST), "read path status");
        for (int q = 0; q < cores; ++q)
            if (!(flags[32 * q] == flags[0] && flags[0] == std::floor(flags[0])
                  && flags[0] >= llt::kFull && flags[0] <= llt::kBlended))
                throw std::runtime_error("inconsistent device mode");
        return static_cast<int>(flags[0]);
    }
};
} // namespace llt910
