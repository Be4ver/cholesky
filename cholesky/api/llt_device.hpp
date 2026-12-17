#pragma once
// CANN 8.2.RC1 host-side launch API. All matrices live in device memory.
// Include the headers from exactly one non-tracing build of mix8192.
#include "acl/acl.h"
#include "aclrtlaunch_custom_llt.h"
#include "aclrtlaunch_llt_lower_copy.h"
#include "llt_schedule.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace llt910 {

class Plan {
    static_assert(llt::kMaxOrder == 8192 && llt::kGroup == 3 && llt::kStripe == 128);
    static_assert(llt::kElementBytes == 4 && llt::kMaxCores == 20);
    static constexpr size_t Bytes = sizeof(float);
    int order_, padded_, cores_, stride_;
    size_t work_, panels_, jobs_, ranges_, image_, result_, dense_;
    llt::Schedule schedule_;
    uint8_t *base_ = nullptr;
    size_t bound_ = 0;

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
    void CheckIO(const float *a, size_t aBytes, float *l, size_t lBytes, bool dense) const {
        const size_t arena = dense ? DenseWorkspaceBytes() : PaddedWorkspaceBytes();
        Require(base_ && bound_ >= arena, "bind a sufficiently large workspace first");
        Address(a, aBytes, dense ? alignof(float) : 32);
        Address(l, lBytes, dense ? alignof(float) : 32);
        Require(Separate(a, aBytes, l, lBytes) && Separate(a, aBytes, base_, arena)
                    && Separate(l, lBytes, base_, arena), "A, L and the working region must be disjoint");
    }
    void Factor(aclrtStream stream, const void *a, void *l) const {
        Check(ACLRT_LAUNCH_KERNEL(custom_llt)(cores_, stream, order_, padded_, const_cast<void *>(a), l,
              base_ + work_, base_ + panels_, base_ + jobs_, base_ + ranges_, nullptr), "custom_llt");
    }
    void Copy(aclrtStream stream, const void *a, int lda, void *l, int ldl, int width) const {
        Check(ACLRT_LAUNCH_KERNEL(llt_lower_copy)(2 * cores_, stream, order_, width, lda, ldl,
              const_cast<void *>(a), l), "llt_lower_copy");
    }
    size_t Footprint(int stride) const {
        const int64_t elements = int64_t(order_ - 1) * stride + order_;
        Require(stride >= order_ && elements <= INT32_MAX, "invalid row stride in FP32 elements");
        return size_t(elements) * Bytes;
    }

  public:
    explicit Plan(int order, int cores = 20) : order_(order), cores_(cores) {
        Require(order >= 1 && order <= llt::kMaxOrder, "expected 1 <= order <= 8192");
        Require(cores >= 1 && cores <= llt::kMaxCores, "expected 1 <= cores <= 20");
        const int stripes = (order + llt::kStripe - 1) / llt::kStripe;
        padded_ = stripes * llt::kStripe;
        stride_ = llt::MatrixPitch(padded_);
        schedule_ = llt::BuildSchedule(stripes, cores);
        size_t pos = 0;
        work_ = Append(pos, size_t(llt::ModeIndex(padded_, cores_, cores_)) * Bytes);
        panels_ = Append(pos, size_t(llt::Storage(padded_)) * Bytes);
        jobs_ = Append(pos, (schedule_.jobs.empty() ? 1 : schedule_.jobs.size()) * sizeof(uint32_t));
        ranges_ = Append(pos, schedule_.ranges.size() * sizeof(uint32_t));
        image_ = Append(pos, PaddedMatrixBytes());
        result_ = Append(pos, PaddedMatrixBytes());
        dense_ = pos;
    }
    Plan(const Plan &) = delete;
    Plan &operator=(const Plan &) = delete;
    int Order() const { return order_; }
    int Cores() const { return cores_; }
    int PaddedRows() const { return padded_; }
    int PaddedStride() const { return stride_; }
    size_t PaddedMatrixBytes() const { return size_t(padded_) * stride_ * Bytes; }
    size_t PaddedWorkspaceBytes() const { return image_; }
    size_t DenseWorkspaceBytes() const { return dense_; }

    // Synchronous one-time setup. The caller owns the allocation and the
    // current ACL device/context. Finish earlier uses before (re)binding.
    // Each concurrently active stream needs its own plan and workspace.
    void Bind(void *memory, size_t bytes) {
        Address(memory, bytes, 32);
        Require(bytes >= PaddedWorkspaceBytes(), "insufficient workspace");
        auto *b = static_cast<uint8_t *>(memory);
        base_ = nullptr;
        bound_ = 0;
        auto upload = [b](size_t offset, const std::vector<uint32_t> &src) {
            const size_t n = src.size() * sizeof(uint32_t);
            if (n)
                Check(aclrtMemcpy(b + offset, n, src.data(), n, ACL_MEMCPY_HOST_TO_DEVICE), "upload schedule");
        };
        // W and U are overwritten by the kernel. Clear them once at bind.
        Check(aclrtMemset(b, jobs_, 0, jobs_), "initialize workspace");
        upload(jobs_, schedule_.jobs);
        upload(ranges_, schedule_.ranges);
        base_ = b;
        bound_ = bytes;
    }

    // Three ordered launches. Only read A's lower triangle, zero the strict
    // upper triangle of L, preserve row gaps. No allocation or host transfer.
    void DenseAsync(aclrtStream stream, const float *a, int lda, float *l, int ldl) const {
        CheckIO(a, Footprint(lda), l, Footprint(ldl), true);
        Copy(stream, a, lda, base_ + image_, stride_, -padded_);
        Factor(stream, base_ + image_, base_ + result_);
        Copy(stream, base_ + result_, stride_, l, ldl, order_);
    }
    void DenseAsync(aclrtStream stream, const float *a, float *l) const {
        DenseAsync(stream, a, order_, l, order_);
    }

    // One MIX launch. A and L are external padded matrices. Pad the virtual
    // rows and columns with +0 before use. Only L's valid lower half is defined.
    void PaddedAsync(aclrtStream stream, const float *a, float *l) const {
        CheckIO(a, PaddedMatrixBytes(), l, PaddedMatrixBytes(), false);
        Factor(stream, a, l);
    }

    // Optional diagnostic. Call only after synchronizing the last launch.
    int ReadMode() const {
        Require(base_, "no bound workspace");
        std::vector<float> flags(32 * cores_);
        const auto *p = base_ + work_ + Bytes * size_t(llt::ModeIndex(padded_, cores_, 0));
        const size_t n = flags.size() * Bytes;
        Check(aclrtMemcpy(flags.data(), n, p, n, ACL_MEMCPY_DEVICE_TO_HOST), "read path status");
        for (int q = 0; q < cores_; ++q)
            if (!(flags[32 * q] == flags[0] && flags[0] == std::floor(flags[0])
                  && flags[0] >= llt::kFull && flags[0] <= llt::kBlended))
                throw std::runtime_error("inconsistent device mode");
        return static_cast<int>(flags[0]);
    }
};
} // namespace llt910
