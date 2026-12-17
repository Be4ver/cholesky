#pragma once
#include "acl/acl.h"
#include "aclrtlaunch_custom_llt.h"
#include "llt_schedule.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace llt;
using FileElement = float;
constexpr auto kFileType = "FP32";
static_assert(sizeof(FileElement) == 4 && kElementBytes == 4);

void Check(aclError status, const char *call) {
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(call) + " failed, ACL error " + std::to_string(status));
    }
}

#define CHECK_ACL(call) Check((call), #call)

int Parse(const char *arg, int lo, int hi) {
    int value;
    auto end = arg + std::strlen(arg);
    auto result = std::from_chars(arg, end, value);
    if (result.ec != std::errc() || result.ptr != end || value < lo || value > hi)
        throw std::invalid_argument(std::string("invalid argument ") + arg);
    return value;
}

void Write(const char *path, const void *data, size_t bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char *>(data), bytes);
    file.close();
    if (!file)
        throw std::runtime_error(std::string("cannot write ") + path);
}

// A single process owns a device, one stream, and all launch arguments.
// Keep pinned memory alive until all asynchronous transfers have drained.
struct Session {
    int device = -1;
    bool initialized = false;
    aclrtStream stream = nullptr;
    aclrtEvent start = nullptr, end = nullptr;
    void *host = nullptr;
    std::vector<void *> buffers;

    void Open(int id, size_t bytes) {
        buffers.reserve(7);
        CHECK_ACL(aclInit(nullptr));
        initialized = true;
        CHECK_ACL(aclrtSetDevice(id));
        device = id;
        CHECK_ACL(aclrtCreateStream(&stream));
        CHECK_ACL(aclrtMallocHost(&host, bytes));
    }

    uint8_t *Allocate(size_t bytes) {
        void *buffer = nullptr;
        CHECK_ACL(aclrtMalloc(&buffer, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        buffers.push_back(buffer);
        return static_cast<uint8_t *>(buffer);
    }

    uint8_t *Upload(const std::vector<uint32_t> &v) {
        // A one-word placeholder keeps the kernel argument valid for n <= 256.
        const size_t bytes = v.size() * sizeof(uint32_t);
        auto dst = Allocate(bytes ? bytes : sizeof(uint32_t));
        if (bytes)
            CHECK_ACL(aclrtMemcpy(dst, bytes, v.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        return dst;
    }

    ~Session() {
        if (stream)
            aclrtSynchronizeStream(stream);
        if (start)
            aclrtDestroyEvent(start);
        if (end)
            aclrtDestroyEvent(end);
        for (auto ptr : buffers)
            aclrtFree(ptr);
        if (host)
            aclrtFreeHost(host);
        if (stream)
            aclrtDestroyStream(stream);
        if (device >= 0)
            aclrtResetDevice(device);
        if (initialized)
            aclFinalize();
    }
};
} // namespace
