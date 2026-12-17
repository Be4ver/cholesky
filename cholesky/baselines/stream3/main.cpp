#include "acl/acl.h"
#include "aclrtlaunch_custom_llt.h"
#include "llt_schedule.h"

#include <charconv>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace llt;
#ifdef LLT_FP32
using FileElement = float;
constexpr auto kFileType = "FP32";
#else
using FileElement = aclFloat16;
constexpr auto kFileType = "FP16";
#endif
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
    if (!file) throw std::runtime_error(std::string("cannot write ") + path);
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
        if (bytes) CHECK_ACL(aclrtMemcpy(dst, bytes, v.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        return dst;
    }

    ~Session() {
        if (stream) aclrtSynchronizeStream(stream);
        if (start) aclrtDestroyEvent(start);
        if (end) aclrtDestroyEvent(end);
        for (auto ptr : buffers) aclrtFree(ptr);
        if (host) aclrtFreeHost(host);
        if (stream) aclrtDestroyStream(stream);
        if (device >= 0) aclrtResetDevice(device);
        if (initialized) aclFinalize();
    }
};
}  // namespace

int main(int argc, char **argv) try {
    if (argc < 5 || argc > 7) {
        std::cerr << "Usage: llt_main device M N blockDim [samples [warmups]]\n";
        return 2;
    }
    const int device = Parse(argv[1], 0, INT32_MAX);
    const int n = Parse(argv[2], 1, 16384);
    if (Parse(argv[3], 1, kMaxOrder) != n) throw std::invalid_argument("expected M == N");
    const int cores = Parse(argv[4], 1, kMaxCores);
    const bool benchmark = argc > 5;
    const int samples = benchmark ? Parse(argv[5], 1, 1000000) : 1;
    const int warmups = argc > 6 ? Parse(argv[6], 0, 1000000) : 0;
    const int pitch = (n + kStripe - 1) / kStripe * kStripe;
    const size_t row = size_t(n) * sizeof(FileElement);
    const size_t fileBytes = row * n;
    const size_t stride = size_t(MatrixPitch(pitch)) * sizeof(FileElement);
    const size_t matrixBytes = stride * pitch;
    const size_t panelBytes = size_t(pitch) * pitch * (sizeof(FileElement) + 4);
    const size_t workBytes = size_t(InverseIndex(pitch, cores)) * sizeof(float);

    std::ifstream input("../input/A_gm.bin", std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != static_cast<std::streamoff>(fileBytes))
        throw std::runtime_error(std::string("expected ../input/A_gm.bin with exactly N*N ") + kFileType + " elements");
    const auto schedule = BuildSchedule(pitch / kStripe, cores);
    Session rt;
    rt.Open(device, fileBytes);
    input.seekg(0);
    if (!input.read(static_cast<char *>(rt.host), fileBytes))
        throw std::runtime_error("short read of ../input/A_gm.bin");
    auto stream = rt.stream;
    auto matrix = rt.Allocate(matrixBytes);
    auto work = rt.Allocate(workBytes);
    auto panels = rt.Allocate(panelBytes);
    auto jobs = rt.Upload(schedule.jobs);
    auto ranges = rt.Upload(schedule.ranges);
    uint8_t *trace = nullptr;
#ifdef LLT_TRACE_PHASES
    const size_t traceBytes = 3 * cores * kTraceWords * sizeof(uint32_t);
    trace = rt.Allocate(traceBytes);
    CHECK_ACL(aclrtMemsetAsync(trace, traceBytes, 0, traceBytes, stream));
#endif
    CHECK_ACL(aclrtMemsetAsync(matrix, matrixBytes, 0, matrixBytes, stream));
    CHECK_ACL(aclrtMemcpy2dAsync(matrix, stride, rt.host, row, row, n, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    uint8_t *saved = nullptr;
    if (benchmark) {
        saved = rt.Allocate(matrixBytes);
        CHECK_ACL(aclrtMemcpyAsync(saved, matrixBytes, matrix, matrixBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
        CHECK_ACL(aclrtCreateEvent(&rt.start));
        CHECK_ACL(aclrtCreateEvent(&rt.end));
    }

    // The operator is in-place. Restore its complete input before every
    // sample and measure only the kernel between the two ACL events.
    for (int i = -warmups; i < samples; ++i) {
        if (benchmark)
            CHECK_ACL(aclrtMemcpyAsync(matrix, matrixBytes, saved, matrixBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
        CHECK_ACL(aclrtMemsetAsync(work, workBytes, 0, workBytes, stream));
        CHECK_ACL(aclrtMemsetAsync(panels, panelBytes, 0, panelBytes, stream));
        if (benchmark) {
            CHECK_ACL(aclrtSynchronizeStream(stream));
            CHECK_ACL(aclrtRecordEvent(rt.start, stream));
        }
        CHECK_ACL(ACLRT_LAUNCH_KERNEL(custom_llt)(cores, stream, n, pitch, matrix, work,
                                                  panels, jobs, ranges, trace));
        if (benchmark) CHECK_ACL(aclrtRecordEvent(rt.end, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));
        if (benchmark) {
            float ms;
            CHECK_ACL(aclrtEventElapsedTime(&ms, rt.start, rt.end));
            if (i >= 0) {
                std::cout << "sample " << i << " " << ms * 1000.0f << '\n';
            }
        }
    }
    CHECK_ACL(aclrtMemcpy2dAsync(rt.host, row, matrix, stride, row, n, ACL_MEMCPY_DEVICE_TO_HOST, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    Write("../output/A_gm.bin", rt.host, fileBytes);
#ifdef LLT_TRACE_PHASES
    std::vector<uint32_t> counters(traceBytes / sizeof(uint32_t));
    CHECK_ACL(aclrtMemcpy(counters.data(), traceBytes, trace, traceBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    Write("../output/trace.bin", counters.data(), traceBytes);
#endif
    std::cout << "finish\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "llt_main: " << e.what() << '\n';
    return 1;
}
