#include "llt_host.hpp"

int main(int argc, char **argv) try {
    if (argc < 5 || argc > 7) {
        std::cerr << "Usage: llt_main device M N blockDim [samples [warmups]]\n";
        return 2;
    }
    const int device = Parse(argv[1], 0, INT32_MAX);
    const int n = Parse(argv[2], 1, kMaxOrder);
    if (Parse(argv[3], 1, kMaxOrder) != n) throw std::invalid_argument("expected M == N");
    const int cores = Parse(argv[4], 1, kMaxCores);
    if (n != 8192 || cores != 20)
        throw std::invalid_argument("requires 8192, 20 AIC");
    const bool benchmark = argc > 5;
    const int samples = benchmark ? Parse(argv[5], 1, 1000000) : 1;
    const int warmups = argc > 6 ? Parse(argv[6], 0, 1000000) : 0;
    const int pitch = (n + kStripe - 1) / kStripe * kStripe;
    const size_t row = size_t(n) * sizeof(FileElement);
    const size_t fileBytes = row * n;
    const size_t stride = size_t(MatrixPitch(pitch)) * sizeof(FileElement);
    const size_t matrixBytes = stride * pitch;
    const size_t panelBytes = size_t(PanelWords(pitch)) * sizeof(FileElement);
    const size_t workBytes = size_t(ModeIndex(pitch, cores, cores)) * sizeof(float);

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
    auto resultL = rt.Allocate(matrixBytes);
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
    // Only the rows and columns between n and pitch are virtual.
    if (n != pitch)
        CHECK_ACL(aclrtMemsetAsync(matrix, matrixBytes, 0, matrixBytes, stream));
    CHECK_ACL(aclrtMemcpy2dAsync(matrix, stride, rt.host, row, row, n, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    if (benchmark) {
        CHECK_ACL(aclrtCreateEvent(&rt.start));
        CHECK_ACL(aclrtCreateEvent(&rt.end));
    }

    // The input is immutable. Before every timed call also restore
    // the destination from the original to match the in-place baselines.
    // Only the kernel, including any internal replay, is between events.
    // Always restore the same starting state, outside the event interval.
    for (int i = -warmups; i < samples; ++i) {
        if (benchmark)
            CHECK_ACL(aclrtMemcpyAsync(resultL, matrixBytes, matrix, matrixBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
        CHECK_ACL(aclrtMemsetAsync(work, workBytes, 0, workBytes, stream));
        CHECK_ACL(aclrtMemsetAsync(panels, panelBytes, 0, panelBytes, stream));
        if (benchmark) {
            CHECK_ACL(aclrtSynchronizeStream(stream));
            CHECK_ACL(aclrtRecordEvent(rt.start, stream));
        }
        CHECK_ACL(ACLRT_LAUNCH_KERNEL(custom_llt)(cores, stream, n, pitch, matrix, resultL, work,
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
    CHECK_ACL(aclrtMemcpy2dAsync(rt.host, row, resultL, stride, row, n, ACL_MEMCPY_DEVICE_TO_HOST, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    // Reject numerical breakdown, including a non-positive final pivot.
    // The dense kernel returns the full L. Verify the upper triangle
    // exactly as it came from the device, including the sign of zero.
    auto *out = static_cast<float *>(rt.host);
    for (int i = 0; i < n; ++i) {
        float *r = out + size_t(i) * n;
        if (!(r[i] > 0.0f)) throw std::runtime_error("invalid pivot at row " + std::to_string(i));
        for (int j = 0; j <= i; ++j)
            if (!std::isfinite(r[j])) throw std::runtime_error("nonfinite factor at row " + std::to_string(i));
        for (int j = i + 1; j < n; ++j) {
            uint32_t word;
            std::memcpy(&word, r + j, sizeof(word));
            if (word)
                throw std::runtime_error("upper not zero at " + std::to_string(i) + "," + std::to_string(j));
        }
    }
    std::cout << "upper zero on device\n";
    Write("../output/A_gm.bin", rt.host, fileBytes);
    // Read back the selected path once, outside the timing loop. This
    // diagnostic never determines the algorithm or triggers recomputation.
    std::vector<float> flags(cores * 32);
    const auto info = reinterpret_cast<float *>(work) + ModeIndex(pitch, cores, 0);
    CHECK_ACL(aclrtMemcpy(flags.data(),flags.size()*sizeof(float),info,
                          flags.size()*sizeof(float),ACL_MEMCPY_DEVICE_TO_HOST));
    for (int b = 0; b < cores; ++b) {
        const float v = flags[32 * b];
        if (!(v == flags[0] && v >= kFull && v <= kBlended && v == std::floor(v)))
            throw std::runtime_error("inconsistent mode publication");
    }
    std::cout << "mode " << int(flags[0]) << '\n';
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
