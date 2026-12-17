// Test driver only. The integration header does not own ACL or require files.
#include "llt_device.hpp"
#include "llt_host.hpp"

namespace {
using llt910::Plan;
constexpr size_t guard = 512;
constexpr uint8_t sentinel = 0x5b;

template <class F> void ExpectInvalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid argument accepted");
}

uint8_t *Protected(Session &rt, size_t n) {
    auto dst = rt.Allocate(n + 2 * guard);
    CHECK_ACL(aclrtMemset(dst, n + 2 * guard, sentinel, n + 2 * guard));
    return dst + guard;
}

void CheckGuard(const void *p, size_t n) {
    auto *b = static_cast<const uint8_t *>(p);
    for (auto q : {b - guard, b + n}) {
        uint8_t data[guard];
        CHECK_ACL(aclrtMemcpy(data, guard, q, guard, ACL_MEMCPY_DEVICE_TO_HOST));
        if (!std::all_of(data, data + guard, [](uint8_t x) { return x == sentinel; }))
            throw std::runtime_error("guard overwritten");
    }
}

void BadArgs(Plan &plan, uint8_t *workspace, float *a, float *l, aclrtStream stream) {
    for (int n : {0, 8193})
        ExpectInvalid([&] { Plan invalid(n); });
    for (int b : {0, 21})
        ExpectInvalid([&] { Plan invalid(1, b); });
    const int n = plan.Order();
    const size_t bytes = plan.PaddedWorkspaceBytes();
    ExpectInvalid([&] { plan.PaddedAsync(stream, a, l); });
    ExpectInvalid([&] { plan.Bind(nullptr, bytes); });
    ExpectInvalid([&] { plan.Bind(workspace + 1, bytes); });
    ExpectInvalid([&] { plan.Bind(workspace, bytes - 1); });
    plan.Bind(workspace, bytes);
    ExpectInvalid([&] { plan.DenseAsync(stream, a, l); });
    ExpectInvalid([&] { plan.DenseAsync(stream, a, n - 1, l, n); });
    ExpectInvalid([&] { plan.DenseAsync(stream, a, n, l, n - 1); });
    ExpectInvalid([&] { plan.PaddedAsync(stream, a, a); });
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 9) {
        std::cerr << "llt_device_check device n cores samples warmups dense|padded gapA gapL\n";
        return 2;
    }
    const int device = Parse(argv[1], 0, INT32_MAX);
    const int n = Parse(argv[2], 1, 8192);
    const int b = Parse(argv[3], 1, 20);
    const int samples = Parse(argv[4], 1, 1000000);
    const int warmups = Parse(argv[5], 0, 1000000);
    const bool dense = std::string(argv[6]) == "dense";
    const int ga = Parse(argv[7], 0, 8192), gl = Parse(argv[8], 0, 8192);
    if (!dense && (std::string(argv[6]) != "padded" || ga || gl))
        throw std::invalid_argument("expected dense or padded 0 0");

    Plan plan(n, b);
    const int rows = dense ? n : plan.PaddedRows();
    const int lda = dense ? n + ga : plan.PaddedStride();
    const int ldl = dense ? n + gl : plan.PaddedStride();
    const size_t used = dense ? plan.DenseWorkspaceBytes() : plan.PaddedWorkspaceBytes();
    const size_t aBytes = size_t(rows) * lda * 4;
    const size_t lBytes = size_t(rows) * ldl * 4;
    const size_t row = size_t(n) * 4;
    const size_t capacity = std::max(aBytes, lBytes);
    std::ifstream in("../input/A_gm.bin", std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != static_cast<std::streamoff>(row * n))
        throw std::runtime_error("wrong FP32 input length");
    in.seekg(0);
    Session rt;
    rt.Open(device, capacity);
    std::memset(rt.host, dense ? sentinel : 0, aBytes);
    auto *host = static_cast<float *>(rt.host);
    for (int j = 0; j < n; ++j)
        if (!in.read(reinterpret_cast<char *>(host + size_t(j) * lda), row))
            throw std::runtime_error("input read error");
    auto *raw = static_cast<uint8_t *>(rt.host);
    std::vector<uint8_t> original(raw, raw + aBytes);

    auto *a = reinterpret_cast<float *>(Protected(rt, aBytes));
    auto *l = reinterpret_cast<float *>(Protected(rt, lBytes));
    auto *workspace = Protected(rt, used);
    CHECK_ACL(aclrtMemcpy(a, aBytes, rt.host, aBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    auto stream = rt.stream;
    if (n <= 513)
        BadArgs(plan, workspace, a, l, stream);
    plan.Bind(workspace, used);
    if (dense) {
        ExpectInvalid([&] { plan.DenseAsync(stream, a, a); });
        ExpectInvalid([&] { plan.DenseAsync(stream, nullptr, l); });
        ExpectInvalid([&] { plan.DenseAsync(stream, a, reinterpret_cast<float *>(workspace)); });
    }
    CHECK_ACL(aclrtCreateEvent(&rt.start));
    CHECK_ACL(aclrtCreateEvent(&rt.end));
    std::cout << "workspace " << used << "\n";
    for (int i = -warmups; i < samples; ++i) {
        // Poison the output before each call. The immutable input and
        // uploaded schedule remain on the device across every invocation.
        CHECK_ACL(aclrtMemsetAsync(l, lBytes, sentinel, lBytes, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));
        CHECK_ACL(aclrtRecordEvent(rt.start, stream));
        if (dense && lda == n && ldl == n)
            plan.DenseAsync(stream, a, l);
        else if (dense)
            plan.DenseAsync(stream, a, lda, l, ldl);
        else
            plan.PaddedAsync(stream, a, l);
        CHECK_ACL(aclrtRecordEvent(rt.end, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));
        if (i >= 0) {
            float ms;
            CHECK_ACL(aclrtEventElapsedTime(&ms, rt.start, rt.end));
            std::cout << "sample " << i << " " << ms * 1000.f << "\n";
        }
    }
    std::cout << "mode " << plan.ReadMode() << "\n";
    CheckGuard(a, aBytes);
    CheckGuard(l, lBytes);
    CheckGuard(workspace, used);
    CHECK_ACL(aclrtMemcpy(rt.host, capacity, a, aBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    if (std::memcmp(rt.host, original.data(), aBytes))
        throw std::runtime_error("input changed");
    CHECK_ACL(aclrtMemcpy(rt.host, capacity, l, lBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (int i = 0; i < n; ++i) {
        auto *v = host + size_t(i) * ldl;
        for (int j = 0; j <= i; ++j)
            if (!std::isfinite(v[j]) || (j == i && v[j] <= 0.f))
                throw std::runtime_error("bad lower triangle");
        if (dense) {
            // Check the bytes as returned from the device. No host cleanup.
            const auto *p = reinterpret_cast<const uint8_t *>(v);
            for (int j = (i + 1) * 4; j < ldl * 4; ++j)
                if (p[j] != (j < n * 4 ? 0 : sentinel))
                    throw std::runtime_error("upper/gap at " + std::to_string(i) + "," + std::to_string(j));
        } else {
            // The padded kernel defines the lower triangle only.
            std::fill(v + i + 1, v + n, 0.f);
        }
        std::memmove(host + size_t(i) * n, v, row);
    }
    Write("../output/A_gm.bin", rt.host, row * n);
    std::cout << "checked guards input lower" << (dense ? " upper gaps" : "") << "\nfinish\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "llt_device_check: " << e.what() << "\n";
    return 1;
}
