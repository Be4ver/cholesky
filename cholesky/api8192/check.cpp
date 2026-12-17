// Guard a real device integration, including two calls without a stream drain.
#include "llt_direct.hpp"
#include "llt_host.hpp"

namespace {
using llt910::DirectPlan;
constexpr int n = DirectPlan::Order();
constexpr size_t stride = DirectPlan::Stride();
constexpr size_t bytes = DirectPlan::MatrixBytes();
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

struct Matrix {
    const char *file;
    float *a, *l;
    void Load(void *data) const {
        std::ifstream in(file, std::ios::binary | std::ios::ate);
        if (!in || in.tellg() != std::streamoff(size_t(n) * n * 4))
            throw std::runtime_error("expected a square FP32 input");
        in.seekg(0);
        std::memset(data, 0, bytes);
        for (int i = 0; i < n; ++i)
            if (!in.read(static_cast<char *>(data) + i * stride * 4, n * 4))
                throw std::runtime_error("short read");
    }
    void Init(Session &rt) {
        Load(rt.host);
        a = reinterpret_cast<float *>(Protected(rt, bytes));
        l = reinterpret_cast<float *>(Protected(rt, bytes));
        CHECK_ACL(aclrtMemcpy(a, bytes, rt.host, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    void Verify(Session &rt, const std::string &name) const {
        CheckGuard(a, bytes);
        CheckGuard(l, bytes);
        std::vector<uint8_t> mirror(bytes);
        Load(mirror.data());
        CHECK_ACL(aclrtMemcpy(rt.host, bytes, a, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        if (std::memcmp(rt.host, mirror.data(), bytes))
            throw std::runtime_error("input overwritten");
        CHECK_ACL(aclrtMemcpy(rt.host, bytes, l, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        auto host = static_cast<float *>(rt.host);
        for (int i = 0; i < n; ++i) {
            float *row = host + i * stride;
            for (int j = 0; j <= i; ++j)
                if (!std::isfinite(row[j]) || (j == i && !(row[j] > 0)))
                    throw std::runtime_error("bad factor");
            if constexpr (DirectPlan::FullLowerMatrix()) {
                const auto *data = reinterpret_cast<const unsigned char *>(row);
                for (int j = 4 * (i + 1); j < 4 * n; ++j)
                    if (data[j])
                        throw std::runtime_error("upper triangle is not bitwise +0");
            } else {
                // Pitched ABI defines the lower triangle only.
                std::fill(row + i + 1, row + n, 0.0f);
                std::memmove(host + size_t(i) * n, row, n * 4);
            }
        }
        Write(name.c_str(), rt.host, size_t(n) * n * 4);
    }
};
} // namespace

int main(int argc, char **argv) try {
    if (argc != 4) {
        std::cerr << "usage: llt_direct_check device A0.bin A1.bin\n";
        return 2;
    }
    const int device = Parse(argv[1], 0, INT32_MAX);
    DirectPlan plan;
    Matrix pair[] = {{argv[2]}, {argv[3]}};
    Session rt;
    rt.Open(device, bytes);
    for (auto &m : pair)
        m.Init(rt);

    const auto used = plan.WorkspaceBytes();
    auto *workspace = Protected(rt, used);
    auto *a = pair[0].a, *l = pair[0].l;
    ExpectInvalid([&] { plan.Enqueue(rt.stream, a, l); });
    ExpectInvalid([&] { plan.Bind(nullptr, used); });
    ExpectInvalid([&] { plan.Bind(workspace + 1, used); });
    ExpectInvalid([&] { plan.Bind(workspace, used - 1); });
    plan.Bind(workspace, used);
    ExpectInvalid([&] { plan.Enqueue(rt.stream, a, a); });
    ExpectInvalid([&] { plan.Enqueue(rt.stream, nullptr, l); });
    ExpectInvalid([&] { plan.Enqueue(rt.stream, a, l + 1); });
    ExpectInvalid([&] { plan.Enqueue(rt.stream, a, reinterpret_cast<float *>(workspace)); });
    ExpectInvalid([&] { plan.Enqueue(rt.stream, reinterpret_cast<float *>(workspace), l); });
    std::cout << "workspace " << used << "\nstride " << stride << "\n";

    for (int first : {0, 1}) {
        for (const auto &m : pair)
            CHECK_ACL(aclrtMemset(m.l, bytes, sentinel, bytes));
        const int second = 1 - first;
        plan.Enqueue(rt.stream, pair[first].a, pair[first].l);
        plan.Enqueue(rt.stream, pair[second].a, pair[second].l);
        CHECK_ACL(aclrtSynchronizeStream(rt.stream));
        std::cout << "last " << second << " mode " << plan.ReadMode() << "\n";
        CheckGuard(workspace, used);
        for (int i : {0, 1})
            pair[i].Verify(rt, "L" + std::to_string(first) + "_" + std::to_string(i) + ".bin");
    }
    std::cout << "checked guards inputs lower";
    if constexpr (DirectPlan::FullLowerMatrix())
        std::cout << " upper";
    std::cout << "\nfinish\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "llt_direct_check: " << e.what() << "\n";
    return 1;
}
