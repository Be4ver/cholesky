// Dense <-> padded device adapters. AIV only, no inter-core dependency.
// signedWidth < 0 packs the lower block triangle into a padded input,
// including zeroed diagonal tails and virtual rows. Other blocks are unused.
// signedWidth > 0 unpacks the lower triangle and explicitly clears the
// strict upper triangle of the user's L. Preserve both external row gaps.
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void llt_lower_copy(int n, int signedWidth, int srcLd, int dstLd,
                                                      GM_ADDR src, GM_ADDR dst) {
    const bool pack = signedWidth < 0;
    const int width = pack ? -signedWidth : signedWidth;
    const int lane = GetBlockIdx();
    const int lanes = GetBlockNum();
    constexpr int capacity = 8192;
    GlobalTensor<float> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 4 * capacity * sizeof(float));
    auto ub = buffer.Get<float>();
    const int span = (width + 7) & ~7;
    Duplicate(ub, 0.f, span);
    Duplicate(ub[1 * capacity], 0.f, span);
    Duplicate(ub[2 * capacity], 0.f, span);
    Duplicate(ub[3 * capacity], 0.f, span);
    const auto init = pipe.FetchEventID(HardEvent::V_MTE3);
    SetFlag<HardEvent::V_MTE3>(init);
    WaitFlag<HardEvent::V_MTE3>(init);
    const DataCopyExtParams write{1, static_cast<uint32_t>(width * sizeof(float)), 0, 0, 0};
    // The virtual rows only exist in the padded input, never in the final L.
    for (int row = n + lane; row < width; row += lanes)
        DataCopyPad(output[row * dstLd], ub, write);

    TEventID ready[4], freeSlot[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        ready[t] = pipe.AllocEventID<HardEvent::MTE2_MTE3>();
        freeSlot[t] = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
        // Also publishes the initial zeros to MTE2 via V -> MTE3 -> MTE2.
        SetFlag<HardEvent::MTE3_MTE2>(freeSlot[t]);
    }
    int slot = 0;
    for (int row = lane; row < n; row += lanes) {
        auto line = ub[slot * capacity];
        const int cnt = row + 1;
        const DataCopyExtParams read{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
        const DataCopyPadExtParams<float> right{true, 0, static_cast<uint8_t>((-cnt) & 7), 0.f};
        WaitFlag<HardEvent::MTE3_MTE2>(freeSlot[slot]);
        // Row lengths increase strictly for each slot. Earlier nonzero
        // prefixes are overwritten and the still-unwritten suffix stays zero.
        DataCopyPad(line, input[row * srcLd], read, right);
        SetFlag<HardEvent::MTE2_MTE3>(ready[slot]);
        WaitFlag<HardEvent::MTE2_MTE3>(ready[slot]);
        // The solver fetches only tiles (i,j) with j <= i, in 128-column blocks.
        // Include the whole diagonal tile so any consumed virtual columns are zero.
        const int count = pack ? ((cnt + 127) & ~127) : width;
        const DataCopyExtParams store{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
        DataCopyPad(output[row * dstLd], line, store);
        SetFlag<HardEvent::MTE3_MTE2>(freeSlot[slot]);
        slot = (slot + 1) % 4;
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        WaitFlag<HardEvent::MTE3_MTE2>(freeSlot[t]);
        pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(freeSlot[t]);
        pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(ready[t]);
    }
}
