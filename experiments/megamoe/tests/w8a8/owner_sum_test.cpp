// Copyright (c) 2026, Lu Lu

// Run the actual GradientTiles SUM and drain code with host memory operations.
// Some loads complete at the acquire event to check the prefetch schedule.
// Device timing and arbitrary hardware reordering are outside this model.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
#define __NPU_DEVICE__ 1
#define __host_aicore__
#define __aicore__
#define __gm__
#define __ubuf__
#define __simd_vf__
#define __VEC_SCOPE__
using GM_ADDR = uint8_t*;
struct MegaMoeTrainTimerDevice {};
namespace MegaMoeTrainTimer { enum DynamicTimingType { AIV_BW_OWNER_DW1_SUM, AIV_BW_OWNER_DW2_SUM,
    AIV_BW_OWNER_DW1_WAIT, AIV_BW_OWNER_DW2_WAIT }; }
uint32_t timedTiles = 0;
struct MegaMoeTrainTimerTileScope {
    template<class... A> MegaMoeTrainTimerTileScope(A...) { ++timedTiles; }
};

namespace AscendC {
using bfloat16_t = uint16_t;
constexpr int EVENT_ID0 = 0, EVENT_ID1 = 1, PIPE_V = 2;
enum class MemDsbT { ALL };
enum class HardEvent { FIX_S, V_MTE2, MTE2_V, V_MTE3, MTE3_V, MTE3_MTE2, MTE3_S, MTE2_S, S_MTE2 };
enum class TPosition { VECCALC, VECIN };
enum class CacheMode { CACHE_MODE_NORMAL, CACHE_MODE_DISABLE };
enum class RoundMode { CAST_NONE, CAST_RINT, UNKNOWN };
bool live[int(HardEvent::S_MTE2) + 1][2]{};
std::vector<HardEvent> events;
// In the final drain fixture a packed remote DMA becomes visible only
// on MTE2_V. A store can overlap one future DMA, never the end of a run.
bool deferLoad = false;
uint16_t* pendingDst = nullptr;
const uint16_t *pendingSrc = nullptr, *blockedSrc = nullptr;
uint64_t* delayedFlag = nullptr;
int32_t* arriving = nullptr;
uint32_t overlaps = 0;
constexpr uint64_t epochValue = 12345;
template<HardEvent e> void SetFlag(int id) { assert(!live[int(e)][id]); live[int(e)][id] = true; }
template<HardEvent e> void WaitFlag(int id) {
    assert(live[int(e)][id]); live[int(e)][id] = false; events.push_back(e);
    if (e == HardEvent::MTE2_V && pendingDst) {
        std::memcpy(pendingDst, pendingSrc, 65536);
        pendingDst = nullptr;
    }
    if (e == HardEvent::MTE3_S) {
        assert(!pendingDst);
        if (delayedFlag) {
            *delayedFlag = epochValue;
            delayedFlag = nullptr;
            blockedSrc = nullptr;
        }
    }
}
template<HardEvent e> void SyncFunc() { SetFlag<e>(0); WaitFlag<e>(0); }
template<MemDsbT> void DataSyncBarrier() {}
template<int> void PipeBarrier() {}
template<class T> T ReadGmByPassDCache(T* p) {
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}
template<class T, class U> void WriteGmByPassDCache(T* p, U v) {
    const T value = static_cast<T>(v);
    std::memcpy(p, &value, sizeof(value));
}
uint64_t GetSystemCycle() { static uint64_t n; return n++; }

alignas(64) uint8_t ub[224*1024];
template<class T> struct LocalTensor {
    T* p;
    uint32_t n;
    LocalTensor(TPosition, uint32_t off, uint32_t len) : p(reinterpret_cast<T*>(ub+off)), n(len) {
        assert(off % 32 == 0 && off + len*sizeof(T) <= sizeof(ub));
    }
    T* GetPhyAddr() const { return p; }
    T GetValue(uint32_t i) const {
        assert(i < n && !events.empty() && events.back() == HardEvent::MTE2_S);
        T value;
        std::memcpy(&value, p + i, sizeof(value));
        return value;
    }
    LocalTensor operator[](uint32_t i) const {
        assert(i < n);
        auto out = *this; out.p += i; out.n -= i;
        return out;
    }
};
template<class T> struct GlobalTensor {
    T* p;
    void SetGlobalBuffer(T* ptr) { p = ptr; }
    void SetL2CacheHint(CacheMode) {}
    T GetValue(int i) { return p[i]; }
};
struct DataCopyExtParams { uint32_t count, len, srcGap, dstGap, pad; };
template<class T> struct DataCopyPadExtParams { bool enable; int a,b,c; };
std::vector<uint32_t> loads, stores;
template<class T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams cp,
                                   DataCopyPadExtParams<T>) {
    // GM -> UB pads each row to the next 32-byte block, even with padding disabled.
    const uint32_t stride = (cp.len + 31U) & ~31U;
    assert(cp.dstGap == 0 && cp.count * stride <= dst.n * sizeof(T));
    loads.push_back(cp.count);
    for (uint32_t i = 0; i < cp.count; ++i)
        std::memcpy(dst.p + i*stride/sizeof(T), src.p + i*(cp.len+cp.srcGap)/sizeof(T), cp.len);
}
template<class T> void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyExtParams cp) {
    assert(cp.srcGap == 0 && cp.count * cp.len <= src.n * sizeof(T));
    if (pendingDst) ++overlaps;
    if (arriving) {
        assert(pendingDst && !*arriving);
        *arriving = 1;  // The helper requests work while another remote DMA is queued.
        arriving = nullptr;
    }
    stores.push_back(cp.count);
    for (uint32_t i = 0; i < cp.count; ++i)
        std::memcpy(dst.p + i*(cp.len+cp.dstGap)/sizeof(T), src.p + i*cp.len/sizeof(T), cp.len);
}
uint32_t packedLoads = 0;
void DataCopy(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src, uint32_t n) {
    assert(n <= dst.n && (n == 32 * 256 || n == 64 * 256 || n == 128 * 256));
    loads.push_back(n / 256); ++packedLoads;
    if (deferLoad) {
        assert(!pendingDst && n == 128 * 256 && src.p != blockedSrc);
        pendingDst = dst.p;
        pendingSrc = src.p;
        return;
    }
    std::memcpy(dst.p, src.p, n * sizeof(bfloat16_t));
}
void DataCopy(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n) {
    assert(n == 64 * 256 && n <= dst.n);
    std::memcpy(dst.p, src.p, n * sizeof(float));
}
void Duplicate(LocalTensor<float> dst, float f, uint32_t n) {
    assert(n <= dst.n); std::fill_n(dst.p, n, f);
}
float expand(uint16_t v) {
    uint32_t x = uint32_t(v) << 16;
    float f; std::memcpy(&f, &x, sizeof(f)); return f;
}
uint16_t roundBf16(float f) {
    uint32_t x; std::memcpy(&x, &f, sizeof(f));
    return uint16_t((x + 0x7fffU + ((x >> 16) & 1U)) >> 16);
}
void Cast(LocalTensor<float> dst, LocalTensor<uint16_t> src, RoundMode mode, uint32_t n) {
    assert(mode == RoundMode::CAST_NONE && n <= dst.n && n <= src.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = expand(src.p[i]);
}
void Cast(LocalTensor<uint16_t> dst, LocalTensor<float> src, RoundMode mode, uint32_t n) {
    assert(mode == RoundMode::CAST_RINT && n <= dst.n && n <= src.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = roundBf16(src.p[i]);
}
void Add(LocalTensor<float> dst, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) {
    assert(n <= dst.n && n <= a.n && n <= b.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = a.p[i] + b.p[i];
}

// Execute the indexed one- and two-guest vector paths with 64 CPU lanes.
namespace Reg {
enum class RegLayout { ZERO };
enum class SatMode { UNKNOWN, NO_SAT };
enum class MaskMergeMode { ZEROING };
enum class MaskPattern { ALL };
enum class LoadDist { DIST_UNPACK_B16 };
enum class StoreDist { DIST_PACK_B32 };
struct CastTrait { RegLayout layout; SatMode sat; MaskMergeMode merge; RoundMode mode; };
template<class T> struct RegTensor { T v[64]; };
template<class T, MaskPattern> bool CreateMask() { return true; }
template<class T, LoadDist> void DataCopy(RegTensor<T>& dst, const T* src) {
    std::copy_n(src, 64, dst.v);
}
template<class T, StoreDist> void DataCopy(T* dst, const RegTensor<T>& src, bool) {
    std::copy_n(src.v, 64, dst);
}
template<class D, class S, const CastTrait& trait>
void Cast(RegTensor<D>& dst, const RegTensor<S>& src, bool) {
    for (int i = 0; i < 64; ++i) {
        if constexpr (trait.mode == RoundMode::CAST_RINT) dst.v[i] = roundBf16(src.v[i]);
        else dst.v[i] = expand(src.v[i]);
    }
}
void Duplicate(RegTensor<float>& dst, float v, bool) { std::fill_n(dst.v, 64, v); }
uint32_t registerAdds = 0;
void Add(RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, bool) {
    ++registerAdds;
    for (int i = 0; i < 64; ++i) dst.v[i] = a.v[i] + b.v[i];
}
} // namespace Reg
} // namespace AscendC

// A GET uses a symmetric address and becomes readable only after quiet.
#define DEEPEP_MEGAMOE_UDMA 1
#define __DAV_C310_VEC__ 1
constexpr int PIPE_S = 0;
struct Qps { unsigned qp_num = 33; } qps;
Qps* aclshmemi_udma_qp_info_fetch() { return &qps; }
GM_ADDR symmetricBase, peerBases[128]{}, queuedDst[128]{}, queuedSrc[128]{};
int worker = 0;
int expectedQp = -1;
constexpr size_t tileBytes = 128 * 256 * sizeof(float);
template<class T, int> void aclshmemx_udma_qp_get_nbi(T* dst, T* src, void*, size_t n, int peer, int qp) {
    const int wantQp = expectedQp >= 0 ? expectedQp : 32 + worker;
    assert(peer > 0 && peer < 128 && peerBases[peer] && !queuedDst[peer] && qp == wantQp && n == tileBytes);
    queuedDst[peer] = dst;
    queuedSrc[peer] = peerBases[peer] + (src - symmetricBase);
}
void aclshmemx_udma_qp_quiet(int peer, int qp) {
    const int wantQp = expectedQp >= 0 ? expectedQp : 32 + worker;
    assert(peer > 0 && peer < 128 && queuedDst[peer] && qp == wantQp);
    std::memcpy(queuedDst[peer], queuedSrc[peer], tileBytes);
    queuedDst[peer] = nullptr;
}

#include "kernels/mega_moe/common/mega_moe_gradient_tiles.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp"
#include "kernels/mega_moe/common/mega_moe_weight_swizzle.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_cube_schedule.hpp"

void checkHomeSnapshot(bool fp32)
{
    using namespace AscendC;
    using namespace MegaMoeBalance;
    constexpr WindowLayout layout(32, 3584, 1792, 8, 8);
    static_assert(layout.activeOffset == layout.epochOffset + 320);
    alignas(64) uint8_t control[layout.tileReadyOffset + 64], other[sizeof(control)]{};
    alignas(64) int32_t map[32 * 16 + 1];
    GM_ADDR windows[32]{};
    int32_t offsets[16]{};
    GlobalTensor<int32_t> ends;
    ends.SetGlobalBuffer(offsets);
    for (uint32_t rank = 0; rank < 32; ++rank) {
        std::fill_n(windows, 32, static_cast<GM_ADDR>(other));
        windows[rank] = control;
        auto init = [&](GradientTiles& t, uint32_t shift = 0, uint32_t h = 3584, uint32_t f = 1792) {
            return t.Init(reinterpret_cast<GM_ADDR>(map + shift), 0, 8, windows, rank, 32, 16,
                          h, f, true, fp32, false, false, true);
        };
        std::memset(control, 0xa5, sizeof(control));
        for (uint64_t epoch = 1; epoch <= 2; ++epoch) {
            const int32_t first = rank * 8;
            std::fill_n(map, 32 * 16 + 1, -1);
            map[0] = first + 1;  // Ignore home slots.
            map[8] = first - 1;
            map[9] = first + 8;
            if (epoch == 1) {
                map[11] = first;
                map[7 * 16 + 8] = map[17 * 16 + 13] = first + 4;
                map[31 * 16 + 15] = first + 7;
            }
            const uint32_t expected = epoch == 1 ? 0x91U : 0U;
            GradientTiles writer{}, fallback{}, wide{};
            assert(!init(fallback, 1) && init(wide, 0, 7168, 2560));
            assert(!fallback.bf16RegisterSum && fallback.sharedHomes.bits[0] == expected);
            windows[rank] = control + 8;
            GradientTiles misaligned{};
            assert(!init(misaligned) && misaligned.sharedHomes.bits[0] == expected);
            windows[rank] = control;
            const bool snapshot = init(writer);
            assert(snapshot);
            assert(!writer.sharedHomes.Any());
            GradientTiles readers[95]{};
            for (auto& reader : readers) assert(init(reader));
            writer.Begin(ends, true, 4096, epoch);
            uint8_t before[sizeof(control)];
            std::memcpy(before, control, sizeof(control));
            std::memset(ub, 0xa5, sizeof(ub));
            loads.clear(); events.clear();
            writer.PublishHomeMask();
            assert(loads == std::vector<uint32_t>{32} && events == std::vector<HardEvent>{HardEvent::MTE2_S});
            assert(ub[16383] == 0xa5 && ub[17408] == 0xa5);
            for (uint32_t i = 0; i < sizeof(control); ++i)
                if (i < layout.epochOffset + 8 || i >= layout.epochOffset + (epoch == 1 ? 24 : 16)) assert(control[i] == before[i]);
            // Once the mixed-core fence joins all lanes, no one needs UB.
            std::memset(ub, 0, sizeof(ub));
            writer.LoadHomeMask();
            assert(writer.bf16RegisterSum == !fp32);
            assert(writer.Epoch() == epoch && writer.sharedHomes.bits[0] == expected);
            for (auto& reader : readers) {
                reader.LoadHomeMask();
                assert(reader.Epoch() == epoch && reader.sharedHomes.bits[0] == expected);
            }
        }
    }
    // Compare the exact ordered contributor sequence, including empty
    // slots, partial words, the last fitting record and the full-scan fallback.
    {
        std::fill_n(windows, 32, static_cast<GM_ADDR>(other));
        windows[0] = control;
        for (uint32_t count : {0U, 1U, 3U, 4U, 5U, 22U, 24U, 25U, 127U, 128U, 129U, 256U}) {
            std::fill_n(map, 512, -1);
            for (uint32_t i = 0; i < count; ++i)
                map[(i / 8) * 16 + 8 + i % 8] = (i * 3U) % 8U;
            GradientTiles fast{}, slow{};
            auto initIndex = [&](GradientTiles& t, bool snapshot) {
                assert(t.Init(reinterpret_cast<GM_ADDR>(map), 0, 8, windows, 0, 32, 16,
                              3584, 1792, true, fp32, false, false, snapshot) == snapshot);
            };
            initIndex(fast, true);
            initIndex(slow, false);
            fast.PublishHomeMask();
            fast.LoadHomeMask();
            assert(fast.indexedGuests == count);
            assert(fast.bf16RegisterSum == !fp32 && !slow.bf16RegisterSum);
            for (uint32_t variant = 0; variant < 2; ++variant) {
                for (uint32_t j = 0; j < 16; ++j) {
                    fast.Active(0)[j] = (j + variant) % 2;
                    fast.Active(1)[j] = (j + variant) % 3;
                }
                GradientTiles::Contributors a{}, b{};
                fast.Collect(a);
                slow.Collect(b);
                assert(a.localRows.bits[0] == b.localRows.bits[0]);
                for (uint32_t e = 0; e <= 8; ++e) assert(a.offsets[e] == b.offsets[e]);
                for (uint32_t j = 0; j < a.offsets[8]; ++j) assert(a.ids.Get(j) == b.ids.Get(j));
            }
        }
        std::fill_n(reinterpret_cast<uint32_t*>(other + layout.activeOffset), 16, 0U);
    }
    for (auto byte : other) assert(byte == 0);
    loads.clear(); events.clear();
}

void checkSnapshot(uint32_t world, uint32_t home, uint32_t copies, bool enabled = true)
{
    using namespace AscendC;
    using namespace MegaMoeBalance;
    assert(FitsBalanceSlots(world, home, copies));
    const uint32_t rank = world / 2, slots = home + copies;
    const WindowLayout layout(world, 7168, 2304, home, copies);
    const size_t stride = layout.tileReadyOffset + 64;
    std::vector<uint8_t> pool(world * stride + 64);
    auto* start = pool.data() + ((64U - (uintptr_t(pool.data()) & 63U)) & 63U);
    GM_ADDR windows[kMaxWorld]{};
    for (uint32_t p = 0; p < world; ++p) windows[p] = start + p * stride;
    alignas(64) int32_t map[kMaxWorld * (kMaxHomeExperts + kMaxReplicaSlots)];
    assert(world * slots <= sizeof(map) / sizeof(map[0]));
    const int32_t first = rank * home;
    for (uint32_t count : {0U, 1U, 4U, 17U, 24U, 25U, 128U, 129U}) {
        if (count > world * copies) continue;
        std::fill_n(map, world * slots, -1);
        for (uint32_t p = 0; p < world; ++p) map[p * slots] = first; // Decoy in a home slot.
        HomeMask expected{};
        for (uint32_t i = 0; i < count; ++i) {
            // Span all batches. The last guest can encode home 31 and physical slot 2047.
            const uint32_t j = count == 1 ? world * copies - 1 : i * (world * copies - 1) / (count - 1);
            const uint32_t e = home - 1 - (3 * i) % home;
            map[(j / copies) * slots + home + j % copies] = first + e;
            expected.Set(e);
        }
        auto init = [&](GradientTiles& t, bool allow, bool fp32) {
            return t.Init(reinterpret_cast<GM_ADDR>(map), 0, home, windows, rank, world, slots,
                          7168, 2304, true, fp32, false, false, allow);
        };
        GradientTiles fast{}, slow{}, bf16{};
        assert(!init(slow, false, true) && init(bf16, true, false) == enabled);
        assert(init(fast, true, true) == enabled);
        if (enabled) {
            // Poison unused UB lanes with a *valid* home to detect accidental padding reads.
            std::memset(ub, 0xa5, sizeof(ub));
            for (uint32_t i = 0; i < 256; ++i) std::memcpy(ub + 16384 + i * 4, &first, 4);
            loads.clear(); events.clear();
            fast.PublishHomeMask();
            const uint32_t batch = 256 / ((copies + 7U) & ~7U);
            const uint32_t batches = (world + batch - 1) / batch;
            assert(loads.size() == batches && events.size() == 2 * batches - 1);
            for (uint32_t b = 0; b < batches; ++b) {
                assert(loads[b] == std::min(batch, world - b * batch));
                assert(events[2 * b] == HardEvent::MTE2_S);
                if (b) assert(events[2 * b - 1] == HardEvent::S_MTE2);
            }
            assert(ub[16383] == 0xa5 && ub[17408] == 0xa5);
            fast.LoadHomeMask();
            assert(fast.indexedGuests == count);
            bf16.PublishHomeMask();
            bf16.LoadHomeMask();
            assert(bf16.indexedGuests == count);
        }
        assert(!fast.bf16RegisterSum && bf16.bf16RegisterSum == enabled);
        for (uint32_t e = 0; e < home; ++e) {
            assert(slow.sharedHomes.Has(e) == expected.Has(e));
            assert(fast.sharedHomes.Has(e) == expected.Has(e));
            assert(bf16.sharedHomes.Has(e) == expected.Has(e));
        }
        if (!enabled) continue;
        // Read activation after publication and compare the exact peer order against full scan.
        for (uint32_t variant = 0; variant < 2; ++variant) {
            for (uint32_t p = 0; p < world; ++p)
                for (uint32_t s = 0; s < slots; ++s)
                    fast.Active(p)[s] = variant ? (p + s) % 3 : 1U;
            GradientTiles::Contributors a{}, b{}, c{};
            fast.Collect(a);
            slow.Collect(b);
            bf16.Collect(c);
            for (auto* result : {&a, &c}) {
                assert(result->localRows.bits[0] == b.localRows.bits[0]);
                for (uint32_t e = 0; e <= home; ++e) assert(result->offsets[e] == b.offsets[e]);
                for (uint32_t j = 0; j < result->offsets[home]; ++j) assert(result->ids.Get(j) == b.ids.Get(j));
            }
        }
    }
    loads.clear(); events.clear();
}

void checkSettings()
{
    using namespace MegaMoeBalance;
    int32_t map[32 * 16]{};
    GM_ADDR windows[32];
    std::fill_n(windows, 32, reinterpret_cast<GM_ADDR>(map));
    for (bool fp32 : {false, true}) for (bool transpose : {false, true})
    for (bool packed : {false, true}) for (uint32_t h : {3520U, 3584U}) for (uint32_t f : {1728U, 1792U}) {
        GradientTiles tiles{};
        tiles.Init(windows[0], 0, 8, windows, 0, 32, 16, h, f, true, fp32, transpose, packed);
        assert(tiles.packedPartials == ((packed || fp32) && h == 3584U && f == 1792U));
        const WindowLayout layout = WindowLayout::W8A8(32, h, f, 8, 8);
        assert(tiles.partialOffset[0] == layout.grad1Offset && tiles.partialOffset[1] == layout.grad2Offset);
        const uint64_t plane = uint64_t(h) * f * tiles.ElementBytes();
        assert(layout.grad1Offset + 8 * 2 * plane <= layout.grad2Offset);
        assert(layout.grad2Offset + 8 * plane <= layout.totalBytes);
    }
}

// Simulate the producer's FIX in logical swizzle order. A rectangular
// projection catches a stale pitch even if H == 2F for the production shape.
void checkFp32OutputLayout(bool transposed)
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    constexpr uint32_t world = 4, home = 2, slots = 4, h = 512, f = 768;
    constexpr uint32_t plane = h * f;
    const WindowLayout layout(world, h, f, home, slots - home);
    std::vector<uint64_t> ctrl(layout.controlBytes / 8), a(layout.totalBytes / 8), b(a.size());
    GM_ADDR windows[] = {reinterpret_cast<GM_ADDR>(ctrl.data()), reinterpret_cast<GM_ADDR>(a.data()),
                         reinterpret_cast<GM_ADDR>(b.data()), reinterpret_cast<GM_ADDR>(ctrl.data())};
    int32_t map[world * slots];
    std::fill_n(map, world * slots, -1);
    map[slots + 2] = map[2 * slots + 3] = 1;
    GradientTiles tiles{};
    tiles.Init(reinterpret_cast<GM_ADDR>(map), 0, home, windows, 0, world, slots, h, f, true, true, transposed);
    assert(tiles.packedPartials);
    ctrl[layout.epochOffset / 8] = epochValue;
    tiles.Active(0)[1] = tiles.Active(1)[2] = tiles.Active(2)[3] = 1;
    // (2^24 - 2^24) + odd. Summing the second guest first changes the answer.
    std::vector<float> w1(home * 2 * plane, 16777216.f), w2(home * plane, 16777216.f);
    for (unsigned m : {0U, 1U}) {
        const uint32_t rows = m ? h : 2 * f, cols = m ? f : h;
        const uint32_t pitch = transposed ? rows : cols;
        assert(tiles.OutputCols(m) == pitch);
        auto* first = reinterpret_cast<float*>(tiles.Partial(1, 2, m));
        auto* second = reinterpret_cast<float*>(tiles.Partial(2, 3, m));
        std::fill_n(first, rows * cols, -16777216.f);
        for (uint32_t j = 0; j < rows * cols / 65536U; ++j) {
            const auto coord = MegaMoeTrainW8A8::SwizzleWeightTile(j, rows / 256, cols / 256);
            const uint32_t r = (transposed ? coord.n : coord.m) * 256;
            const uint32_t c = (transposed ? coord.m : coord.n) * 256;
            const uint32_t base = r * pitch + c * 256;
            for (uint32_t i = 0; i < 256; ++i) for (uint32_t k = 0; k < 256; ++k) {
                const uint32_t x = coord.m * 256 + (transposed ? k : i);
                const uint32_t y = coord.n * 256 + (transposed ? i : k);
                second[base + i * 256 + k] = float(2 * (x * cols + y) + 1);
            }
            PublishGradientTilePair(tiles.Flags(0, 1, m), epochValue, r, c, pitch);
            WriteGradientTilePairFlags(tiles.Flags(1, 2, m), epochValue, r, c, pitch);
            WriteGradientTilePairFlags(tiles.Flags(2, 3, m), epochValue, r, c, pitch);
        }
    }
    for (uint32_t lane = 0; lane < 32; ++lane) {
        GradientTiles::OwnerDrain drain{};
        tiles.StartDrain(drain, lane, 32, reinterpret_cast<GM_ADDR>(w1.data()),
                         reinterpret_cast<GM_ADDR>(w2.data()), true);
        tiles.DrainReady(drain, 32, false, nullptr);
        assert(!drain.pending);
    }
    for (unsigned m : {0U, 1U}) {
        const auto& w = m ? w2 : w1;
        const uint32_t rows = m ? h : 2 * f, cols = m ? f : h;
        for (uint32_t i = 0; i < rows * cols; ++i) {
            const auto dst = transposed ? (i % cols) * rows + i / cols : i;
            assert(w[i] == 16777216.f && w[rows * cols + dst] == float(2 * i + 1));
        }
    }
}

// Emulate full 256x256 FIX writes in scheduler order, then read every 128-row
// ready half in strips. Each worker may borrow individual jobs before its
// persistent range. The destination is determined by coordinates alone.
void checkPackedReads(uint32_t rows, uint32_t cols)
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    const uint32_t ms = rows / 256, ns = cols / 256;
    std::vector<uint16_t> plane(rows * cols);
    auto sample = [](uint32_t r, uint32_t c) { return uint16_t((r * 40503U) ^ (c * 317U)); };
    std::vector<uint8_t> hits(ms * ns);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        for (uint32_t job = lane; job < ms * ns; job += 32) {
            const auto c = MegaMoeTrainW8A8::SwizzleWeightTile(job, ms, ns);
            const uint32_t block = c.m * ns + c.n;
            assert(c.m < ms && c.n < ns);
            ++hits[block];
            assert(hits[block] == 1);
            for (uint32_t r = 0; r < 256; ++r) for (uint32_t i = 0; i < 256; ++i)
                plane[(block * 256 + r) * 256 + i] = sample(c.m * 256 + r, c.n * 256 + i);
        }
    }
    for (auto n : hits) assert(n == 1U);
    GradientTiles tiles{};
    tiles.packedPartials = true;
    auto* src = reinterpret_cast<GM_ADDR>(plane.data());
    for (uint32_t r = 0; r < rows; r += 128) for (uint32_t c = 0; c < cols; c += 256) {
        assert(GradientTileIndex(r, c, cols) == uint64_t(r / 128) * ns + c / 256);
        for (uint32_t strip : {32U, 64U, 128U}) for (uint32_t d = 0; d < 128; d += strip) {
            LocalTensor<uint16_t> dst(TPosition::VECCALC, 0, strip * 256);
            if (strip == 32) tiles.CopyBf16Partial<32>(dst, src, r + d, c, cols);
            if (strip == 64) tiles.CopyBf16Partial<64>(dst, src, r + d, c, cols);
            if (strip == 128) tiles.CopyBf16Partial<128>(dst, src, r + d, c, cols);
            for (uint32_t i = 0; i < strip; ++i) for (uint32_t j = 0; j < 256; ++j)
                assert(dst.p[i * 256 + j] == sample(r + d + i, c + j));
        }
    }
}

void checkPackedDrain(uint32_t matrix)
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    GradientTiles tiles{};
    tiles.home = 8; tiles.slots = 16; tiles.world = 32;
    tiles.hidden = 3584; tiles.ffn = 1792;
    tiles.tileCount[0] = 392; tiles.tileCount[1] = 196;
    tiles.singleRemoteBf16 = tiles.packedPartials = tiles.prefetchRemote = true;
    const uint32_t cols = matrix ? tiles.ffn : tiles.hidden, nc = cols / 256;
    const uint32_t end = tiles.tileCount[matrix];
    const uint32_t words = 16 * 588 * kEpochLineWords;
    std::vector<uint64_t> localFlags(words, epochValue), remote(words + 3584 * cols / 4, epochValue);
    tiles.regions[0] = reinterpret_cast<GM_ADDR>(localFlags.data());
    tiles.regions[1] = reinterpret_cast<GM_ADDR>(remote.data());
    tiles.partialOffset[matrix] = words * sizeof(uint64_t);
    auto* src = reinterpret_cast<uint16_t*>(tiles.Partial(1, 8, matrix));
    std::vector<uint16_t> out(3584 * cols);
    const auto offset = [=](uint32_t row, uint32_t col) {
        return ((row / 256 * nc + col / 256) * 256 + row % 256) * 256 + col % 256;
    };
    for (uint32_t i = 0; i < out.size(); ++i)
        src[i] = i % 17 ? roundBf16((float(i % 313) - 156.0f) / 31.0f) : 0x8000;
    const auto initial = [](uint32_t i) {
        return uint16_t(i % 29 ? roundBf16((float(i % 241) - 120.0f) / 17.0f) : 0x8000U);
    };
    enum Mode { Full, Holes, LateRemote, LateLocal, Handoff, MidRun, Helper, Legacy, Early, NoFold, MidNoFold };
    deferLoad = true;
    for (auto mode : {Full, Holes, LateRemote, LateLocal, Handoff, MidRun, Helper, Legacy, Early, NoFold, MidNoFold}) {
        for (bool local : {false, true}) for (uint32_t w = 0; w < (mode == Full ? 32U : 1U); ++w) {
            if (mode == LateLocal && !local) continue;
            const uint32_t first = OwnerQueueStart(w, matrix ? 0U : 196U);
            const uint32_t completed = mode == Holes ? 0x12U : 0U;
            GradientTiles::OwnerDrain d{};
            d.count = d.pending = 1; d.epoch = epochValue;
            d.assisting = mode == Helper;
            d.table.ids.Set(0, 16 + 8); d.table.offsets[1] = 1;
            auto& q = d.queues[0];
            q = {0, matrix, cols, first, end, completed, local, reinterpret_cast<GM_ADDR>(out.data())};
            tiles.ownerPrefetch = mode != Legacy;
            if (mode == LateRemote || mode == LateLocal) {
                const uint32_t delayed = first + (mode == LateLocal ? 64U : 0U);
                delayedFlag = (mode == LateLocal ? tiles.Flags(0, 0, matrix) : tiles.Flags(1, 8, matrix))
                              + delayed * kEpochLineWords;
                *delayedFlag = epochValue - 1U;
                blockedSrc = src + offset(delayed / nc * 128, delayed % nc * 256);
            }
            const auto verify = [&](bool check) {
                uint32_t liveTiles = 0;
                for (uint32_t t = first, bit = 1U; t < end; t += 32, bit <<= 1U) {
                    const bool skip = (completed & bit) || (mode == Early && t != first);
                    if (!skip) ++liveTiles;
                    for (uint32_t y = 0; y < 128; ++y) for (uint32_t x = 0; x < 256; ++x) {
                        const uint32_t r = t / nc * 128 + y, c = t % nc * 256 + x;
                        const uint32_t i = r * cols + c;
                        if (!check) out[i] = initial(i);
                        else {
                            const float base = local ? expand(initial(i)) : 0.0f;
                            const auto expected = skip ? initial(i) : roundBf16(base + expand(src[offset(r, c)]));
                            assert(out[i] == expected);
                        }
                    }
                }
                return liveTiles;
            };
            const auto expected = verify(false);
            timedTiles = packedLoads = overlaps = 0;
            events.clear(); stores.clear(); loads.clear();
            const bool midRun = mode == MidRun || mode == MidNoFold;
            const bool dualFold = mode != NoFold && mode != MidNoFold;
            const bool ask = midRun || mode == Handoff || mode == NoFold;
            int32_t request = !midRun, reply = 0, split[4]{};
            if (midRun) arriving = &request;
            GradientTiles::AdaptiveHandoff handoff{&request, &reply, split, 4U, true, true, dualFold};
            const bool early = mode == Early;
            const bool used = tiles.DrainReady(d, 32, !early, nullptr, ask ? &handoff : nullptr,
                                               early ? 1U : 0U);
            assert(used == early && d.pending == uint32_t(early));
            assert(!arriving);
            if (midRun && matrix) {
                assert(reply == OwnerComplete && d.takeFold == dualFold);  // dW2 fits in the first run.
            } else if (ask && dualFold && (matrix || midRun)) {
                // The original owner retains all short dW2 / remaining dW1 tiles;
                // its partner performs only the fallback fold.
                assert(reply == OwnerBusy && !d.takeFold && split[0] == 0 && q.limit == end);
            } else if (ask) {
                assert(reply == AssistSum && uint32_t(split[0]) == q.limit && q.limit < end &&
                       uint32_t(split[3]) == end);
                if (midRun) assert(uint32_t(split[0]) >= first + 8 * 32);
                q.head = q.limit; q.limit = end;
                d.assisting = true; d.pending = 1;
                tiles.DrainReady(d, 32, true, nullptr);
                assert(!d.pending);
            }
            verify(true);
            assert(!pendingDst && !blockedSrc && !delayedFlag);
            assert(timedTiles == expected && stores.size() == expected && packedLoads == expected);
            for (auto& pair : live) assert(!pair[0] && !pair[1]);
            const uint32_t retires = std::count(events.begin(), events.end(), HardEvent::MTE3_S);
            assert(retires + overlaps == expected);
            if (mode == Full) assert(retires == (expected + 7U) / 8U);
            if (mode == Helper || mode == Legacy || mode == Early) assert(!overlaps);
            else assert(overlaps > 0);
        }
    }
    deferLoad = false;
}

void checkOwnerGet(uint32_t matrix)
{
    using namespace MegaMoeBalance;
    GradientTiles tiles{};
    tiles.home = 8; tiles.slots = 16; tiles.world = 32;
    tiles.sharedHomes.Set(0);
    tiles.hidden = tiles.ffn = 1792;
    tiles.fp32 = tiles.prefetchRemote = tiles.packedPartials = true;
    const uint32_t cols = tiles.hidden, rows = matrix ? tiles.hidden : 2 * tiles.ffn;
    std::vector<float> scratch(8 * tileBytes / sizeof(float)), packed(rows * cols), output(rows * cols);
    symmetricBase = tiles.regions[0] = reinterpret_cast<GM_ADDR>(output.data());
    peerBases[1] = tiles.regions[1] = reinterpret_cast<GM_ADDR>(packed.data());
    auto* buf = reinterpret_cast<GM_ADDR>(scratch.data());
    tiles.BindUdma(buf, 1, 32, 8);  // No spare QP for worker 1.
    assert(!tiles.udmaScratch);
    tiles.BindUdma(buf, 0, 32, 8);
    assert(tiles.udmaScratch == buf);
    GradientTiles::Contributors table{};
    table.ids.Set(0, 16 + 8);
    table.offsets[1] = 1;
    for (uint32_t i = 0; i < packed.size(); ++i) packed[i] = float(i % 997);
    for (bool local : {true, false}) {
        std::fill(output.begin(), output.end(), 0.5f);
        auto expected = output;
        // A strided run spans both 128-row halves and reuses the first bank.
        GradientTiles::OwnerQueue q{0, matrix, cols, 3, 96, 0, local, symmetricBase};
        tiles.SumUdmaRun(table, q, q.head, 32, 3, nullptr);
        for (uint32_t i = 0; i < output.size(); ++i) {
            const uint32_t r = i / cols, c = i % cols;
            if (GradientTileIndex(r, c, cols) % 32 != q.head || GradientTileIndex(r, c, cols) >= q.limit) continue;
            const auto offset = ((r / 256 * (cols / 256) + c / 256) * 256 + r % 256) * 256 + c % 256;
            expected[i] = (local ? 0.5f : 0.f) + packed[offset];
        }
        assert(!queuedDst[1] && output == expected);
    }
}

// Dense mode, two or three sources on different nodes. Only the first eight workers may pull
// the local peer. Both the two-GET and mixed MTE/GET cases must sum in
// contributor order and leave the next half of the output untouched.
void checkEarlyOwnerGet()
{
    using namespace MegaMoeBalance;
    constexpr size_t words = tileBytes / sizeof(float);
    constexpr size_t prefix = 1024;
    std::vector<float> scratch(9 * 8 * words);
    for (int lane : {0, 8}) for (bool third : {false, true}) {
        worker = lane;
        qps.qp_num = 41;
        GradientTiles tiles{};
        tiles.home = 8; tiles.slots = 16; tiles.world = 16; tiles.ownerNodeRanks = 8;
        tiles.sharedHomes.Set(0);
        tiles.hidden = tiles.ffn = 256;
        tiles.fp32 = tiles.prefetchRemote = tiles.packedPartials = true;
        tiles.tileCount[1] = 2;
        tiles.partialOffset[1] = prefix * sizeof(float);
        std::vector<float> base(prefix + 2 * words), nearPeer(base.size(), -16777216.f);
        std::vector<float> farPeer(base.size(), 1.f), output(2 * words, 16777216.f);
        std::vector<float> lastPeer(base.size(), 2.f);
        peerBases[10] = tiles.regions[10] = reinterpret_cast<GM_ADDR>(lastPeer.data());
        symmetricBase = tiles.regions[0] = reinterpret_cast<GM_ADDR>(base.data());
        peerBases[1] = tiles.regions[1] = reinterpret_cast<GM_ADDR>(nearPeer.data());
        peerBases[9] = tiles.regions[9] = reinterpret_cast<GM_ADDR>(farPeer.data());
        tiles.BindUdma(reinterpret_cast<GM_ADDR>(scratch.data()), lane, 32, 24);
        GradientTiles::OwnerDrain d{};
        d.count = d.pending = 1;
        d.epoch = AscendC::epochValue;
        d.table.offsets[1] = third ? 3 : 2;
        if (third) {
            d.table.ids.Set(2, 10 * 16 + 8);
            tiles.Flags(10, 8, 1)[0] = d.epoch;
        }
        d.table.ids.Set(0, 1 * 16 + 8);
        d.table.ids.Set(1, 9 * 16 + 8);
        d.queues[0] = {0, 1, 256, 0, 1, 0, true, reinterpret_cast<GM_ADDR>(output.data())};
        tiles.Flags(0, 0, 1)[0] = tiles.Flags(1, 8, 1)[0] = d.epoch;
        assert(!tiles.DrainReady<true>(d, 32, false, nullptr, nullptr, 1));
        assert(!d.issuedMask && !queuedDst[1] && !queuedDst[9]);
        tiles.Flags(9, 8, 1)[0] = d.epoch;
        assert(tiles.DrainReady<true>(d, 32, false, nullptr, nullptr, 1));
        assert(d.issuedMask == ((lane ? 2U : 3U) | (third ? 4U : 0U)) && d.pending == 1);
        assert((queuedDst[1] != nullptr) == (lane == 0) && queuedDst[9] && (queuedDst[10] != nullptr) == third);
        for (float v : output) assert(v == 16777216.f);
        tiles.DrainReady(d, 32, true, nullptr);
        assert(!d.pending && !d.issuedMask && !queuedDst[1] && !queuedDst[9] && !queuedDst[10]);
        for (size_t i = 0; i < output.size(); ++i) assert(output[i] == (i < words ? (third ? 3.f : 1.f) : 16777216.f));
    }
    qps.qp_num = 33;
    worker = 0;
}

#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
// Drive the actual queue and tile code with every home replicated. Alternate
// local activity and withhold the final FIX to exercise a hole in the last word.
template<class T>
void checkWideOwners(uint32_t world)
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    constexpr bool fp32 = std::is_same_v<T, float>;
    const auto store = [](float x) -> T {
        if constexpr (std::is_same_v<T, float>) return x;
        return roundBf16(x);
    };
    const auto partial = [](uint32_t e) { return float(e + 1) + (std::is_same_v<T, float> ? 1.f / 512.f : 0.f); };
    const uint32_t home = 256 / world, slots = 2 * home, n = 256, plane = n * n;
    const WindowLayout layout(world, n, n, home, home);
    assert(!layout.listStride && FitsBalanceSlots(world, home, home));
    std::vector<uint64_t> ctrl(layout.controlBytes / 8), remote(layout.totalBytes / 8);
    GM_ADDR windows[] = {reinterpret_cast<GM_ADDR>(ctrl.data()), reinterpret_cast<GM_ADDR>(remote.data()),
                         reinterpret_cast<GM_ADDR>(ctrl.data()), reinterpret_cast<GM_ADDR>(ctrl.data())};
    std::vector<int32_t> map(world * slots, -1);
    for (uint32_t e = 0; e < home; ++e) map[slots + home + e] = e;
    GradientTiles tiles{};
    tiles.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows, 0, world, slots,
               n, n, true, fp32, false);
    tiles.singleRemoteBf16 = !fp32;
    ctrl[layout.epochOffset / 8] = epochValue;
    for (uint32_t e = 0; e < home; ++e) {
        assert(tiles.SharedHome(e));
        tiles.Active(0)[e] = e % 2;
        tiles.Active(1)[home + e] = 1;
        for (uint32_t m = 0; m < 2; ++m) {
            for (uint32_t i = 0; i < tiles.tileCount[m]; ++i) {
                tiles.Flags(0, e, m)[i * kEpochLineWords] = epochValue;
                tiles.Flags(1, home + e, m)[i * kEpochLineWords] = epochValue;
            }
            auto* src = reinterpret_cast<T*>(tiles.Partial(1, home + e, m));
            std::fill_n(src, plane * (2 - m), store(partial(e)));
        }
    }
    std::vector<T> w1(home * 2 * plane, store(-2)), w2(home * plane, store(-2));
    auto* dw1 = reinterpret_cast<GM_ADDR>(w1.data());
    auto* dw2 = reinterpret_cast<GM_ADDR>(w2.data());
    auto* last = tiles.Flags(1, slots - 1, 0);
    *last = 0;
    for (uint32_t worker = 0; worker < 32; ++worker) {
        GradientTiles::OwnerDrain drain{};
        tiles.StartDrain(drain, worker, 32, dw1, dw2, true);
        assert(drain.table.offsets[home] == home);
        for (uint32_t first = 0; first < home; first += kMaxHomeExperts) {
            if (first) tiles.QueueHomes(drain, worker, 32, dw1, dw2, true, GradientTiles::DrainPart::All, first);
            assert(drain.count <= 2 * kMaxHomeExperts);
            if (!worker && first + kMaxHomeExperts == home) {
                tiles.DrainReady(drain, 32, false, nullptr);
                assert(drain.pending == 1);
                *last = epochValue;
            }
            tiles.DrainReady(drain, 32, true, nullptr);
            assert(!drain.pending);
        }
    }
    for (uint32_t e = 0; e < home; ++e) {
        const auto expected = store(partial(e) - (e % 2 ? 2 : 0));
        for (uint32_t i = 0; i < 2 * plane; ++i) assert(w1[e * 2 * plane + i] == expected);
        for (uint32_t i = 0; i < plane; ++i) assert(w2[e * plane + i] == expected);
    }
}
#endif

void checkTwoLevelPreReduce()
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    constexpr uint32_t world = 16U, rpn = 8U, home = 4U, copies = 4U, slots = home + copies;
    constexpr uint32_t h = 256U, f = 256U;
    constexpr uint32_t planeElems = h * f;
    constexpr uint32_t tileElems = kGradTileM * kGradTileN;
    const WindowLayout layout = WindowLayout::W8A8(world, h, f, home, copies);
    const size_t stride = layout.totalBytes;
    std::vector<uint8_t> pool(world * stride + 64U, 0U);
    auto* aligned = pool.data() + ((64U - (uintptr_t(pool.data()) & 63U)) & 63U);
    GM_ADDR windows[world]{};
    for (uint32_t p = 0; p < world; ++p) windows[p] = aligned + p * stride;
    alignas(64) int32_t map[world * slots];
    std::fill_n(map, world * slots, -1);

    // Owner rank 0 (node 0):
    // - global expert 1 (rank 0, e=1):
    //     node 0: rank 3 slot 4 (active -> same-node, NOT collapsed)
    //     node 1: rank 9 slot 4 (active -> elected rep),
    //             rank 9 slot 5 (active -> same-rank sibling),
    //             rank 11 slot 5 (active -> sibling),
    //             rank 14 slot 4 (active -> sibling)
    // - global expert 2 (rank 0, e=2):
    //     node 1: rank 10 slot 6 (active -> single active replica, NOT tagged),
    //             rank 12 slot 6 (inactive -> ignored)
    map[3 * slots + 4] = 1;
    map[9 * slots + 4] = 1;
    map[9 * slots + 5] = 1;
    map[11 * slots + 5] = 1;
    map[14 * slots + 4] = 1;
    map[10 * slots + 6] = 2;
    map[12 * slots + 6] = 2;

    auto initRank = [&](GradientTiles& t, uint32_t r, bool fp32, uint32_t nodeRanks, bool allowSnap) {
        const bool snap = t.Init(reinterpret_cast<GM_ADDR>(map), 0, home, windows, r, world, slots,
                                 h, f, true, fp32, false, false, allowSnap);
        t.preReduceNodeRanks = nodeRanks;
        return snap;
    };

    // Write epoch + active bits across all ranks.
    const uint64_t ep = epochValue;
    for (uint32_t p = 0; p < world; ++p) {
        GradientTiles tmp{};
        initRank(tmp, p, true, rpn, false);
        WriteGmByPassDCache(reinterpret_cast<uint64_t*>(tmp.regions[p] + tmp.epochOffset), ep);
        std::fill_n(tmp.Active(p), slots, 0U);
    }
    GradientTiles owner{};
    assert(initRank(owner, 0, true, rpn, true));
    owner.Active(0)[1] = 1U;
    owner.Active(0)[2] = 0U;
    owner.Active(3)[4] = 1U;
    owner.Active(9)[4] = 1U;
    owner.Active(9)[5] = 1U;
    owner.Active(11)[5] = 1U;
    owner.Active(14)[4] = 1U;
    owner.Active(10)[6] = 1U;
    owner.Active(12)[6] = 0U;  // Inactive replica on node 1 must not trigger pre-reduce.
    owner.PublishHomeMask();
    owner.LoadHomeMask();

    // 1. Verify fallback when preReduceNodeRanks == 0, world <= rpn, or !fp32.
    {
        GradientTiles fb{};
        initRank(fb, 0, true, 0U, false);
        assert(!fb.TwoLevelActive());
        GradientTiles::Contributors tc{};
        tc.ids.Init(fb.regions[0], layout, 0);
        fb.Collect(tc);
        assert(tc.offsets[2] - tc.offsets[1] == 5U);  // Uncollapsed: rank 3, 9s4, 9s5, 11, 14.
        for (uint32_t i = tc.offsets[1]; i < tc.offsets[2]; ++i) assert(!(tc.ids.Get(i) & kPreReducedBit));

        GradientTiles fbWide{};
        initRank(fbWide, 0, true, world, false);
        assert(!fbWide.TwoLevelActive());
        GradientTiles fbBf16{};
        initRank(fbBf16, 0, false, rpn, false);
        assert(!fbBf16.TwoLevelActive());

        GradientTiles repFb{};
        initRank(repFb, 9, true, 0U, false);
        PreReducePlan p{};
        repFb.CollectPreReduce(p);
        assert(p.count == 0U && !p.pending);
    }

    // 2. Verify intra-node collapse & tagging on BOTH snapshot path and full-scan fallback.
    for (bool useSnap : {true, false}) {
        GradientTiles ow{};
        assert(initRank(ow, 0, true, rpn, useSnap) == useSnap);
        if (useSnap) ow.LoadHomeMask();
        assert(ow.TwoLevelActive());
        GradientTiles::Contributors tc{};
        tc.ids.Init(ow.regions[0], layout, 0);
        ow.Collect(tc);
        // Expert 1: same-node (3,4) untagged + collapsed node-1 ShardGroup (gIdx=0) tagged.
        assert(tc.offsets[2] - tc.offsets[1] == 2U);
        assert(tc.ids.Get(tc.offsets[1]) == (3U * slots + 4U));
        assert(tc.ids.Get(tc.offsets[1] + 1U) == (0U | kPreReducedBit));
        assert(tc.shardGroupCount == 1U && tc.shardGroups[0].count == 4U);
        assert(tc.shardGroups[0].ids[0] == 9U * slots + 4U);
        assert(tc.shardGroups[0].ids[1] == 9U * slots + 5U);
        assert(tc.shardGroups[0].ids[2] == 11U * slots + 5U);
        assert(tc.shardGroups[0].ids[3] == 14U * slots + 4U);
        // Expert 2: single active replica (10,6) untagged.
        assert(tc.offsets[3] - tc.offsets[2] == 1U);
        assert(tc.ids.Get(tc.offsets[2]) == (10U * slots + 6U));
    }

    // 3. Verify sharded rep election across all node-1 contributors (K=4, myIdx=0..3).
    GradientTiles rep9{}, rep9s5{}, rep11{}, rep14{};
    initRank(rep9, 9, true, rpn, false);
    initRank(rep9s5, 9, true, rpn, false);
    initRank(rep11, 11, true, rpn, false);
    initRank(rep14, 14, true, rpn, false);
    PreReducePlan plan9{}, plan9s5{}, plan11{}, plan14{};
    rep9.CollectPreReduce(plan9);
    rep9s5.CollectPreReduce(plan9s5);
    rep11.CollectPreReduce(plan11);
    rep14.CollectPreReduce(plan14);
    assert(plan9.count == 2U && plan9.pending && plan9.nextMatrix == 1U);
    assert(plan9.groups[0].repSlot == 4U && plan9.groups[0].owner == 0U && plan9.groups[0].myIdx == 0U);
    assert(plan9.groups[0].sibEnd - plan9.groups[0].sibBegin == 4U);
    assert(plan9.groups[1].repSlot == 5U && plan9.groups[1].owner == 0U && plan9.groups[1].myIdx == 1U);
    assert(plan11.count == 1U && plan11.groups[0].repSlot == 5U && plan11.groups[0].myIdx == 2U);
    assert(plan14.count == 1U && plan14.groups[0].repSlot == 4U && plan14.groups[0].myIdx == 3U);
    assert(plan9.sibs[plan9.groups[0].sibBegin + 0U] == 9U * slots + 4U);
    assert(plan9.sibs[plan9.groups[0].sibBegin + 1U] == 9U * slots + 5U);
    assert(plan9.sibs[plan9.groups[0].sibBegin + 2U] == 11U * slots + 5U);
    assert(plan9.sibs[plan9.groups[0].sibBegin + 3U] == 14U * slots + 4U);
    for (uint32_t r : {3U, 10U, 12U}) {
        GradientTiles nonRep{};
        initRank(nonRep, r, true, rpn, false);
        PreReducePlan np{};
        nonRep.CollectPreReduce(np);
        assert(np.count == 0U && !np.pending);
    }

    // 4. End-to-end sharded DrainPreReduce(wait=false) with out-of-order readiness,
    //    strict dW2-before-dW1 ordering, idempotency, TileReady flag checks,
    //    and exact FP32 parity (including non-associative values).
    const auto fillPartial = [&](uint32_t p, uint32_t s, uint32_t m, float v) {
        auto* dst = reinterpret_cast<float*>(owner.Partial(p, s, m));
        const uint32_t elems = m ? planeElems : 2U * planeElems;
        std::fill_n(dst, elems, v);
    };
    // Node-1 contributors for expert 1 (non-associative FP32 order check):
    // (9,4) = 16777216.0, (9,5) = -16777216.0, (11,5) = 2.0, (14,4) = 3.0.
    // Flat node-1 sum = (((16777216 - 16777216) + 2) + 3) = 5.0.
    for (uint32_t m : {0U, 1U}) {
        fillPartial(3, 4, m, 10.0f);
        fillPartial(9, 4, m, 16777216.0f);
        fillPartial(9, 5, m, -16777216.0f);
        fillPartial(11, 5, m, 2.0f);
        fillPartial(14, 4, m, 3.0f);
        fillPartial(10, 6, m, 7.0f);
    }
    // Mark all dW1 flags raw-ready immediately; on dW2 mark tile 0 ready and withhold (14,4) tile 1.
    for (uint64_t t = 0; t < owner.tileCount[0]; ++t) {
        owner.Flags(0, 1, 0)[t * kEpochLineWords] = ep;
        owner.Flags(3, 4, 0)[t * kEpochLineWords] = ep;
        owner.Flags(9, 4, 0)[t * kEpochLineWords] = ep;
        owner.Flags(9, 5, 0)[t * kEpochLineWords] = ep;
        owner.Flags(11, 5, 0)[t * kEpochLineWords] = ep;
        owner.Flags(14, 4, 0)[t * kEpochLineWords] = ep;
    }
    owner.Flags(3, 4, 1)[0] = ep;
    owner.Flags(3, 4, 1)[kEpochLineWords] = ep;
    owner.Flags(0, 1, 1)[0] = ep;
    owner.Flags(0, 1, 1)[kEpochLineWords] = ep;
    owner.Flags(9, 4, 1)[0] = ep;
    owner.Flags(9, 5, 1)[0] = ep;
    owner.Flags(11, 5, 1)[0] = ep;
    owner.Flags(14, 4, 1)[0] = ep;
    owner.Flags(9, 4, 1)[kEpochLineWords] = ep;
    owner.Flags(9, 5, 1)[kEpochLineWords] = ep;
    owner.Flags(11, 5, 1)[kEpochLineWords] = ep;
    // (14, 4) tile 1 NOT yet ready.
    owner.Flags(10, 6, 1)[0] = ep | kPreReducedFlag;  // Wrong tag for untagged single replica.

    GradientTiles::Contributors ownerTable{};
    ownerTable.ids.Init(owner.regions[0], layout, 1);
    owner.Collect(ownerTable);
    assert(!owner.TileReady(ownerTable, 2, false, 1, 0, ep));  // Must reject kPreReducedFlag on untagged entry.
    owner.Flags(10, 6, 1)[0] = ep;
    assert(owner.TileReady(ownerTable, 2, false, 1, 0, ep));   // Accepts raw epoch on untagged entry.

    // Before pre-reduce runs, owner must reject raw epoch on tagged sharded group.
    assert(!owner.TileReady(ownerTable, 1, true, 1, 0, ep));

    // First nonblocking poll with maxTiles=1: rank 9 reduces dW2 tile 0 (myIdx=0) while tile 1 (myIdx=1) stays pending!
    events.clear();
    assert(!rep9.DrainPreReduce(plan9, 0U, 1U, false, 1U));
    assert(std::find(events.begin(), events.end(), HardEvent::S_MTE2) != events.end());
    assert(plan9.pending && plan9.nextMatrix == 1U);
    assert(owner.Flags(9, 4, 1)[0] == (ep | kPreReducedFlag));
    assert(owner.Flags(9, 5, 1)[kEpochLineWords] == ep);
    for (uint64_t t = 0; t < owner.tileCount[0]; ++t) {
        assert(owner.Flags(9, 4, 0)[t * kEpochLineWords] == ep);  // dW1 untouched while dW2 incomplete!
    }
    assert(owner.TileReady(ownerTable, 1, true, 1, 0, ep));
    assert(!owner.TileReady(ownerTable, 1, true, 1, 1, ep));

    // Re-calling DrainPreReduce(wait=false) must be idempotent (tile 0 still 5.0, not double-added).
    assert(!rep9.DrainPreReduce(plan9, 0U, 1U, false));
    auto* repW2 = reinterpret_cast<const float*>(owner.Partial(9, 4, 1));
    for (uint32_t i = 0; i < tileElems; ++i) assert(repW2[i] == 5.0f);

    // Release (14,4) tile 1 -> all 4 siblings drain their disjoint tile % 4 shards for dW2 then dW1.
    owner.Flags(14, 4, 1)[kEpochLineWords] = ep;
    assert(rep9.DrainPreReduce(plan9, 0U, 1U, false));
    assert(rep9s5.DrainPreReduce(plan9s5, 0U, 1U, false));
    assert(rep11.DrainPreReduce(plan11, 0U, 1U, false));
    assert(rep14.DrainPreReduce(plan14, 0U, 1U, false));
    assert(!plan9.pending && !plan9s5.pending && !plan11.pending && !plan14.pending);
    for (uint64_t t = 0; t < owner.tileCount[1]; ++t) {
        assert(owner.TileReady(ownerTable, 1, true, 1, t, ep));
    }
    for (uint64_t t = 0; t < owner.tileCount[0]; ++t) {
        assert(owner.TileReady(ownerTable, 1, true, 0, t, ep));
    }
    for (uint32_t i = 0; i < tileElems; ++i) assert(repW2[i] == 5.0f);
    auto* rep9s5W2 = reinterpret_cast<const float*>(owner.Partial(9, 5, 1));
    for (uint32_t i = tileElems; i < 2U * tileElems; ++i) assert(rep9s5W2[i] == 5.0f);

    // Run owner SumTile on dW2 tile 0 & tile 1 and verify exact FP32 parity against flat sum.
    std::vector<float> outW2(planeElems, 1.5f);
    owner.SumTile(ownerTable, 1, true, 1, reinterpret_cast<GM_ADDR>(outW2.data()), 0, 0, h);
    owner.SumTile(ownerTable, 1, true, 1, reinterpret_cast<GM_ADDR>(outW2.data()), kGradTileM, 0, h);
    // Expected: (1.5 + 10.0) + 5.0 = 16.5.
    for (float v : outW2) assert(v == 16.5f);

    // 5. Verify > kMaxNodeSibs (9) active replicas in one remote node agree between Collect and CollectPreReduce:
    //    both must fall back to untagged raw contributors (zero kPreReducedBit mismatch).
    {
        std::vector<int32_t> bigMap(world * slots, -1);
        for (uint32_t p = 8U; p < 16U; ++p) {
            bigMap[p * slots + 4U] = 0;
            owner.Active(p)[4U] = 1U;
        }
        bigMap[8U * slots + 5U] = 0;  // 9th replica on node 1.
        owner.Active(8U)[5U] = 1U;
        GradientTiles owBig{};
        owBig.Init(reinterpret_cast<GM_ADDR>(bigMap.data()), 0, home, windows, 0, world, slots,
                   h, f, true, true, false, false, false);
        owBig.preReduceNodeRanks = rpn;
        GradientTiles::Contributors tcBig{};
        tcBig.ids.Init(owBig.regions[0], layout, 0);
        owBig.Collect(tcBig);
        assert(tcBig.offsets[1] == 9U);
        assert(tcBig.shardGroupCount == 0U);
        for (uint32_t i = 0; i < 9U; ++i) assert(!(tcBig.ids.Get(i) & kPreReducedBit));

        GradientTiles sibBig{};
        sibBig.Init(reinterpret_cast<GM_ADDR>(bigMap.data()), 0, home, windows, 8U, world, slots,
                    h, f, true, true, false, false, false);
        sibBig.preReduceNodeRanks = rpn;
        PreReducePlan pBig{};
        sibBig.CollectPreReduce(pBig);
        assert(pBig.count == 0U && !pBig.pending);
    }
}

void checkBatch4ScheduleAndIsolation()
{
    using namespace MegaMoeBalance;
    using namespace MegaMoeTrainW8A8;
    // 1. Verify TwoLevel*Flag lines in inboxReadyOffset are strictly disjoint from gt.Flags and workerListsOffset.
    struct FlagShape { uint32_t world, home, h, f; };
    for (const auto& s : {FlagShape{64U, 6U, 7168U, 3584U}, FlagShape{64U, 4U, 6144U, 2048U},
                          FlagShape{16U, 8U, 6144U, 2048U}}) {
        const uint32_t copies = s.home;
        const WindowLayout layout = WindowLayout::W8A8(s.world, s.h, s.f, s.home, copies);
        const uint64_t flagsEnd = layout.tileReadyOffset +
            uint64_t(s.home + copies) * 64ULL * (GradientTilesPerPlane(2 * s.f, s.h) + GradientTilesPerPlane(s.h, s.f));
        assert(layout.inboxReadyOffset >= flagsEnd);
        const uint64_t maxFlagByte = layout.inboxReadyOffset +
            uint64_t(copies - 1U) * 2ULL * kMaxVectorCores * 64ULL + 49ULL * 64ULL;
        assert(maxFlagByte <= layout.workerListsOffset);
    }

    // 2. Verify ReadyRun extended FP32 run cap (allowLongRun=false -> 16, true -> 30)
    //    for both unweighted (stride-32) and weighted (56-way UDMA) queues.
    {
        constexpr uint32_t world = 16U, home = 4U, slots = 8U;
        constexpr uint32_t hRun = 8192U, fRun = 2048U;
        const WindowLayout layout = WindowLayout::W8A8(world, hRun, fRun, home, home);
        std::vector<uint8_t> ctrl(layout.controlBytes, 0U);
        std::vector<int32_t> map(world * slots, -1);
        map[slots + home] = 0;
        GM_ADDR windows[world]{};
        for (uint32_t p = 0; p < world; ++p) windows[p] = ctrl.data();
        GradientTiles t{};
        t.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows, 0, world, slots, hRun, fRun, true, true, false);
        assert(t.tileCount[0] == 1024U);
        t.Active(1)[home] = 1U;
        GradientTiles::Contributors tb{};
        tb.ids.Init(t.regions[0], layout, 0);
        t.Collect(tb);

        for (uint64_t pos = 0; pos < 36U; ++pos) {
            t.Flags(1, home, 0)[(pos * 32ULL) * kEpochLineWords] = AscendC::epochValue;
        }
        GradientTiles::OwnerQueue qUnweighted{0U, 0U, hRun, 0U, t.tileCount[0], 0U, false, ctrl.data(), 0U, false};
        assert(t.ReadyRun(tb, qUnweighted, 0U, 32U, AscendC::epochValue, false) == 16U);
        assert(t.ReadyRun(tb, qUnweighted, 0U, 32U, AscendC::epochValue, true) == 30U);

        std::fill(ctrl.begin() + layout.tileReadyOffset, ctrl.begin() + layout.inboxReadyOffset, 0U);
        GradientTiles::OwnerQueue qWeighted{0U, 0U, hRun, 0U, 36U, 0U, false, ctrl.data(), 0U, true};
        for (uint64_t pos = 0; pos < 36U; ++pos) {
            t.Flags(1, home, 0)[t.QueueTile(qWeighted, pos) * kEpochLineWords] = AscendC::epochValue;
        }
        assert(t.ReadyRun(tb, qWeighted, 0U, 32U, AscendC::epochValue, false) == 16U);
        assert(t.ReadyRun(tb, qWeighted, 0U, 32U, AscendC::epochValue, true) == 30U);
    }

    // 3. Verify IsSameNode semantics for simulated multi-node (EP=8 with LOCAL_WORLD_SIZE=2/4) & rpn<=1.
    const auto isSameNode = [](uint32_t rpn, uint32_t rank, uint32_t peer) {
        return rpn > 1U && (rank / rpn) == (peer / rpn);
    };
    assert(!isSameNode(1U, 0U, 0U));
    assert(isSameNode(2U, 0U, 1U) && !isSameNode(2U, 0U, 2U));
    assert(isSameNode(4U, 3U, 2U) && !isSameNode(4U, 3U, 4U));
    assert(isSameNode(8U, 8U, 15U) && !isSameNode(8U, 7U, 8U));

    // 4. Verify UsesReplayRowReady threshold (> 32,768 rows at 64 VCores), Track C helpers,
    //    and Case 1 EP=16 FitsReadyQueue(32, 48, 7168, 3584) == false (disables readyGrad & two-level weight pull).
    constexpr uint32_t vcores = 64U;
    assert((32768U + 255U) / 256U <= 2U * vcores);
    assert((32769U + 255U) / 256U > 2U * vcores);
    assert(DxRemainderStart(5U, 32U, 192U) == 5U);
    assert(DxRemainderStart(5U, 32U, 10U) == 27U);
    assert(ShouldShareDw1(32U, 24U, 7U, 2U * 392U, 4096U));
    assert(!FitsReadyQueue(32U, 48U, 7168U, 3584U));
}

void checkTsRsg()
{
    using namespace MegaMoeBalance;
    using namespace AscendC;

    // 1. P = 2 (< 3) must fall back to intra-node pre-reduce / raw (zero TS-RSG).
    {
        constexpr uint32_t world = 32U, rpn = 8U, home = 4U, slots = 8U, h = 256U, f = 256U;
        const WindowLayout layout = WindowLayout::W8A8(world, h, f, home, slots - home);
        std::vector<uint8_t> ctrl(layout.controlBytes, 0U);
        std::vector<int32_t> map(world * slots, -1);
        map[8U * slots + 4U] = 0;
        map[9U * slots + 5U] = 0;
        map[16U * slots + 4U] = 0;
        GM_ADDR windows[world]{};
        for (uint32_t p = 0; p < world; ++p) windows[p] = ctrl.data();
        GradientTiles gt{};
        gt.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows, 0U, world, slots, h, f,
                true, true, false, false, false);
        gt.preReduceNodeRanks = rpn;
        gt.tsRsgEnabled = true;
        assert(gt.TsRsgActive());
        gt.Active(8U)[4U] = 1U;
        gt.Active(9U)[5U] = 1U;
        gt.Active(16U)[4U] = 1U;
        GradientTiles::Contributors tb{};
        tb.ids.Init(gt.regions[0], layout, 0U);
        gt.Collect(tb);
        assert(tb.tsRsgGroupCount == 0U);
        assert(tb.offsets[1] == 2U);
        assert(tb.ids.Get(0U) == (0U | kPreReducedBit));
        assert(tb.ids.Get(1U) == (16U * slots + 4U));

        GradientTiles a8{};
        a8.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows, 8U, world, slots, h, f,
                true, true, false, false, false);
        a8.preReduceNodeRanks = rpn;
        a8.tsRsgEnabled = true;
        TsRsgPlan tp8{};
        a8.CollectTsRsg(tp8);
        assert(tp8.collected && !tp8.pending && tp8.count == 0U);
    }

    // 2. P = 3 mixed K_n = {2, 1, 3} with incremental maxTiles=1 DrainTsRsg, strict m=1->m=0 order,
    //    kTsRsgFlag vs kPreReducedFlag isolation, PreReduce re-entry safety, and Owner SumUdmaRun.
    {
        constexpr uint32_t world = 32U, rpn = 8U, home = 4U, slots = 8U, h = 512U, f = 256U;
        const WindowLayout layout = WindowLayout::W8A8(world, h, f, home, slots - home);
        const uint32_t words = static_cast<uint32_t>(layout.totalBytes / sizeof(float));
        const uint32_t tileElems = kGradTileM * kGradTileN;
        std::vector<std::vector<float>> wins(world);
        GM_ADDR windows[world]{};
        for (uint32_t p = 0; p < world; ++p) {
            wins[p].assign(words, 0.0f);
            windows[p] = reinterpret_cast<GM_ADDR>(wins[p].data());
        }
        std::vector<int32_t> map(world * slots, -1);
        // Expert 1 (owner = 0): node 1 {(8,4),(9,5)}, node 2 {(16,6)}, node 3 {(24,4),(25,5),(26,7)}
        map[8U * slots + 4U] = 1;
        map[9U * slots + 5U] = 1;
        map[16U * slots + 6U] = 1;
        map[24U * slots + 4U] = 1;
        map[25U * slots + 5U] = 1;
        map[26U * slots + 7U] = 1;

        const uint64_t ep = AscendC::epochValue;
        const auto makeTiles = [&](uint32_t r) {
            GradientTiles g{};
            g.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows, r, world, slots, h, f,
                   true, true, false, false, false);
            g.preReduceNodeRanks = rpn;
            g.tsRsgEnabled = true;
            return g;
        };
        GradientTiles owner = makeTiles(0U);
        owner.Active(0U)[1U] = 1U;
        owner.Active(8U)[4U] = 1U;
        owner.Active(9U)[5U] = 1U;
        owner.Active(16U)[6U] = 1U;
        owner.Active(24U)[4U] = 1U;
        owner.Active(25U)[5U] = 1U;
        owner.Active(26U)[7U] = 1U;
        WriteGmByPassDCache(reinterpret_cast<uint64_t*>(owner.regions[0] + layout.epochOffset), ep);
        for (uint32_t r : {8U, 9U, 16U, 24U, 25U, 26U}) {
            WriteGmByPassDCache(reinterpret_cast<uint64_t*>(windows[r] + layout.epochOffset), ep);
        }

        // Fill non-associative FP32 values for all m=1 (4 tiles) and m=0 (8 tiles).
        auto fillTile = [&](uint32_t r, uint32_t s, uint32_t m, uint64_t tile, float val) {
            const uint32_t cols = owner.OutputCols(m);
            const uint32_t nc = cols / kGradTileN;
            const uint64_t halfRow = tile / nc;
            const uint64_t block = (halfRow / 2U) * nc + tile % nc;
            const uint64_t off = (2ULL * block + (halfRow & 1U)) * tileElems;
            auto* dst = reinterpret_cast<float*>(owner.Partial(r, s, m)) + off;
            std::fill_n(dst, tileElems, val);
            owner.Flags(r, s, m)[tile * kEpochLineWords] = ep;
        };
        for (uint32_t m : {0U, 1U}) {
            for (uint64_t t = 0; t < owner.tileCount[m]; ++t) {
                fillTile(8U, 4U, m, t, 16777216.0f);
                fillTile(9U, 5U, m, t, -16777216.0f);
                fillTile(16U, 6U, m, t, 2.0f + float(t));
                fillTile(24U, 4U, m, t, 10.0f);
                fillTile(25U, 5U, m, t, 20.0f);
                fillTile(26U, 7U, m, t, 30.0f + float(m));
            }
        }

        GradientTiles::Contributors ot{};
        ot.ids.Init(owner.regions[0], layout, 0U);
        owner.Collect(ot);
        assert(ot.offsets[1] == 0U && ot.offsets[2] == 1U && ot.tsRsgGroupCount == 1U);
        assert(ot.ids.Get(0U) == (0U | kTsRsgBit));
        uint64_t fb = 0ULL;
        assert(owner.ResolveContributor(ot, 0U, 0ULL, fb) == 8U * slots + 4U && fb == kTsRsgFlag);
        assert(owner.ResolveContributor(ot, 0U, 1ULL, fb) == 16U * slots + 6U && fb == kTsRsgFlag);
        assert(owner.ResolveContributor(ot, 0U, 2ULL, fb) == 24U * slots + 4U && fb == kTsRsgFlag);
        assert(owner.ResolveContributor(ot, 0U, 3ULL, fb) == 9U * slots + 5U && fb == kTsRsgFlag);

        GradientTiles gt8 = makeTiles(8U), gt9 = makeTiles(9U), gt16 = makeTiles(16U);
        GradientTiles gt24 = makeTiles(24U), gt25 = makeTiles(25U), gt26 = makeTiles(26U);
        PreReducePlan pr8{}, pr9{}, pr16{}, pr24{}, pr25{}, pr26{};
        gt8.CollectPreReduce(pr8); gt9.CollectPreReduce(pr9); gt16.CollectPreReduce(pr16);
        gt24.CollectPreReduce(pr24); gt25.CollectPreReduce(pr25); gt26.CollectPreReduce(pr26);
        assert(pr8.pending && pr9.pending && !pr16.pending && pr24.pending && pr25.pending && pr26.pending);

        TsRsgPlan ts8{}, ts9{}, ts16{}, ts24{}, ts25{}, ts26{};
        gt8.CollectTsRsg(ts8); gt9.CollectTsRsg(ts9); gt16.CollectTsRsg(ts16);
        gt24.CollectTsRsg(ts24); gt25.CollectTsRsg(ts25); gt26.CollectTsRsg(ts26);
        assert(ts8.pending && ts9.pending && ts16.pending && ts24.pending && ts25.pending && ts26.pending);
        assert(ts8.groups[0].myNodeIdx == 0U && ts8.groups[0].subAnchorIdx == 0U && ts8.groups[0].subAnchorCount == 2U);
        assert(ts9.groups[0].myNodeIdx == 0U && ts9.groups[0].subAnchorIdx == 1U && ts9.groups[0].subAnchorCount == 2U);
        assert(ts16.groups[0].myNodeIdx == 1U && ts16.groups[0].subAnchorIdx == 0U && ts16.groups[0].subAnchorCount == 1U);
        assert(ts24.groups[0].myNodeIdx == 2U && ts24.groups[0].subAnchorIdx == 0U && ts24.groups[0].subAnchorCount == 3U);
        assert(ts25.groups[0].myNodeIdx == 2U && ts25.groups[0].subAnchorIdx == 1U && ts25.groups[0].subAnchorCount == 3U);
        assert(ts26.groups[0].myNodeIdx == 2U && ts26.groups[0].subAnchorIdx == 2U && ts26.groups[0].subAnchorCount == 3U);

        // Drain intra-node pre-reduce for all 3-node siblings first.
        assert(gt8.DrainPreReduce(pr8, 0U, 1U, false));
        assert(gt9.DrainPreReduce(pr9, 0U, 1U, false));
        assert(gt24.DrainPreReduce(pr24, 0U, 1U, false));
        assert(gt25.DrainPreReduce(pr25, 0U, 1U, false));
        assert(gt26.DrainPreReduce(pr26, 0U, 1U, false));

        // Tile 0 on owner must still reject kPreReducedFlag and raw epoch on TS-RSG entry!
        assert(!owner.TileReady(ot, 1U, false, 1U, 0ULL, ep));

        // Incremental DrainTsRsg(wait=false, maxTiles=1) on anchor A_{0,0} (rank 8): finishes m=1 tile 0
        // (ts8's sole m=1 tile since tile 3 belongs to rank 9) and advances cleanly to m=0.
        assert(!gt8.DrainTsRsg(ts8, 0U, 1U, false, 1U));
        assert(ts8.pending && ts8.nextMatrix == 0U && ts8.nextTile == 0U);
        assert(owner.Flags(8U, 4U, 1U)[0] == (ep | kTsRsgFlag));
        assert(owner.Flags(8U, 4U, 1U)[3U * kEpochLineWords] == ep);
        assert(owner.Flags(9U, 5U, 1U)[3U * kEpochLineWords] == (ep | kPreReducedFlag));
        for (uint64_t t = 0; t < owner.tileCount[0]; ++t) {
            assert(owner.Flags(8U, 4U, 0U)[t * kEpochLineWords] != (ep | kTsRsgFlag));
        }
        assert(owner.TileReady(ot, 1U, false, 1U, 0ULL, ep));
        assert(!owner.TileReady(ot, 1U, false, 1U, 3ULL, ep));

        // Re-running DrainPreReduce after TS-RSG promoted tile 0 must NOT clobber kTsRsgFlag!
        pr8.pending = true; pr8.nextMatrix = 1U; pr8.nextGroup = 0U; pr8.nextTile = 0U;
        assert(gt8.DrainPreReduce(pr8, 0U, 1U, false));
        assert(owner.Flags(8U, 4U, 1U)[0] == (ep | kTsRsgFlag));

        // Complete TS-RSG across all 3 nodes' sub-anchors.
        assert(gt8.DrainTsRsg(ts8, 0U, 1U, false));
        assert(gt9.DrainTsRsg(ts9, 0U, 1U, false));
        assert(gt16.DrainTsRsg(ts16, 0U, 1U, false));
        assert(gt24.DrainTsRsg(ts24, 0U, 1U, false));
        assert(gt25.DrainTsRsg(ts25, 0U, 1U, false));
        assert(gt26.DrainTsRsg(ts26, 0U, 1U, false));
        for (uint64_t t = 0; t < owner.tileCount[1]; ++t) {
            assert(owner.TileReady(ot, 1U, false, 1U, t, ep));
        }
        for (uint64_t t = 0; t < owner.tileCount[0]; ++t) {
            assert(owner.TileReady(ot, 1U, false, 0U, t, ep));
        }

        // Verify Owner SumUdmaRun (1 remote pull per tile, rotating anchors A_{tile % 3, (tile/3)%K}) & exact FP32 sum.
        constexpr uint32_t scratchWords = tileElems * 8U * 24U;
        std::vector<float> ownerScratch(scratchWords, 0.0f);
        qps.qp_num = 56U;
        expectedQp = 32;
        worker = 0;
        owner.BindUdma(reinterpret_cast<GM_ADDR>(ownerScratch.data()), 0U, 32U, 24U);
        symmetricBase = owner.regions[0];
        for (uint32_t r : {8U, 9U, 16U, 24U, 25U, 26U}) peerBases[r] = owner.regions[r];
        std::vector<float> outW2(h * f, 1.5f);
        GradientTiles::OwnerQueue q{1U, 1U, f, 0ULL, 4ULL, 0U, true, reinterpret_cast<GM_ADDR>(outW2.data()), 0U, false};
        owner.SumUdmaRun(ot, q, 0ULL, 1ULL, 4U, nullptr);
        for (uint32_t r : {8U, 9U, 16U, 24U, 25U, 26U}) assert(!queuedDst[r]);
        // Expected on each tile t of m=1:
        //   node1 = 16777216.0f + (-16777216.0f) = 0.0f
        //   node2 = 2.0f + float(t)
        //   node3 = (10.0f + 20.0f) + 31.0f = 61.0f
        //   owner = 1.5f + ((0.0f + (2.0f + t)) + 61.0f) = 64.5f + t
        for (uint32_t r = 0; r < h; ++r) {
            for (uint32_t c = 0; c < f; ++c) {
                const uint64_t t = (r / kGradTileM) * (f / kGradTileN) + (c / kGradTileN);
                assert(outW2[uint64_t(r) * f + c] == 64.5f + float(t));
            }
        }
        for (uint32_t r : {8U, 9U, 16U, 24U, 25U, 26U}) peerBases[r] = nullptr;
        symmetricBase = nullptr;
        expectedQp = -1;
        qps.qp_num = 33U;
    }

    // 3. P = 7 (EP=64 single-pass UDMA scratch) and P = 15 (EP=128 wave-pipelined UDMA scratch + spill slot 6).
    for (uint32_t P : {7U, 15U}) {
        constexpr uint32_t rpn = 8U, home = 2U, slots = 4U, h = 2048U, f = 256U;
        const uint32_t world = (P + 1U) * rpn;
        const WindowLayout layout = WindowLayout::W8A8(world, h, f, home, slots - home);
        const uint32_t words = static_cast<uint32_t>(layout.totalBytes / sizeof(float));
        const uint32_t tileElems = kGradTileM * kGradTileN;
        std::vector<float> dummyWin(words, 0.0f);
        std::vector<std::vector<float>> activeWins(P + 1U);
        std::vector<GM_ADDR> windows(world);
        for (uint32_t p = 0; p < world; ++p) windows[p] = reinterpret_cast<GM_ADDR>(dummyWin.data());
        activeWins[0].assign(words, 0.0f);
        windows[0] = reinterpret_cast<GM_ADDR>(activeWins[0].data());
        for (uint32_t q = 0; q < P; ++q) {
            activeWins[q + 1U].assign(words, 0.0f);
            windows[(q + 1U) * rpn] = reinterpret_cast<GM_ADDR>(activeWins[q + 1U].data());
        }
        std::vector<int32_t> map(world * slots, -1);
        for (uint32_t q = 0; q < P; ++q) {
            const uint32_t anchor = (q + 1U) * rpn;
            map[anchor * slots + 2U] = 0;
        }
        const uint64_t ep = AscendC::epochValue;
        WriteGmByPassDCache(reinterpret_cast<uint64_t*>(windows[0] + layout.epochOffset), ep);
        for (uint32_t q = 0; q < P; ++q) {
            const uint32_t anchor = (q + 1U) * rpn;
            WriteGmByPassDCache(reinterpret_cast<uint64_t*>(windows[anchor] + layout.epochOffset), ep);
        }
        // Populate activeWins for P anchors + 1 intra-node sibling on q=0 (rank rpn + 1U) to reach totalContribs = P + 2.
        std::vector<float> sib0Win(words, 0.0f);
        windows[rpn + 1U] = reinterpret_cast<GM_ADDR>(sib0Win.data());
        WriteGmByPassDCache(reinterpret_cast<uint64_t*>(windows[rpn + 1U] + layout.epochOffset), ep);
        GradientTiles owner{};
        owner.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), 0U, world, slots, h, f,
                   true, true, false, false, false);
        owner.preReduceNodeRanks = rpn;
        owner.tsRsgEnabled = true;
        for (uint32_t q = 0; q < P; ++q) owner.Active((q + 1U) * rpn)[2U] = 1U;
        assert(owner.tileCount[1] == 16U);

        // v17 low-fan-in regression: P anchors with totalContribs == P < P + 2 must skip TS-RSG.
        {
            GradientTiles::Contributors otLow{};
            otLow.ids.Init(owner.regions[0], layout, 0U);
            owner.Collect(otLow);
            assert(otLow.tsRsgGroupCount == 0U && otLow.offsets[1] == P);
            GradientTiles agLow{};
            agLow.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), rpn, world, slots, h, f,
                       true, true, false, false, false);
            agLow.preReduceNodeRanks = rpn;
            agLow.tsRsgEnabled = true;
            TsRsgPlan tpLow{};
            agLow.CollectTsRsg(tpLow);
            assert(tpLow.collected && !tpLow.pending && tpLow.count == 0U);
        }

        // Enable local home on owner (0, 0) + intra-node sibling (rpn + 1, 2) -> totalContribs = P + 2.
        owner.Active(0U)[0U] = 1U;
        map[(rpn + 1U) * slots + 2U] = 0;
        owner.Active(rpn + 1U)[2U] = 1U;

        // Populate all 16 m=1 tiles and 32 m=0 tiles with non-associative floats.
        // sib0Win (rpn + 1U) stays 0.0f with epoch ep so PreReduce preserves val + 0.0f == val.
        float expectedTs = 0.0f;
        for (uint32_t q = 0; q < P; ++q) {
            const float val = (q == 0U) ? 16777216.0f : (q == 1U) ? -16777216.0f : (float(q) + 0.25f);
            expectedTs += val;
            const uint32_t anchor = (q + 1U) * rpn;
            for (uint32_t m : {0U, 1U}) {
                const uint32_t nc = owner.OutputCols(m) / kGradTileN;
                for (uint64_t t = 0; t < owner.tileCount[m]; ++t) {
                    const uint64_t halfRow = t / nc;
                    const uint64_t block = (halfRow / 2U) * nc + t % nc;
                    const uint64_t off = (2ULL * block + (halfRow & 1U)) * tileElems;
                    auto* dst = reinterpret_cast<float*>(owner.Partial(anchor, 2U, m)) + off;
                    std::fill_n(dst, tileElems, val);
                    owner.Flags(anchor, 2U, m)[t * kEpochLineWords] = ep;
                    if (q == 0U) owner.Flags(rpn + 1U, 2U, m)[t * kEpochLineWords] = ep;
                }
            }
        }
        for (uint32_t r : {rpn, rpn + 1U}) {
            GradientTiles pg{};
            pg.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), r, world, slots, h, f,
                    true, true, false, false, false);
            pg.preReduceNodeRanks = rpn;
            pg.tsRsgEnabled = true;
            PreReducePlan pp{};
            pg.CollectPreReduce(pp);
            assert(pp.pending && pp.count == 1U);
            for (uint32_t w = 0U; w < 32U; ++w) {
                PreReducePlan cur = pp;
                assert(pg.DrainPreReduce(cur, w, 32U, true));
            }
        }

        // Run DrainTsRsg with BindUdma + aclshmemx_udma_qp_get_nbi on EVERY anchor q in [0, P)
        // across all 24 UDMA workers (workers=32, laneLimit=24), exercising middle wave testQ=P/2!
        qps.qp_num = 56U;
        std::vector<float> anchorScratch(tileElems * 8U * 24U, 0.0f);
        for (uint32_t q = 0; q < P; ++q) {
            const uint32_t subCount = (q == 0U) ? 2U : 1U;
            for (uint32_t subIdx = 0U; subIdx < subCount; ++subIdx) {
                const uint32_t ar = (q + 1U) * rpn + subIdx;
                symmetricBase = owner.regions[ar];
                for (uint32_t oq = 0; oq < P; ++oq) {
                    const uint32_t r = (oq + 1U) * rpn;
                    if (r != ar) peerBases[r] = owner.regions[r];
                }
                if (rpn + 1U != ar) peerBases[rpn + 1U] = owner.regions[rpn + 1U];
                for (uint32_t w = 0U; w < 24U; ++w) {
                    worker = static_cast<int>(w);
                    expectedQp = static_cast<int>(32U + w);
                    GradientTiles ag{};
                    ag.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), ar, world, slots, h, f,
                            true, true, false, false, false);
                    ag.preReduceNodeRanks = rpn;
                    ag.tsRsgEnabled = true;
                    assert(!ag.sharedHomes.Any());
                    ag.BindUdma(reinterpret_cast<GM_ADDR>(anchorScratch.data()), w, 32U, 24U, true);
                    assert(ag.tsRsgScratch != nullptr && ag.tsRsgQp == 32U + w &&
                           ag.udmaScratch == nullptr && ag.tsRsgScratchTiles == 8U && ag.tsRsgWorkers == 24U);
                    TsRsgPlan atp{};
                    ag.CollectTsRsg(atp);
                    assert(atp.pending && atp.count == 1U && atp.groups[0].myNodeIdx == q &&
                           atp.groups[0].nodeCount == P && atp.groups[0].subAnchorIdx == subIdx &&
                           atp.groups[0].subAnchorCount == subCount);
                    assert(ag.DrainTsRsg(atp, w, 32U, true));
                    for (uint32_t oq = 0; oq < P; ++oq) {
                        const uint32_t r = (oq + 1U) * rpn;
                        assert(!queuedDst[r]);
                    }
                    assert(!queuedDst[rpn + 1U]);
                }
                for (uint32_t oq = 0; oq < P; ++oq) peerBases[(oq + 1U) * rpn] = nullptr;
                peerBases[rpn + 1U] = nullptr;
                if (subIdx == 0U) {
                    assert(owner.Flags(ar, 2U, 1U)[uint64_t(q) * kEpochLineWords] == (ep | kTsRsgFlag));
                    assert(owner.Flags(ar, 2U, 0U)[uint64_t(q) * kEpochLineWords] == (ep | kTsRsgFlag));
                }
            }
        }

        // Verify Owner pulls all 16 m=1 tiles from A_{t % P} via SumUdmaRun & matches exact FP32 sum.
        GradientTiles::Contributors ot{};
        ot.ids.Init(owner.regions[0], layout, 0U);
        owner.Collect(ot);
        assert(ot.offsets[1] == 1U && ot.tsRsgGroupCount == 1U);
        for (uint64_t t = 0; t < 16U; ++t) {
            assert(owner.TileReady(ot, 0U, false, 1U, t, ep));
        }
        worker = 0;
        expectedQp = 32;
        owner.BindUdma(reinterpret_cast<GM_ADDR>(anchorScratch.data()), 0U, 32U, 24U, true);
        symmetricBase = owner.regions[0];
        for (uint32_t q = 0; q < P; ++q) peerBases[(q + 1U) * rpn] = owner.regions[(q + 1U) * rpn];
        peerBases[rpn + 1U] = owner.regions[rpn + 1U];
        std::vector<float> outW2(h * f, 4.0f);
        GradientTiles::OwnerQueue oq{0U, 1U, f, 0ULL, 16ULL, 0U, true, reinterpret_cast<GM_ADDR>(outW2.data()), 0U, false};
        owner.SumUdmaRun(ot, oq, 0ULL, 1ULL, 16U, nullptr);
        for (uint32_t q = 0; q < P; ++q) {
            const uint32_t ar = (q + 1U) * rpn;
            assert(!queuedDst[ar]);
            peerBases[ar] = nullptr;
        }
        assert(!queuedDst[rpn + 1U]);
        peerBases[rpn + 1U] = nullptr;
        for (float v : outW2) assert(v == 4.0f + expectedTs);
        symmetricBase = nullptr;
        expectedQp = -1;
        qps.qp_num = 33U;
    }

    // 4. Verify Collect() and CollectTsRsg() agree when ownerNode holds >= 9 (> kMaxNodeSibs)
    //    active guest replicas alongside P = 3 remote nodes (both must disable TS-RSG).
    {
        constexpr uint32_t world = 32U, rpn = 8U, home = 4U, slots = 8U, h = 256U, f = 256U;
        const WindowLayout layout = WindowLayout::W8A8(world, h, f, home, slots - home);
        std::vector<uint8_t> ctrl(layout.controlBytes, 0U);
        std::vector<int32_t> map(world * slots, -1);
        GM_ADDR windows[world]{};
        for (uint32_t p = 0; p < world; ++p) windows[p] = ctrl.data();

        // 9 active guest replicas of expert 0 on ownerNode (ranks 0..7 slot 4 + rank 0 slot 5)
        // plus 3 remote nodes (ranks 8, 16, 24 slot 4).
        for (uint32_t p = 0U; p < rpn; ++p) map[p * slots + 4U] = 0;
        map[0U * slots + 5U] = 0;
        map[8U * slots + 4U] = 0;
        map[16U * slots + 4U] = 0;
        map[24U * slots + 4U] = 0;

        GradientTiles gt{};
        gt.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows, 0U, world, slots, h, f,
                true, true, false, false, false);
        gt.preReduceNodeRanks = rpn;
        gt.tsRsgEnabled = true;
        assert(gt.TsRsgActive());
        for (uint32_t p = 0U; p < rpn; ++p) gt.Active(p)[4U] = 1U;
        gt.Active(0U)[5U] = 1U;
        gt.Active(8U)[4U] = 1U;
        gt.Active(16U)[4U] = 1U;
        gt.Active(24U)[4U] = 1U;

        GradientTiles::Contributors ot{};
        ot.ids.Init(gt.regions[0], layout, 0U);
        gt.Collect(ot);
        assert(ot.tsRsgGroupCount == 0U);
        for (uint32_t i = ot.offsets[0]; i < ot.offsets[1]; ++i) {
            assert(!(ot.ids.Get(i) & kTsRsgBit));
        }

        GradientTiles a8{};
        a8.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows, 8U, world, slots, h, f,
                true, true, false, false, false);
        a8.preReduceNodeRanks = rpn;
        a8.tsRsgEnabled = true;
        TsRsgPlan tp8{};
        a8.CollectTsRsg(tp8);
        assert(tp8.collected && !tp8.pending && tp8.count == 0U);

        // Verify TsRsgActive() respects home <= kMaxHomeExperts (32U).
        GradientTiles wide{};
        wide.home = kMaxHomeExperts + 1U;
        wide.slots = wide.home + 4U;
        wide.world = 32U;
        wide.preReduceNodeRanks = 8U;
        wide.fp32 = wide.packedPartials = wide.prefetchRemote = wide.tsRsgEnabled = true;
        assert(!wide.TsRsgActive());

        // Verify TwoLevelActive() and TsRsgActive() reject configurations that would
        // exceed PreReducePlan (kMaxPreReduceGroups=32) or TsRsgPlan (kMaxTsRsgSibs=1024).
        GradientTiles preOverflow{};
        preOverflow.home = 8U;
        preOverflow.slots = 44U;
        preOverflow.world = 64U;
        preOverflow.preReduceNodeRanks = 8U;
        preOverflow.fp32 = preOverflow.packedPartials = preOverflow.prefetchRemote = preOverflow.tsRsgEnabled = true;
        assert(!preOverflow.TwoLevelActive());
        assert(!preOverflow.TsRsgActive());

        GradientTiles tsSibOverflow{};
        tsSibOverflow.home = 3U;
        tsSibOverflow.slots = 35U;
        tsSibOverflow.world = 128U;
        tsSibOverflow.preReduceNodeRanks = 8U;
        tsSibOverflow.fp32 = tsSibOverflow.packedPartials = tsSibOverflow.prefetchRemote = tsSibOverflow.tsRsgEnabled = true;
        assert(tsSibOverflow.TwoLevelActive());
        assert(!tsSibOverflow.TsRsgActive());
    }
}

int main()
{
#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
    for (auto world : {2U, 4U}) {
        checkWideOwners<uint16_t>(world);
        checkWideOwners<float>(world);
    }
#endif
    using namespace MegaMoeBalance;
    using namespace AscendC;
    checkHomeSnapshot(false);
    checkHomeSnapshot(true);
    checkSnapshot(4, 6, 3);
    checkSnapshot(8, 32, 32);
    checkSnapshot(16, 16, 16);
    checkSnapshot(32, 7, 9);
    checkSnapshot(32, 8, 8);
    checkSnapshot(32, 32, 32);
    checkSnapshot(64, 6, 6);
    checkSnapshot(64, 7, 17); // 24 padded lanes, 10 peers per batch, short final batch.
    checkSnapshot(128, 3, 3);
    checkSnapshot(128, 1, 15);
    checkSnapshot(128, 8, 9, false);
    checkSnapshot(32, 8, 0, false);
#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
    checkSnapshot(4, 64, 64, false);
    checkSnapshot(2, 128, 128, false);
#endif
    checkSettings();
    checkFp32OutputLayout(false);
    checkFp32OutputLayout(true);
    checkOwnerGet(0);
    checkOwnerGet(1);
    checkEarlyOwnerGet();
    checkTwoLevelPreReduce();
    checkBatch4ScheduleAndIsolation();
    checkTsRsg();
    static_assert(sizeof(PreReducePlan) + sizeof(TsRsgPlan) <= 4500U,
                  "PreReducePlan + TsRsgPlan must stay compact to fit AIV 32 KiB stack");
    {
        // Verify BindAssistUdma (core-local token QP + disjoint scratch),
        // OwnerAssistCut(..., donateAllUnstarted=true), and SumUdmaMultiRun
        // with 3 contributors in exact contributor order.
        assert(OwnerAssistCut(0, 128, 0, 32, false) == 64);
        assert(OwnerAssistCut(0, 128, 0, 32, true) == 32);
        assert(OwnerAssistCut(0, 128, 0x5U, 32, true) == 96);
        constexpr uint32_t words = tileBytes / sizeof(float);
        constexpr uint32_t lanes = 56;
        std::vector<float> scratch(lanes * 8 * words);
        GradientTiles tiles{};
        tiles.home = 8; tiles.slots = 16; tiles.world = 32; tiles.ownerNodeRanks = 0;
        tiles.sharedHomes.Set(0);
        tiles.hidden = tiles.ffn = 256;
        tiles.fp32 = tiles.prefetchRemote = tiles.packedPartials = true;
        tiles.tileCount[1] = 2;
        qps.qp_num = 56;
        expectedQp = 11;
        tiles.BindAssistUdma(reinterpret_cast<GM_ADDR>(scratch.data()), 7, 32, 24, 11);
        assert(tiles.udmaQp == 11 &&
               tiles.udmaScratch == reinterpret_cast<GM_ADDR>(scratch.data()) + uint64_t(24 + 7) * 8 * tileBytes);
        std::vector<float> p1(2 * words, 16777216.f), p2(2 * words, -16777216.f), p3(2 * words, 1.f);
        std::vector<float> output(2 * words, 2.f);
        symmetricBase = tiles.regions[0] = reinterpret_cast<GM_ADDR>(output.data());
        peerBases[1] = tiles.regions[1] = reinterpret_cast<GM_ADDR>(p1.data());
        peerBases[2] = tiles.regions[2] = reinterpret_cast<GM_ADDR>(p2.data());
        peerBases[3] = tiles.regions[3] = reinterpret_cast<GM_ADDR>(p3.data());
        GradientTiles::Contributors table{};
        table.ids.Set(0, 1 * 16 + 8);
        table.ids.Set(1, 2 * 16 + 8);
        table.ids.Set(2, 3 * 16 + 8);
        table.offsets[1] = 3;
        GradientTiles::OwnerQueue q{0, 1, 256, 0, 2, 0, true, symmetricBase};
        tiles.SumUdmaMultiRun(table, q, 0, 1, 2, 0x7U, nullptr);
        assert(!queuedDst[1] && !queuedDst[2] && !queuedDst[3]);
        // Exact order: ((2.0 + 16777216.0) + (-16777216.0)) + 1.0 = 3.0 (vs 1.0 if reordered)
        for (float v : output) assert(v == 3.0f);
        // Verify multi-wave chunked UDMA GET across > kMaxStagedSources (4) contributors:
        // R = 6 (2 waves) and R = 9 (3 waves), including exact FP32 order,
        // local=true/false, firstMask==0 (wave 0 local-only, wave 1 cross-node),
        // and alreadyPosted=true early-GET retirement.
        for (uint32_t R : {6U, 9U}) {
            std::vector<std::vector<float>> peers(R);
            for (uint32_t r = 0; r < R; ++r) {
                // Non-associative values so any reordering or dropped wave changes the sum.
                const float val = (r == 0U) ? 16777216.f : (r == 1U) ? -16777216.f : float(r);
                peers[r].assign(2 * words, val);
                peerBases[r + 1U] = tiles.regions[r + 1U] = reinterpret_cast<GM_ADDR>(peers[r].data());
                table.ids.Set(r, (r + 1U) * 16 + 8);
            }
            table.offsets[1] = R;
            for (bool local : {true, false}) {
                const float initVal = local ? 5.f : 0.f;
                float expectedSum = initVal;
                for (uint32_t r = 0; r < R; ++r) {
                    const float val = (r == 0U) ? 16777216.f : (r == 1U) ? -16777216.f : float(r);
                    expectedSum += val;
                }
                std::fill(output.begin(), output.end(), 5.f);
                GradientTiles::OwnerQueue mq{0, 1, 256, 0, 2, 0, local, symmetricBase};
                tiles.SumUdmaMultiRun(table, mq, 0, 1, 2, 0xfU, nullptr, false);
                for (uint32_t r = 0; r < R; ++r) assert(!queuedDst[r + 1U]);
                for (float v : output) assert(v == expectedSum);

                // Also test alreadyPosted=true on tile 0 (early-GET retirement path).
                std::fill(output.begin(), output.end(), 5.f);
                tiles.PostOwnerSources(table, mq, 0, 0xfU, 0U, 0U);
                tiles.SumUdmaMultiRun(table, mq, 0, 1, 1, 0xfU, nullptr, true);
                for (uint32_t r = 0; r < R; ++r) assert(!queuedDst[r + 1U]);
                for (size_t i = 0; i < output.size(); ++i)
                    assert(output[i] == (i < words ? expectedSum : 5.f));
            }
            // Test wave 0 having zero UDMA-eligible peers (same-node on lane >= 8)
            // while wave 1+ are cross-node (must still pull wave 1+ via UDMA!).
            tiles.ownerNodeRanks = 8;
            tiles.ownerWorker = 10;  // >= localGetLanes (8): skips ranks 0..7
            std::fill(output.begin(), output.end(), 5.f);
            float expectedMixed = 5.f;
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t peerRank = (r < 4U) ? (r + 1U) : (8U + r - 3U);
                const float val = float(r + 1U);
                peers[r].assign(2 * words, val);
                peerBases[peerRank] = tiles.regions[peerRank] = reinterpret_cast<GM_ADDR>(peers[r].data());
                table.ids.Set(r, peerRank * 16 + 8);
                expectedMixed += val;
            }
            assert(tiles.OwnerWaveMask(table, 0, 0U) == 0U);
            assert(tiles.HasAnyOwnerSource(table, 0));
            assert(tiles.OwnerWaveMask(table, 0, 4U) != 0U);
            GradientTiles::OwnerQueue mq{0, 1, 256, 0, 2, 0, true, symmetricBase};
            tiles.SumUdmaMultiRun(table, mq, 0, 1, 2, 0U, nullptr, false);
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t peerRank = (r < 4U) ? (r + 1U) : (8U + r - 3U);
                assert(!queuedDst[peerRank]);
            }
            for (float v : output) assert(v == expectedMixed);
            tiles.ownerNodeRanks = 0;
            tiles.ownerWorker = 7;
            for (uint32_t p = 1; p < 16; ++p) peerBases[p] = tiles.regions[p] = nullptr;
        }
        expectedQp = -1;
        qps.qp_num = 33;
        // Verify 56-way weighted owner bijection over [0, T) for diverse tile counts.
        for (uint64_t T : {0ULL, 1ULL, 7ULL, 55ULL, 56ULL, 57ULL, 192ULL, 384ULL, 588ULL, 672ULL, 1344ULL}) {
            std::vector<uint32_t> seen(T, 0);
            uint64_t total = 0;
            for (uint32_t w = 0; w < 32U; ++w) {
                const uint64_t cnt = WeightedOwnerCount(w, T, 32U, 24U);
                total += cnt;
                for (uint64_t p = 0; p < cnt; ++p) {
                    const uint64_t t = WeightedOwnerTile(w, p, 32U, 24U);
                    assert(t < T);
                    ++seen[t];
                }
            }
            assert(total == T);
            for (uint32_t s : seen) assert(s == 1U);
        }
        // v5 check 1: OwnerDrain::handedOff persists across DrainReady(wait=false) -> DrainReady(wait=true).
        {
            std::vector<float> buf(words * 16, 0.0f), out(64 * words, 2.0f), p1(64 * words, 3.0f);
            GradientTiles tiles{};
            tiles.home = 1; tiles.slots = 2; tiles.world = 2;
            tiles.hidden = tiles.ffn = 256;
            tiles.sharedHomes.Set(0);
            tiles.fp32 = tiles.packedPartials = tiles.prefetchRemote = true;
            tiles.tileCount[1] = 64;
            tiles.regions[0] = reinterpret_cast<GM_ADDR>(buf.data());
            tiles.regions[1] = reinterpret_cast<GM_ADDR>(p1.data());
            GradientTiles::OwnerDrain hd{};
            hd.count = hd.pending = 1;
            hd.epoch = 42ULL;
            hd.table.offsets[1] = 1;
            hd.table.ids.Set(0, 1 * 2 + 1);
            hd.queues[0] = {0, 1, 256, 0, 64, 0, true, reinterpret_cast<GM_ADDR>(out.data()), 0, false};
            tiles.Flags(0, 0, 1)[0] = tiles.Flags(1, 1, 1)[0] = hd.epoch;  // tile 0 ready, tile 32 unready
            int32_t aiv1Arr = 1, aiv0Done = 0;
            std::vector<int32_t> mid(4, 0);
            GradientTiles::AdaptiveHandoff hoff{&aiv1Arr, &aiv0Done, mid.data(), 16, true, false, false};
            assert(!tiles.DrainReady<true>(hd, 32, false, nullptr, &hoff));
            assert(hd.handedOff && aiv0Done == AssistSum && hd.pending == 1);
            tiles.Flags(0, 0, 1)[32U * kEpochLineWords] = tiles.Flags(1, 1, 1)[32U * kEpochLineWords] = hd.epoch;
            // Subsequent DrainReady(wait=true) call must finish tile 32 and never overwrite AssistSum.
            assert(!tiles.DrainReady<true>(hd, 32, true, nullptr, &hoff));
            assert(hd.pending == 0 && hd.handedOff && aiv0Done == AssistSum);
        }
        // v5 check 2: BindUdma 32-worker TS-RSG + kTsRsgScratchTiles=12 double buffering + AIV1 parity assist.
        {
            constexpr uint32_t h = 256U, f = 16384U;  // 128 m=1 tiles -> worker 0 visits tile 0 (AIV0) and tile 72 (AIV1)
            constexpr uint32_t world = 32U, rpn = 8U, home = 1U, slots = 2U, P = 3U;
            const auto layout = WindowLayout::W8A8(world, h, f, home, slots - home);
            const uint32_t tileElems = 128U * 256U;
            const size_t winWords = layout.totalBytes / sizeof(float);
            std::vector<std::vector<float>> wins(world);
            std::vector<GM_ADDR> windows(world, nullptr);
            for (uint32_t r = 0; r < world; ++r) {
                if (r == 0U || r == 1U || r == 2U || r == 8U || r == 16U || r == 24U) {
                    wins[r].assign(winWords, 0.0f);
                    windows[r] = reinterpret_cast<GM_ADDR>(wins[r].data());
                }
            }
            std::vector<int32_t> map(world * slots, -1);
            for (uint32_t q = 0; q < P; ++q) map[(q + 1U) * rpn * slots + 1U] = 0;
            // v17 TS-RSG requires totalContribs >= 6 && >= pNodes + 2; keep ownerNode (1 local + 2 guests = 3)
            // < 8 so IncludeOwnerNodeForExpert(4, 6) stays false and remote nodes {8, 16, 24} remain 3-way TS-RSG.
            map[1U * slots + 1U] = 0;
            map[2U * slots + 1U] = 0;
            std::vector<float> scratch(GradientTiles::kOwnerScratchTotalTiles * tileElems, 0.0f);
            static_assert(GradientTiles::kOwnerWeightLanes == 32U);
            static_assert(GradientTiles::kOwnerScratchTotalTiles == 1024U);
            static_assert(GradientTiles::earlyGetLanes == 32U);
            assert(GradientTiles::TsRsgAssistLimit(32U, GradientTiles::kOwnerScratchTotalTiles, false) == 16U);
            assert(GradientTiles::TsRsgAssistLimit(32U, GradientTiles::kOwnerScratchTotalTiles, true, 32U) == 4U);
            assert(GradientTiles::TsRsgAssistLimit(32U, GradientTiles::kOwnerScratchTotalTiles, true, 24U) == 9U);
            assert(GradientTiles::TsRsgAssistLimit(24U, GradientTiles::kOwnerScratchTotalTiles, false) == 16U);
            assert(GradientTiles::TsRsgAssistLimit(24U, GradientTiles::kOwnerScratchTotalTiles, true, 24U) == 16U);
            assert(GradientTiles::TsRsgAssistLimit(24U, 448U, true, 24U) == 0U);

            // Disjointness invariant: TS-RSG AIV0 + AIV1 scratch never overlaps Owner or AssistOwner.
            GM_ADDR scratchBase = reinterpret_cast<GM_ADDR>(scratch.data());
            for (const uint32_t laneLimit : {24U, 32U}) {
                const uint64_t tsBaseTiles = uint64_t(laneLimit + 32U) * 8ULL;
                for (const uint32_t qpCount : {56U, 64U}) {
                    qps.qp_num = qpCount;
                    const uint32_t avail = qpCount - 32U;
                    const uint32_t assistLim = GradientTiles::TsRsgAssistLimit(
                        avail, GradientTiles::kOwnerScratchTotalTiles, true, laneLimit);
                    for (uint32_t w = 0U; w < 32U; ++w) {
                        GradientTiles gShared{};
                        gShared.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), 8U, world, slots, h, f,
                                     true, true, false);
                        gShared.sharedHomes.Set(0);
                        gShared.preReduceNodeRanks = rpn;
                        gShared.tsRsgEnabled = true;
                        gShared.BindUdma(scratchBase, w, 32U, laneLimit, true, GradientTiles::kOwnerScratchTotalTiles);
                        if (w < laneLimit && 32U + w < qpCount) {
                            assert(gShared.udmaScratch == scratchBase + uint64_t(w) * 8U * tileBytes);
                        } else {
                            assert(gShared.udmaScratch == nullptr);
                        }
                        if (w < avail) {
                            assert(gShared.tsRsgScratch ==
                                   scratchBase + (tsBaseTiles + uint64_t(w) * 14U) * tileBytes);
                            assert(gShared.tsRsgScratch + 14ULL * tileBytes <=
                                   scratchBase + uint64_t(GradientTiles::kOwnerScratchTotalTiles) * tileBytes);
                        } else {
                            assert(gShared.tsRsgScratch == nullptr);
                        }
                        if (w < assistLim) {
                            GradientTiles gA1{};
                            gA1.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), 8U, world, slots, h, f,
                                     true, true, false);
                            gA1.sharedHomes.Set(0);
                            gA1.preReduceNodeRanks = rpn;
                            gA1.tsRsgEnabled = true;
                            gA1.BindAssistTsRsgUdma(scratchBase, w, 32U, w,
                                                    GradientTiles::kOwnerScratchTotalTiles, true, laneLimit);
                            assert(gA1.tsRsgScratch ==
                                   scratchBase + (tsBaseTiles + uint64_t(avail + w) * 14U) * tileBytes);
                            assert(gA1.tsRsgScratch + 14ULL * tileBytes <=
                                   scratchBase + uint64_t(GradientTiles::kOwnerScratchTotalTiles) * tileBytes);
                        }
                    }
                }
            }
            {
                qps.qp_num = 56U;
                GradientTiles gLegacy{};
                gLegacy.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), 8U, world, slots, h, f,
                             true, true, false);
                gLegacy.sharedHomes.Set(0);
                gLegacy.BindUdma(scratchBase, 0U, 32U, 24U, true, 448U);
                assert(gLegacy.tsRsgWorkers == 0U && gLegacy.tsRsgScratch == nullptr);
            }

            // 64 QPs -> 32 AIV0 workers with 14-tile double-buffered scratch (tsBase = 0 without sharedHomes).
            qps.qp_num = 64U;
            for (uint32_t w : {0U, 24U, 31U}) {
                GradientTiles gt{};
                gt.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), 8U, world, slots, h, f,
                        true, true, false);
                gt.preReduceNodeRanks = rpn;
                gt.tsRsgEnabled = true;
                gt.BindUdma(scratchBase, w, 32U, 24U, true,
                            GradientTiles::kOwnerScratchTotalTiles);
                assert(gt.tsRsgWorkers == 32U && gt.tsRsgScratchTiles == 14U);
                assert(gt.tsRsgQp == 32U + w &&
                       gt.tsRsgScratch == scratchBase + uint64_t(w) * 14U * tileBytes);
            }

            // 56 QPs -> 24 AIV0 + AIV1 parity assist on odd-step cut tile (Blocker 3 regression check).
            qps.qp_num = 56U;
            GradientTiles g0{}, g1{};
            g0.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), 8U, world, slots, h, f,
                    true, true, false);
            g1.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), 8U, world, slots, h, f,
                    true, true, false);
            g0.preReduceNodeRanks = g1.preReduceNodeRanks = rpn;
            g0.tsRsgEnabled = g1.tsRsgEnabled = true;
            const uint64_t ep = 99ULL;
            WriteGmByPassDCache(reinterpret_cast<uint64_t*>(windows[0] + layout.epochOffset), ep);
            g0.Active(0U)[0U] = 1U;
            g0.Active(1U)[1U] = 1U;
            g0.Active(2U)[1U] = 1U;
            for (uint32_t q = 0; q < P; ++q) {
                const uint32_t ar = (q + 1U) * rpn;
                g0.Active(ar)[1U] = 1U;
                WriteGmByPassDCache(reinterpret_cast<uint64_t*>(windows[ar] + layout.epochOffset), ep);
                for (uint32_t m : {0U, 1U}) {
                    for (uint64_t t = 0; t < g0.tileCount[m]; ++t) {
                        g0.Flags(ar, 1U, m)[t * kEpochLineWords] = ep;
                        float* dst = reinterpret_cast<float*>(g0.Partial(ar, 1U, m) + t * tileBytes);
                        std::fill(dst, dst + tileElems, float(q + 1U));
                    }
                }
            }
            worker = 0;
            expectedQp = 32;
            g0.BindUdma(scratchBase, 0U, 32U, 24U, true,
                        GradientTiles::kOwnerScratchTotalTiles);
            assert(g0.tsRsgWorkers == 24U && g0.tsRsgScratchTiles == 14U);
            uint64_t aiv1Arr = 0ULL, aiv0Rep = 0ULL;
            TsRsgPlan p0{}, p1{};
            p0.aiv1Arrived = &aiv1Arr;
            p0.aiv0Reply = &aiv0Rep;
            g0.CollectTsRsg(p0);
            assert(p0.pending && p0.count == 1U);
            symmetricBase = g0.regions[8U];
            peerBases[16U] = g0.regions[16U];
            peerBases[24U] = g0.regions[24U];
            // Process even step tile 0 on AIV0 first, then arrive on AIV1 before AIV0 inspects odd-step tile 72.
            assert(!g0.DrainTsRsg(p0, 0U, 32U, false, 1U));
            assert(p0.nextTile == 72U && aiv0Rep == 0ULL);
            aiv1Arr = 1ULL;
            assert(g0.DrainTsRsg(p0, 0U, 32U, true));
            assert((aiv0Rep & GradientTiles::kTsRsgAssistTag) != 0ULL && p0.assistParity == 1U);
            assert(static_cast<uint32_t>(aiv0Rep & 0xFFFFFFULL) == 72U);
            // AIV0 must have skipped odd-step tile 72 so it stays pending for AIV1.
            assert(g0.Flags(8U, 1U, 1U)[0U * kEpochLineWords] == (ep | kTsRsgFlag));
            assert(g0.Flags(8U, 1U, 1U)[72U * kEpochLineWords] != (ep | kTsRsgFlag));
            expectedQp = 0;
            g1.BindAssistTsRsgUdma(scratchBase, 0U, 32U, 0U,
                                   GradientTiles::kOwnerScratchTotalTiles, false, 24U);
            assert(g1.tsRsgWorkers == 24U && g1.tsRsgScratchTiles == 14U &&
                   g1.tsRsgScratch == scratchBase + 24ULL * 14U * tileBytes);
            g1.CollectTsRsg(p1);
            p1.nextMatrix = static_cast<uint8_t>((aiv0Rep >> 40) & 0xFFULL);
            p1.nextGroup = static_cast<uint16_t>((aiv0Rep >> 24) & 0xFFFFULL);
            p1.nextTile = static_cast<uint16_t>(aiv0Rep & 0xFFFFFFULL);
            p1.handoffMatrix = p1.nextMatrix;
            p1.handoffGroup = static_cast<uint8_t>(p1.nextGroup);
            p1.handoffCut = p1.nextTile;
            p1.assistParity = 2U;
            assert(g1.DrainTsRsg(p1, 0U, 32U, true));
            assert(g0.Flags(8U, 1U, 1U)[0U * kEpochLineWords] == (ep | kTsRsgFlag));
            assert(g0.Flags(8U, 1U, 1U)[72U * kEpochLineWords] == (ep | kTsRsgFlag));
            // CompleteTsRsgHandoff is idempotent once handedOff=true.
            const uint64_t savedReply = aiv0Rep;
            g0.CompleteTsRsgHandoff(p0);
            assert(aiv0Rep == savedReply);
            for (const uint64_t checkTile : {0ULL, 72ULL}) {
                const uint32_t nc = f / 256U;
                const uint64_t hr = checkTile / nc;
                const uint64_t blk = (hr / 2U) * nc + checkTile % nc;
                const uint64_t tOff = (2ULL * blk + (hr & 1U)) * tileElems;
                for (float* ptr = reinterpret_cast<float*>(g0.Partial(8U, 1U, 1U)) + tOff;
                     ptr < reinterpret_cast<float*>(g0.Partial(8U, 1U, 1U)) + tOff + tileElems; ++ptr) {
                    assert(*ptr == 6.0f);
                }
            }
            peerBases[16U] = peerBases[24U] = symmetricBase = nullptr;
            expectedQp = -1;
            qps.qp_num = 33U;
        }
        // v8 check: OwnerNode-in-TS-RSG + Same-Node PreReduce strictly gated on numNodes >= 4.
        {
            constexpr uint32_t h = 256U, f = 256U;  // 2 tiles per plane (m=0: 256x256->2, m=1: 512x256->2? 128x256: m=1 has 2 tiles, m=0 has 4 tiles)
            constexpr uint32_t rpn = 8U, home = 1U, slots = 2U;
            constexpr uint32_t tileElems = 128U * 256U;
            const uint64_t ep = 108ULL;
            // (a) EP=16 (numNodes=2): ownerNode replicas are NEVER pre-reduced (bitwise-identical v4f order).
            {
                constexpr uint32_t world = 16U;
                const auto layout = WindowLayout::W8A8(world, h, f, home, slots - home);
                const size_t winWords = layout.totalBytes / sizeof(float);
                std::vector<std::vector<float>> wins(world, std::vector<float>(winWords, 0.0f));
                std::vector<GM_ADDR> windows(world);
                for (uint32_t r = 0; r < world; ++r) windows[r] = reinterpret_cast<GM_ADDR>(wins[r].data());
                std::vector<int32_t> map(world * slots, -1);
                map[1U * slots + 1U] = 0;   // rank 1 (ownerNode)
                map[2U * slots + 1U] = 0;   // rank 2 (ownerNode)
                map[8U * slots + 1U] = 0;   // rank 8 (remote node 1)
                map[9U * slots + 1U] = 0;   // rank 9 (remote node 1)
                GradientTiles gt0{}, gt1{};
                gt0.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), 0U, world, slots, h, f,
                         true, true, false);
                gt1.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), 1U, world, slots, h, f,
                         true, true, false);
                gt0.preReduceNodeRanks = gt1.preReduceNodeRanks = rpn;
                gt0.tsRsgEnabled = gt1.tsRsgEnabled = true;
                assert(gt0.TwoLevelActive());
                assert(!gt0.TsRsgActive());  // EP=16 (numNodes=2 < 3) disables TsRsgActive().
                for (uint32_t r : {1U, 2U, 8U, 9U}) gt0.Active(r)[1U] = 1U;
                GradientTiles::Contributors tbl{};
                gt0.Collect(tbl);
                assert(tbl.tsRsgGroupCount == 0U);
                assert(tbl.shardGroupCount == 1U);  // ONLY node 1 pre-reduced; ownerNode's rank 1 & 2 stay separate!
                assert(tbl.offsets[1] == 3U);       // rank 1, rank 2, node1_group
                PreReducePlan pr1{};
                gt1.CollectPreReduce(pr1);
                assert(!pr1.pending && pr1.count == 0U);
            }
            // (b) EP=32 (numNodes=4): OwnerNode-in-TS-RSG when >= 3 participating nodes (node0 + node1 + node2).
            {
                constexpr uint32_t world = 32U;
                const auto layout = WindowLayout::W8A8(world, h, f, home, slots - home);
                const size_t winWords = layout.totalBytes / sizeof(float);
                std::vector<std::vector<float>> wins(world, std::vector<float>(winWords, 0.0f));
                std::vector<GM_ADDR> windows(world);
                for (uint32_t r = 0; r < world; ++r) {
                    windows[r] = reinterpret_cast<GM_ADDR>(wins[r].data());
                    WriteGmByPassDCache(reinterpret_cast<uint64_t*>(windows[r] + layout.epochOffset), ep);
                }
                std::vector<int32_t> map(world * slots, -1);
                // First verify v17 low-fan-in 4-replica EP=32 expert keeps includeOwnerNode = false and skips TS-RSG.
                for (uint32_t r : {1U, 2U, 8U, 16U}) map[r * slots + 1U] = 0;
                std::vector<GradientTiles> gt(world);
                for (uint32_t r : {0U, 1U, 2U, 3U, 4U, 5U, 6U, 8U, 16U}) {
                    gt[r].Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), r, world, slots, h, f,
                               true, true, false);
                    gt[r].preReduceNodeRanks = rpn;
                    gt[r].tsRsgEnabled = true;
                    assert(gt[r].TwoLevelActive() && gt[r].TsRsgActive());
                }
                for (uint32_t r : {1U, 2U, 8U, 16U}) {
                    gt[0].Active(r)[1U] = 1U;
                    for (uint32_t m : {0U, 1U}) {
                        for (uint64_t t = 0; t < gt[0].tileCount[m]; ++t) {
                            gt[0].Flags(r, 1U, m)[t * kEpochLineWords] = ep;
                            float* p = reinterpret_cast<float*>(gt[0].Partial(r, 1U, m) + t * tileBytes);
                            std::fill(p, p + tileElems, float(r + 1U));
                        }
                    }
                }
                {
                    GradientTiles::Contributors lowTbl{};
                    gt[0].Collect(lowTbl);
                    assert(lowTbl.tsRsgGroupCount == 0U && lowTbl.shardGroupCount == 0U && lowTbl.offsets[1] == 4U);
                    PreReducePlan prLow{};
                    gt[1].CollectPreReduce(prLow);
                    assert(!prLow.pending && prLow.count == 0U);
                    for (uint32_t r : {1U, 8U, 16U}) {
                        TsRsgPlan tsLow{};
                        gt[r].CollectTsRsg(tsLow);
                        assert(!tsLow.pending && tsLow.count == 0U);
                    }
                }
                // Now add 4 more owner-node siblings (3..6) -> totalContribs = 8 -> IncludeOwnerNodeForExpert = true.
                for (uint32_t r : {3U, 4U, 5U, 6U}) {
                    map[r * slots + 1U] = 0;
                    gt[0].Active(r)[1U] = 1U;
                    for (uint32_t m : {0U, 1U}) {
                        for (uint64_t t = 0; t < gt[0].tileCount[m]; ++t) {
                            gt[0].Flags(r, 1U, m)[t * kEpochLineWords] = ep;
                            float* p = reinterpret_cast<float*>(gt[0].Partial(r, 1U, m) + t * tileBytes);
                            std::fill(p, p + tileElems, float(r + 1U));
                        }
                    }
                }
                GradientTiles::Contributors ownerTbl{};
                gt[0].Collect(ownerTbl);
                assert(ownerTbl.tsRsgGroupCount == 1U && ownerTbl.shardGroupCount == 1U && ownerTbl.offsets[1] == 1U);
                assert(ownerTbl.tsRsgGroups[0].nodeCount == 3U);
                assert((ownerTbl.tsRsgGroups[0].nodeRefs[0] & kTsRsgNodeGroupFlag) != 0U);
                assert(ownerTbl.tsRsgGroups[0].nodeRefs[1] == 8U * slots + 1U);
                assert(ownerTbl.tsRsgGroups[0].nodeRefs[2] == 16U * slots + 1U);
                uint64_t fb = 0ULL;
                assert(gt[0].ResolveContributor(ownerTbl, 0U, 0ULL, fb) == 1U * slots + 1U && fb == kTsRsgFlag);
                assert(gt[0].ResolveContributor(ownerTbl, 0U, 3ULL, fb) == 2U * slots + 1U && fb == kTsRsgFlag);

                PreReducePlan prOwner[7]{};
                for (uint32_t r = 1U; r <= 6U; ++r) {
                    gt[r].CollectPreReduce(prOwner[r]);
                    assert(prOwner[r].pending && prOwner[r].count == 1U);
                    assert(prOwner[r].groups[0].sibEnd - prOwner[r].groups[0].sibBegin == 6U);
                }

                TsRsgPlan tsOwner[7]{}, ts8{}, ts16{};
                for (uint32_t r = 1U; r <= 6U; ++r) {
                    gt[r].CollectTsRsg(tsOwner[r]);
                    assert(tsOwner[r].pending && tsOwner[r].groups[0].nodeCount == 3U &&
                           tsOwner[r].groups[0].myNodeIdx == 0U &&
                           tsOwner[r].groups[0].subAnchorIdx == r - 1U &&
                           tsOwner[r].groups[0].subAnchorCount == 6U);
                }
                gt[8].CollectTsRsg(ts8);
                gt[16].CollectTsRsg(ts16);
                assert(ts8.pending && ts8.groups[0].myNodeIdx == 1U && ts8.groups[0].subAnchorCount == 1U);
                assert(ts16.pending && ts16.groups[0].myNodeIdx == 2U && ts16.groups[0].subAnchorCount == 1U);

                for (uint32_t r = 1U; r <= 6U; ++r) {
                    for (uint32_t w = 0U; w < 32U; ++w) {
                        PreReducePlan pr = prOwner[r];
                        assert(gt[r].DrainPreReduce(pr, w, 32U, true));
                    }
                }
                for (uint32_t r : {1U, 2U, 3U, 4U, 5U, 6U, 8U, 16U}) {
                    const TsRsgPlan& baseTp = (r <= 6U) ? tsOwner[r] : (r == 8U ? ts8 : ts16);
                    for (uint32_t w = 0U; w < 32U; ++w) {
                        TsRsgPlan tp = baseTp;
                        assert(gt[r].DrainTsRsg(tp, w, 32U, true));
                    }
                }
                std::vector<float> outDw1(h * 2U * f, 100.0f), outDw2(h * f, 100.0f);
                gt[0].Active(0U)[0U] = 1U;
                for (uint32_t m : {0U, 1U}) {
                    for (uint64_t t = 0; t < gt[0].tileCount[m]; ++t) {
                        gt[0].Flags(0U, 0U, m)[t * kEpochLineWords] = ep;
                    }
                }
                static_assert(sizeof(PreReducePlan) + sizeof(TsRsgPlan) <= 4500U);
                for (uint32_t w = 0U; w < 32U; ++w) {
                    GradientTiles::OwnerDrain dr{};
                    gt[0].StartDrain(dr, w, 32U, reinterpret_cast<GM_ADDR>(outDw1.data()),
                                     reinterpret_cast<GM_ADDR>(outDw2.data()), true);
                    assert(!gt[0].DrainReady(dr, 32U, true, nullptr));
                    assert(dr.pending == 0U);
                }
                // Expected sum per element: 100 (local) + (2+3+4+5+6+7) (ownerNode) + 9 (node1) + 17 (node2) = 153.0f.
                for (float v : outDw1) assert(v == 153.0f);
                for (float v : outDw2) assert(v == 153.0f);

                // (c) EP=32 fallback (< 3 participating nodes -> Same-Node PreReduce active with totalContribs = 8).
                for (uint32_t r : {16U}) {
                    map[r * slots + 1U] = -1;
                    gt[0].Active(r)[1U] = 0U;
                }
                GradientTiles::Contributors fbTbl{};
                gt[0].Collect(fbTbl);
                assert(fbTbl.tsRsgGroupCount == 0U && fbTbl.shardGroupCount == 1U && fbTbl.offsets[1] == 2U);
                assert(fbTbl.shardGroups[0].count == 6U);
                for (uint32_t idx = 0U; idx < 6U; ++idx) {
                    assert(fbTbl.shardGroups[0].ids[idx] == (idx + 1U) * slots + 1U);
                }
                TsRsgPlan tsFb{};
                gt[1].CollectTsRsg(tsFb);
                assert(!tsFb.pending && tsFb.count == 0U);
            }
        }
        // v10-1a & v10-1b check: EP=64 (8 nodes, 7 remotes <= kTsRsgWaveCap=7) 1-wave TS-RSG +
        // symmetric multi-anchor sharding ((tile / pCount) % K_n) + dw2Only PreReduce.
        {
            constexpr uint32_t world = 64U, rpn = 8U, home = 1U, slots = 2U;
            constexpr uint32_t h = 256U, f = 4096U;  // tileCount[1] = 32, tileCount[0] = 64
            constexpr uint32_t tileElems = 128U * 256U;
            const auto layout = WindowLayout::W8A8(world, h, f, home, slots - home);
            const size_t winWords = layout.totalBytes / sizeof(float);
            std::vector<std::vector<float>> wins(world, std::vector<float>(winWords, 0.0f));
            std::vector<GM_ADDR> windows(world);
            const uint64_t ep = 117ULL;
            for (uint32_t r = 0; r < world; ++r) {
                windows[r] = reinterpret_cast<GM_ADDR>(wins[r].data());
                WriteGmByPassDCache(reinterpret_cast<uint64_t*>(windows[r] + layout.epochOffset), ep);
            }
            // Active replicas on all 8 nodes: node0={1,2}, node1={8,9,10,11}, nodes 2..7={n*8, n*8+1}.
            std::vector<uint32_t> activeRanks{1U, 2U, 8U, 9U, 10U, 11U, 16U, 17U, 24U, 25U, 32U, 33U, 40U, 41U, 48U, 49U,
                                              56U, 57U};
            std::vector<int32_t> map(world * slots, -1);
            for (uint32_t r : activeRanks) map[r * slots + 1U] = 0;
            std::vector<GradientTiles> gt(world);
            for (uint32_t r = 0; r < world; ++r) {
                gt[r].Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), r, world, slots, h, f,
                           true, true, false);
                gt[r].preReduceNodeRanks = rpn;
                gt[r].tsRsgEnabled = true;
            }
            assert(gt[0].TwoLevelActive() && gt[0].TsRsgActive());
            float expectedRemoteSum = 0.0f;
            for (uint32_t r : activeRanks) {
                gt[0].Active(r)[1U] = 1U;
                const float val = float((r % 13U) + 1U);
                expectedRemoteSum += val;
                for (uint32_t m : {0U, 1U}) {
                    for (uint64_t t = 0; t < gt[0].tileCount[m]; ++t) {
                        gt[0].Flags(r, 1U, m)[t * kEpochLineWords] = ep;
                        float* p = reinterpret_cast<float*>(gt[0].Partial(r, 1U, m) + t * tileBytes);
                        std::fill(p, p + tileElems, val);
                    }
                }
            }
            // Verify dw2Only PreReduce stops after m=1 and leaves m=0 pending until wait/full drain.
            for (uint32_t r : activeRanks) {
                for (uint32_t w = 0U; w < 32U; ++w) {
                    PreReducePlan pr{};
                    gt[r].CollectPreReduce(pr);
                    assert(pr.pending && pr.count == 1U);
                    assert(!gt[r].DrainPreReduce(pr, w, 32U, false, UINT32_MAX, true));
                    assert(pr.pending && pr.nextMatrix == 0U && pr.nextGroup == 0U && pr.nextTile == 0U);
                }
            }
            for (uint32_t m1Tile = 0U; m1Tile < gt[0].tileCount[1]; ++m1Tile) {
                const uint32_t k = (m1Tile / gt[0].tileCount[1]) ? 0U : 0U;
                (void)k;
            }
            for (uint32_t r : activeRanks) {
                for (uint32_t w = 0U; w < 32U; ++w) {
                    PreReducePlan pr{};
                    gt[r].CollectPreReduce(pr);
                    assert(gt[r].DrainPreReduce(pr, w, 32U, true));
                }
            }
            // Bind 14-tile scratch + UDMA GET simulation across all 8 nodes (pCount = 8 -> 7 remotes in 1 wave!).
            std::vector<float> scratch(GradientTiles::kOwnerScratchTotalTiles * tileElems, 0.0f);
            GM_ADDR scratchBase = reinterpret_cast<GM_ADDR>(scratch.data());
            qps.qp_num = 64U;
            for (uint32_t r : {8U, 9U, 10U, 11U}) {
                TsRsgPlan tp{};
                gt[r].CollectTsRsg(tp);
                assert(tp.pending && tp.count == 1U);
                assert(tp.groups[0].nodeCount == 8U && tp.groups[0].myNodeIdx == 1U);
                assert(tp.groups[0].subAnchorIdx == r - 8U && tp.groups[0].subAnchorCount == 4U);
            }
            for (uint32_t r : activeRanks) {
                for (uint32_t p = 0; p < world; ++p) peerBases[p] = gt[0].regions[p];
                symmetricBase = gt[0].regions[r];
                for (uint32_t w = 0U; w < 32U; ++w) {
                    worker = w;
                    expectedQp = 32 + int(w);
                    gt[r].BindUdma(scratchBase, w, 32U, 32U, true, GradientTiles::kOwnerScratchTotalTiles);
                    assert(gt[r].tsRsgScratchTiles == 14U);
                    TsRsgPlan tp{};
                    gt[r].CollectTsRsg(tp);
                    assert(gt[r].DrainTsRsg(tp, w, 32U, true));
                }
            }
            for (uint32_t p = 0; p < world; ++p) peerBases[p] = nullptr;
            symmetricBase = nullptr;
            expectedQp = -1;
            qps.qp_num = 33U;
            // Owner sums all 64 (m=0) + 32 (m=1) tiles reading ONLY 1 multi-anchor TS-RSG tile per tile!
            std::vector<float> outDw1(h * 2U * f, 100.0f), outDw2(h * f, 100.0f);
            gt[0].Active(0U)[0U] = 1U;
            for (uint32_t m : {0U, 1U}) {
                for (uint64_t t = 0; t < gt[0].tileCount[m]; ++t) {
                    gt[0].Flags(0U, 0U, m)[t * kEpochLineWords] = ep;
                }
            }
            for (uint32_t w = 0U; w < 32U; ++w) {
                GradientTiles::OwnerDrain dr{};
                gt[0].StartDrain(dr, w, 32U, reinterpret_cast<GM_ADDR>(outDw1.data()),
                                 reinterpret_cast<GM_ADDR>(outDw2.data()), true);
                assert(dr.table.offsets[1] == 1U && dr.table.tsRsgGroupCount == 1U);
                assert(!gt[0].DrainReady(dr, 32U, true, nullptr));
                assert(dr.pending == 0U);
            }
            for (float v : outDw1) assert(v == 100.0f + expectedRemoteSum);
            for (float v : outDw2) assert(v == 100.0f + expectedRemoteSum);
        }
        // v10-1d check: retireTwoLevelW1Get() always executes before FinishTwoLevelWeightCopy(0U)
        // even when visit==0 is an empty replica slot or non-replica slot and repMask != allMask.
        for (uint32_t scenario = 0U; scenario < 3U; ++scenario) {
            constexpr uint32_t homes = 4U, experts = 8U;
            const bool retireEmptyWithoutWait = true;
            const uint32_t twoLevelWeightRepMask = (scenario == 2U) ? 0x2U : 0x3U;
            const uint32_t twoLevelWeightAllMask = 0x3U;
            const bool twoLevelWeightsActive = true;
            bool twoLevelRepW1Pending = true;
            bool twoLevelSibW1Pending = true;
            uint32_t twoLevelSibW1Mask = twoLevelWeightAllMask;
            uint32_t retiredMask = 0U;
            uint32_t copiedMask = 0U;
            const uint32_t rows[experts] = {
                0U, 0U, 0U, 0U,
                scenario == 0U ? 0U : 128U,
                128U, 0U, 0U,
            };
            const uint32_t firstBackward = (scenario == 1U) ? 0U : homes;
            const auto backwardExpert = [&](uint32_t v) { return (firstBackward + v) % experts; };
            const bool hasReplicaPhase = (firstBackward >= homes && experts > homes);
            const auto retireTwoLevelW1Get = [&]() {
                if (twoLevelRepW1Pending) {
                    retiredMask |= twoLevelWeightRepMask;
                    twoLevelRepW1Pending = false;
                }
            };
            const auto finishTwoLevelW1Slot = [&](uint32_t slotBit) {
                retireTwoLevelW1Get();
                if (!twoLevelWeightsActive || !twoLevelSibW1Pending) return;
                const uint32_t todo = twoLevelSibW1Mask & slotBit;
                if (!todo) return;
                // A rank must never wait on TwoLevelW1ReadyFlag for a repMask slot before retiring its own GET.
                assert((retiredMask & twoLevelWeightRepMask) == twoLevelWeightRepMask);
                copiedMask |= todo;
                twoLevelSibW1Mask &= ~todo;
                if (!twoLevelSibW1Mask) twoLevelSibW1Pending = false;
            };
            const auto finishTwoLevelW1 = [&]() {
                retireTwoLevelW1Get();
                if (twoLevelWeightsActive && twoLevelSibW1Pending) {
                    if (twoLevelSibW1Mask) {
                        assert((retiredMask & twoLevelWeightRepMask) == twoLevelWeightRepMask);
                        copiedMask |= twoLevelSibW1Mask;
                        twoLevelSibW1Mask = 0U;
                    }
                    twoLevelSibW1Pending = false;
                }
            };
            if (firstBackward < homes) finishTwoLevelW1();
            for (uint32_t visit = 0U; visit < experts; ++visit) {
                const uint32_t e = backwardExpert(visit);
                const uint32_t m = rows[e];
                const bool isRep = (e >= homes);
                if (retireEmptyWithoutWait && m == 0U) {
                    if (visit == 0U) retireTwoLevelW1Get();
                    if (isRep) finishTwoLevelW1Slot(1U << (e - homes));
                    if (hasReplicaPhase && visit + 1U == experts - homes) finishTwoLevelW1();
                    continue;
                }
                if (visit == 0U) retireTwoLevelW1Get();
                if (isRep) finishTwoLevelW1Slot(1U << (e - homes));
                if (hasReplicaPhase && visit + 1U == experts - homes) finishTwoLevelW1();
            }
            assert(!twoLevelRepW1Pending && !twoLevelSibW1Pending);
            assert(retiredMask == twoLevelWeightRepMask && copiedMask == twoLevelWeightAllMask);
        }
        // v13 check: PeerLayout::ownerNode + OwnerNodeLine (0..47) + OwnerNodeHelperXqLine (0..64) disjointness,
        // SumFp32TileStrips<64U, true, true> (ContigOut), PullOwnerNodeBatch, and
        // OwnerNode + StartAdaptiveAssistDrain (midBase + 3 assistEnd) disjoint FP32 reduction.
        {
            static_assert(kNodeHelperArrivedBase == 0U);
            static_assert(kNodeOwnerStateLine == 8U);
            static_assert(kNodeOwnerHomeMaskLine == 9U);
            static_assert(kNodeWorkerStateBase == 16U);
            static_assert(kNodeOwnerLinesEnd == 48U);
            static_assert(kNodeHelperDoneBase == 0U);
            static_assert(kNodeHelperOfferBase == 32U);
            static_assert(kNodeHelperBroadcastLine == 64U);
            static_assert(kNodeHelperXqLinesEnd == 65U);

            // 0. PeerLayout::ownerNode (4096 B) and Helper peer.xq (0..64 = 4160 B) stay disjoint from
            //    numTokens, xq payload, result, and WindowLayout::inboxReadyOffset across Case 1/2 EP=16..128.
            for (uint32_t world : {16U, 32U, 64U, 128U}) {
                for (uint32_t h : {6144U, 7168U}) {
                    for (uint32_t maxTok : {1024U, 16384U}) {
                        const MegaMoeTrainW8A8::PeerLayout p(world, maxTok, h, 8U, 0U, 1U, true);
                        assert(p.ownerNode == p.numTokens + 512ULL);
                        assert(p.xq >= p.ownerNode + uint64_t(kNodeOwnerLinesEnd) * kEpochLineWords * sizeof(uint64_t));
                        assert((p.xq - p.ownerNode) >= 4096ULL);
                        assert(p.result >= p.xq + uint64_t(kNodeHelperXqLinesEnd) * 64ULL);
                        assert((p.result - p.xq) >= 8192ULL);
                    }
                }
            }

            constexpr uint32_t world = 32U, rpn = 8U, home = 1U, slots = 2U;
            constexpr uint32_t h = 256U, f = 3072U;  // tileCount[1] = 24 tiles (rows 0..255 x cols 0..3071)
            constexpr uint32_t tileElems = 128U * 256U;
            const auto layout = WindowLayout::W8A8(world, h, f, home, slots - home);
            const size_t winWords = layout.totalBytes / sizeof(float);
            std::vector<float> dummyZeroWin(winWords, 0.0f);
            std::vector<std::vector<float>> wins(world);
            std::vector<GM_ADDR> windows(world, reinterpret_cast<GM_ADDR>(dummyZeroWin.data()));
            const uint64_t ep = 223ULL;
            WriteGmByPassDCache(reinterpret_cast<uint64_t*>(dummyZeroWin.data()) + layout.epochOffset / sizeof(uint64_t), ep);
            for (uint32_t r : {0U, 1U, 2U, 8U, 16U, 24U}) {
                wins[r].assign(winWords, 0.0f);
                windows[r] = reinterpret_cast<GM_ADDR>(wins[r].data());
                WriteGmByPassDCache(reinterpret_cast<uint64_t*>(windows[r] + layout.epochOffset), ep);
            }
            // Active contributors on remote nodes {8, 16, 24}; helper rank 1 on node 0 pulls and reduces.
            std::vector<int32_t> map(world * slots, -1);
            map[8U * slots + 1U] = 0;
            map[16U * slots + 1U] = 0;
            map[24U * slots + 1U] = 0;

            GradientTiles ownerGt{};
            ownerGt.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), 0U, world, slots, h, f,
                         true, true, false);
            ownerGt.preReduceNodeRanks = rpn;
            ownerGt.sharedHomes.Set(0U);

            std::vector<float> scratch(8U * tileElems, 0.0f);
            GM_ADDR scratchBase = reinterpret_cast<GM_ADDR>(scratch.data());
            qps.qp_num = 64U;
            worker = 0;
            expectedQp = 32;
            ownerGt.udmaQp = 32;
            ownerGt.udmaScratch = scratchBase;

            for (uint32_t r : {8U, 16U, 24U}) {
                ownerGt.Active(r)[1U] = 1U;
                const float val = (r == 8U) ? 16777216.f : (r == 16U) ? -16777216.f : 7.0f;
                peerBases[r] = windows[r];
                for (uint64_t t = 0U; t < ownerGt.tileCount[1]; ++t) {
                    ownerGt.Flags(r, 1U, 1U)[t * kEpochLineWords] = ep;
                    float* p = reinterpret_cast<float*>(ownerGt.Partial(r, 1U, 1U) + t * tileBytes);
                    std::fill(p, p + tileElems, val);
                }
            }

            // 1. Direct SumFp32TileStrips<64U, true, true> ContigOut=true verification for sources=3 and sources=1.
            {
                GradientTiles::Contributors tbl{};
                tbl.ids.Set(0, 8U * slots + 1U);
                tbl.ids.Set(1, 16U * slots + 1U);
                tbl.ids.Set(2, 24U * slots + 1U);
                tbl.offsets[1] = 3U;
                std::vector<float> contig(tileElems, 99.0f);
                ownerGt.SumFp32TileStrips<64U, true, true>(tbl, 0U, false, 1U, reinterpret_cast<GM_ADDR>(contig.data()),
                                                           128U, 256U, f, nullptr, 0U, 0U, 3U);
                for (float v : contig) assert(v == 7.0f);

                tbl.offsets[1] = 1U;
                std::fill(contig.begin(), contig.end(), 10.0f);
                ownerGt.SumFp32TileStrips<64U, true, true>(tbl, 0U, true, 1U, reinterpret_cast<GM_ADDR>(contig.data()),
                                                           128U, 512U, f, nullptr, 0U, 0U, 1U);
                for (float v : contig) assert(v == 10.0f + 16777216.f);
            }

            // 2. PullOwnerNodeBatch + DrainReady(..., &nodeHandoff) using disjoint peer.ownerNode (4096 B) and
            //    helper peer.xq (0..64 = 4160 B, resultOffsetBytes >= 8192).
            for (bool localActive : {false, true}) {
                const uint32_t limitTiles = 12U;
                const uint32_t perWorkerCap = 16U;
                const size_t xqOffsetBytes = 0ULL;
                const size_t resultOffsetBytes = 8192ULL;
                static_assert(uint64_t(kNodeHelperXqLinesEnd) * 64ULL <= 8192ULL);
                std::vector<uint8_t> helperBuf(resultOffsetBytes + perWorkerCap * 2U * tileBytes, 0);
                std::vector<uint64_t> ownerNodeLines(kNodeOwnerLinesEnd * kEpochLineWords, 0ULL);
                std::vector<uint64_t> peersVec(world, 0ULL);
                peersVec[0] = reinterpret_cast<uint64_t>(windows[0]);
                peersVec[1] = reinterpret_cast<uint64_t>(helperBuf.data());
                peersVec[8] = reinterpret_cast<uint64_t>(windows[8]);
                peersVec[16] = reinterpret_cast<uint64_t>(windows[16]);
                peersVec[24] = reinterpret_cast<uint64_t>(windows[24]);

                // Helper pre-pulls offered tail [6, 12) for q0 using PullOwnerNodeBatch.
                GradientTiles helperGt = ownerGt;
                helperGt.rank = 1U;
                symmetricBase = windows[1U];
                GradientTiles::OwnerDrain helperDrain{};
                helperDrain.count = helperDrain.pending = 1U;
                helperDrain.epoch = ep;
                helperDrain.table.offsets[1] = 3U;
                helperDrain.table.ids.Set(0, 8U * slots + 1U);
                helperDrain.table.ids.Set(1, 16U * slots + 1U);
                helperDrain.table.ids.Set(2, 24U * slots + 1U);
                helperDrain.queues[0] = {0U, 1U, f, 0U, limitTiles, 0U, localActive, nullptr, 0U, false};
                const uint32_t packedWord = (0U & 0x3FU) | ((6U & 0x1FFFU) << 6U) | ((12U & 0x1FFFU) << 19U);
                const uint64_t words[1] = {uint64_t(packedWord)};
                helperGt.PullOwnerNodeBatch(helperDrain, 1U, 1U, 32U, 1U, 0U, words,
                                            helperBuf.data() + resultOffsetBytes,
                                            reinterpret_cast<GM_ADDR>(peersVec.data()));
                for (uint32_t r : {8U, 16U, 24U}) assert(!queuedDst[r]);
                for (uint32_t t = 0U; t < 6U; ++t) {
                    const float* slotPtr =
                        reinterpret_cast<const float*>(helperBuf.data() + resultOffsetBytes + t * tileBytes);
                    for (uint32_t elem = 0U; elem < tileElems; ++elem) assert(slotPtr[elem] == 7.0f);
                }

                // Signal helper arrival on peer.ownerNode & done round=1 on helper peer.xq[kNodeHelperDoneBase].
                WriteGmByPassDCache(ownerNodeLines.data() + (kNodeHelperArrivedBase + 1U) * kEpochLineWords, 1ULL);
                WriteGmByPassDCache(
                    reinterpret_cast<uint64_t*>(helperBuf.data() + xqOffsetBytes + uint64_t(kNodeHelperDoneBase) * 64ULL),
                    1ULL);

                std::vector<float> outDw2(h * f, 100.0f);
                ownerGt.Active(0U)[0U] = localActive ? 1U : 0U;
                for (uint64_t t = 0U; t < ownerGt.tileCount[1]; ++t) {
                    ownerGt.Flags(0U, 0U, 1U)[t * kEpochLineWords] = ep;
                }
                symmetricBase = windows[0U];
                GradientTiles::OwnerDrain dr = helperDrain;
                dr.queues[0].output = reinterpret_cast<GM_ADDR>(outDw2.data());
                OwnerNodeHandoff nodeHandoff{};
                nodeHandoff.flagBase = ownerNodeLines.data();
                nodeHandoff.peersTable = reinterpret_cast<GM_ADDR>(peersVec.data());
                nodeHandoff.peerResultOff = resultOffsetBytes;
                nodeHandoff.peerXqOff = xqOffsetBytes;
                nodeHandoff.nodeBegin = 0U;
                nodeHandoff.nodeCount = 2U;
                nodeHandoff.perWorkerCap = perWorkerCap;
                nodeHandoff.worker = 0U;
                nodeHandoff.active = true;

                // DrainReady with workers=1: tiles [0, 6) run on owner and [6, 12) merge from helper via nodeHandoff.
                assert(!ownerGt.DrainReady(dr, 1U, true, nullptr, nullptr, 0U, true, &nodeHandoff));
                assert(dr.pending == 0U && nodeHandoff.activeMask == 0U && nodeHandoff.rounds[1] == 1U);
                assert(ReadGmByPassDCache(ownerNodeLines.data() + kNodeWorkerStateBase * kEpochLineWords) ==
                       kNodeStateClosed);
                const float expected = (localActive ? 100.0f : 0.0f) + 7.0f;
                for (uint32_t t = 0U; t < limitTiles; ++t) {
                    const uint32_t row = (t / (f / kGradTileN)) * kGradTileM;
                    const uint32_t col = (t % (f / kGradTileN)) * kGradTileN;
                    for (uint32_t rr = 0U; rr < kGradTileM; ++rr) {
                        for (uint32_t cc = 0U; cc < kGradTileN; ++cc) {
                            assert(outDw2[(row + rr) * f + col + cc] == expected);
                        }
                    }
                }
                for (uint32_t r : {8U, 16U, 24U}) assert(!queuedDst[r]);
            }

            // 3. OwnerNode + StartAdaptiveAssistDrain (midBase + 3 assistEnd) three-way disjoint FP32 split:
            //    OwnerNode helper takes [12, 24), Owner AIV0 reduces [0, mid=10), and Assist AIV1 reduces [10, assistEnd=12)
            //    bounded by midBase+3 (zero double-counts even with localActive=true!).
            {
                GradientTiles dw2Gt = ownerGt;
                dw2Gt.tileCount[0] = 0U;  // Focus adaptive assist on m=1 (24 tiles); re-populate m=1 slots/flags for tileCount[0]=0.
                const uint32_t limitTiles = 24U;
                const uint32_t perWorkerCap = 16U;
                for (uint32_t r : {8U, 16U, 24U}) {
                    const float val = (r == 8U) ? 16777216.f : (r == 16U) ? -16777216.f : 7.0f;
                    for (uint64_t t = 0U; t < limitTiles; ++t) {
                        dw2Gt.Flags(r, 1U, 1U)[t * kEpochLineWords] = ep;
                        float* p = reinterpret_cast<float*>(dw2Gt.Partial(r, 1U, 1U) + t * tileBytes);
                        std::fill(p, p + tileElems, val);
                    }
                }
                const size_t xqOffsetBytes = 0ULL;
                const size_t resultOffsetBytes = 8192ULL;
                std::vector<uint8_t> helperBuf(resultOffsetBytes + perWorkerCap * 2U * tileBytes, 0);
                std::vector<uint64_t> ownerNodeLines(kNodeOwnerLinesEnd * kEpochLineWords, 0ULL);
                std::vector<uint64_t> peersVec(world, 0ULL);
                peersVec[0] = reinterpret_cast<uint64_t>(windows[0]);
                peersVec[1] = reinterpret_cast<uint64_t>(helperBuf.data());
                peersVec[8] = reinterpret_cast<uint64_t>(windows[8]);
                peersVec[16] = reinterpret_cast<uint64_t>(windows[16]);
                peersVec[24] = reinterpret_cast<uint64_t>(windows[24]);

                // Helper pre-pulls offered tail [12, 24) into helperBuf.
                GradientTiles helperGt = dw2Gt;
                helperGt.rank = 1U;
                symmetricBase = windows[1U];
                GradientTiles::OwnerDrain helperDrain{};
                helperDrain.count = helperDrain.pending = 1U;
                helperDrain.epoch = ep;
                helperDrain.table.offsets[1] = 3U;
                helperDrain.table.ids.Set(0, 8U * slots + 1U);
                helperDrain.table.ids.Set(1, 16U * slots + 1U);
                helperDrain.table.ids.Set(2, 24U * slots + 1U);
                helperDrain.queues[0] = {0U, 1U, f, 0U, limitTiles, 0U, true, nullptr, 0U, false};
                const uint32_t packedWord = (0U & 0x3FU) | ((12U & 0x1FFFU) << 6U) | ((24U & 0x1FFFU) << 19U);
                const uint64_t words[1] = {uint64_t(packedWord)};
                helperGt.PullOwnerNodeBatch(helperDrain, 1U, 1U, 32U, 1U, 0U, words,
                                            helperBuf.data() + resultOffsetBytes,
                                            reinterpret_cast<GM_ADDR>(peersVec.data()));
                WriteGmByPassDCache(ownerNodeLines.data() + (kNodeHelperArrivedBase + 1U) * kEpochLineWords, 1ULL);
                WriteGmByPassDCache(
                    reinterpret_cast<uint64_t*>(helperBuf.data() + xqOffsetBytes + uint64_t(kNodeHelperDoneBase) * 64ULL),
                    1ULL);

                std::vector<float> outDw2(h * f, 100.0f);
                dw2Gt.Active(0U)[0U] = 1U;
                for (uint64_t t = 0U; t < limitTiles; ++t) dw2Gt.Flags(0U, 0U, 1U)[t * kEpochLineWords] = ep;

                int32_t aiv1Arr = 1, aiv0Done = 0;
                std::vector<int32_t> mid(16, 0);
                GradientTiles::AdaptiveHandoff hoff{&aiv1Arr, &aiv0Done, mid.data(), 16, true, false, false};

                symmetricBase = windows[0U];
                GradientTiles::OwnerDrain dr = helperDrain;
                dr.queues[0].output = reinterpret_cast<GM_ADDR>(outDw2.data());
                OwnerNodeHandoff nodeHandoff{};
                nodeHandoff.flagBase = ownerNodeLines.data();
                nodeHandoff.peersTable = reinterpret_cast<GM_ADDR>(peersVec.data());
                nodeHandoff.peerResultOff = resultOffsetBytes;
                nodeHandoff.peerXqOff = xqOffsetBytes;
                nodeHandoff.nodeBegin = 0U;
                nodeHandoff.nodeCount = 2U;
                nodeHandoff.perWorkerCap = perWorkerCap;
                nodeHandoff.worker = 0U;
                nodeHandoff.active = true;

                assert(!dw2Gt.DrainReady(dr, 1U, true, nullptr, &hoff, 0U, true, &nodeHandoff));
                assert(dr.pending == 0U && dr.handedOff && nodeHandoff.activeMask == 0U);
                // NodeAssist cut 24 -> 12; AdaptiveHandoff cut 12 -> mid=10 with assistEnd=12 stored at mid[3].
                assert(mid[0] == 10 && mid[3] == 12);

                GradientTiles::OwnerDrain aiv1Dr{};
                aiv1Dr.assisting = true;
                dw2Gt.StartAdaptiveAssistDrain(aiv1Dr, 0U, 1U, nullptr, reinterpret_cast<GM_ADDR>(outDw2.data()),
                                               true, mid.data(), 16ULL);
                assert(aiv1Dr.count == 1U && aiv1Dr.queues[0].head == 10ULL && aiv1Dr.queues[0].limit == 12ULL);
                assert(!dw2Gt.DrainReady(aiv1Dr, 1U, true, nullptr));
                assert(aiv1Dr.pending == 0U);

                // Every tile 0..23 is summed ONCE: 100.0f + 7.0f = 107.0f (114.0f if double-counted, 100.0f if skipped).
                for (float v : outDw2) assert(v == 107.0f);
            }
            for (uint32_t p = 0U; p < world; ++p) peerBases[p] = nullptr;
            symmetricBase = nullptr;
            expectedQp = -1;
            qps.qp_num = 33U;
        }
        // v14 check: (a) 2-bank double-buffered PullOwnerNodeBatch (sources in {1, 3, 7}, numWaves in {1, 2},
        //     multi-tile batches, localActive in {false, true}), and (b) OwnerNodeHandoff::expectedAssist
        //     Wave-1 budget (1 -> 50%, 7 -> 12.5%) & Wave-2+ minGate / <= 8U cap.
        {
            constexpr uint32_t world = 32U, rpn = 8U, home = 1U, slots = 2U;
            constexpr uint32_t h = 256U, f = 3072U;  // tileCount[1] = 24 tiles
            constexpr uint32_t tileElems = 128U * 256U;
            const auto layout = WindowLayout::W8A8(world, h, f, home, slots - home);
            const size_t winWords = layout.totalBytes / sizeof(float);
            std::vector<float> dummyZeroWin(winWords, 0.0f);
            std::vector<std::vector<float>> wins(world);
            std::vector<GM_ADDR> windows(world, reinterpret_cast<GM_ADDR>(dummyZeroWin.data()));
            const uint64_t ep = 311ULL;
            WriteGmByPassDCache(
                reinterpret_cast<uint64_t*>(dummyZeroWin.data()) + layout.epochOffset / sizeof(uint64_t), ep);
            const std::vector<uint32_t> sevenPeers{8U, 16U, 24U, 9U, 10U, 17U, 25U};
            std::vector<int32_t> map(world * slots, -1);
            for (uint32_t r : {0U, 1U, 2U, 8U, 9U, 10U, 16U, 17U, 24U, 25U}) {
                wins[r].assign(winWords, 0.0f);
                windows[r] = reinterpret_cast<GM_ADDR>(wins[r].data());
                WriteGmByPassDCache(reinterpret_cast<uint64_t*>(windows[r] + layout.epochOffset), ep);
            }
            for (uint32_t r : sevenPeers) map[r * slots + 1U] = 0;

            GradientTiles ownerGt{};
            ownerGt.Init(reinterpret_cast<GM_ADDR>(map.data()), 0, home, windows.data(), 0U, world, slots, h, f,
                         true, true, false);
            ownerGt.preReduceNodeRanks = rpn;
            ownerGt.sharedHomes.Set(0U);

            std::vector<float> scratch(8U * tileElems, 0.0f);
            qps.qp_num = 64U;
            worker = 0;
            expectedQp = 32;
            ownerGt.udmaQp = 32;
            ownerGt.udmaScratch = reinterpret_cast<GM_ADDR>(scratch.data());

            // Non-associative payloads so 2-bank curBank ^ 1U ordering and wave accumulation are exact.
            const std::vector<float> peerVals{16777216.f, -16777216.f, 3.0f, 5.0f, 7.0f, 11.0f, 13.0f};
            for (size_t idx = 0; idx < sevenPeers.size(); ++idx) {
                const uint32_t r = sevenPeers[idx];
                ownerGt.Active(r)[1U] = 1U;
                peerBases[r] = windows[r];
                for (uint64_t t = 0U; t < ownerGt.tileCount[1]; ++t) {
                    ownerGt.Flags(r, 1U, 1U)[t * kEpochLineWords] = ep;
                    float* p = reinterpret_cast<float*>(ownerGt.Partial(r, 1U, 1U) + t * tileBytes);
                    std::fill(p, p + tileElems, peerVals[idx]);
                }
            }
            // Same-node mapped peer 2 for sources=1 MTE path.
            ownerGt.Active(2U)[1U] = 1U;
            for (uint64_t t = 0U; t < ownerGt.tileCount[1]; ++t) {
                ownerGt.Flags(2U, 1U, 1U)[t * kEpochLineWords] = ep;
                float* p = reinterpret_cast<float*>(ownerGt.Partial(2U, 1U, 1U) + t * tileBytes);
                std::fill(p, p + tileElems, 29.0f);
            }

            std::vector<uint64_t> peersVec(world, 0ULL);
            for (uint32_t r : {0U, 2U, 8U, 9U, 10U, 16U, 17U, 24U, 25U}) {
                peersVec[r] = reinterpret_cast<uint64_t>(windows[r]);
            }
            const size_t resultOffsetBytes = 8192ULL;
            std::vector<uint8_t> helperBuf(resultOffsetBytes + 32U * tileBytes, 0);
            peersVec[1] = reinterpret_cast<uint64_t>(helperBuf.data());

            GradientTiles helperGt = ownerGt;
            helperGt.rank = 1U;
            symmetricBase = windows[1U];

            // (a1) sources in {3, 7} (numWaves in {1, 2}), 4-tile batch [0, 4), localActive in {false, true}.
            for (uint32_t sources : {3U, 7U}) {
                float expectedVal = 0.0f;
                GradientTiles::OwnerDrain hd{};
                hd.count = hd.pending = 1U;
                hd.epoch = ep;
                hd.table.offsets[1] = sources;
                for (uint32_t idx = 0; idx < sources; ++idx) {
                    hd.table.ids.Set(idx, sevenPeers[idx] * slots + 1U);
                    expectedVal += peerVals[idx];
                }
                for (bool localActive : {false, true}) {
                    hd.queues[0] = {0U, 1U, f, 0U, 4U, 0U, localActive, nullptr, 0U, false};
                    const uint32_t packed = (0U & 0x3FU) | ((0U & 0x1FFFU) << 6U) | ((4U & 0x1FFFU) << 19U);
                    const uint64_t words[1] = {uint64_t(packed)};
                    std::fill(helperBuf.begin() + resultOffsetBytes,
                              helperBuf.begin() + resultOffsetBytes + 4U * tileBytes, 0);
                    helperGt.PullOwnerNodeBatch(hd, 1U, 1U, 32U, 1U, 0U, words,
                                                helperBuf.data() + resultOffsetBytes,
                                                reinterpret_cast<GM_ADDR>(peersVec.data()));
                    for (uint32_t r : sevenPeers) assert(!queuedDst[r]);
                    for (uint32_t t = 0U; t < 4U; ++t) {
                        const float* slotPtr =
                            reinterpret_cast<const float*>(helperBuf.data() + resultOffsetBytes + t * tileBytes);
                        for (uint32_t elem = 0U; elem < tileElems; ++elem) assert(slotPtr[elem] == expectedVal);
                    }
                }
            }

            // (a2) sources == 1: same-node mapped 4-tile batch (peer 2 -> Load/Store) + remote UDMA tile (peer 8).
            {
                GradientTiles::OwnerDrain hd1{};
                hd1.count = hd1.pending = 1U;
                hd1.epoch = ep;
                hd1.table.offsets[1] = 1U;
                hd1.table.ids.Set(0, 2U * slots + 1U);
                hd1.queues[0] = {0U, 1U, f, 0U, 4U, 0U, false, nullptr, 0U, false};
                const uint32_t packed4 = (0U & 0x3FU) | ((0U & 0x1FFFU) << 6U) | ((4U & 0x1FFFU) << 19U);
                const uint64_t w4[1] = {uint64_t(packed4)};
                helperGt.PullOwnerNodeBatch(hd1, 1U, 1U, 32U, 1U, 0U, w4,
                                            helperBuf.data() + resultOffsetBytes,
                                            reinterpret_cast<GM_ADDR>(peersVec.data()));
                for (uint32_t t = 0U; t < 4U; ++t) {
                    const float* slotPtr =
                        reinterpret_cast<const float*>(helperBuf.data() + resultOffsetBytes + t * tileBytes);
                    for (uint32_t elem = 0U; elem < tileElems; ++elem) assert(slotPtr[elem] == 29.0f);
                }

                hd1.table.ids.Set(0, 8U * slots + 1U);
                const uint32_t packed1 = (0U & 0x3FU) | ((0U & 0x1FFFU) << 6U) | ((1U & 0x1FFFU) << 19U);
                const uint64_t w1[1] = {uint64_t(packed1)};
                helperGt.PullOwnerNodeBatch(hd1, 1U, 1U, 32U, 1U, 0U, w1,
                                            helperBuf.data() + resultOffsetBytes,
                                            reinterpret_cast<GM_ADDR>(peersVec.data()));
                assert(!queuedDst[8U]);
                const float* slot0 = reinterpret_cast<const float*>(helperBuf.data() + resultOffsetBytes);
                for (uint32_t elem = 0U; elem < tileElems; ++elem) assert(slot0[elem] == peerVals[0]);
            }

            // (b) expectedAssist Wave-1 offload (1 -> 50% even when nodeCount=8, 7 -> 12.5% even when nodeCount=2),
            //     Wave-1 minRemTotal=8U, and Wave-2+ minGate = 4*max(1, expectedAssist) + <= 8U cap.
            symmetricBase = windows[0U];
            auto runBudgetProbe = [&](uint8_t expectedAssist, uint32_t nodeCount, uint8_t initialRound,
                                      uint32_t limit, uint32_t expectedTaken, bool expectSkip) {
                std::vector<uint64_t> ownerNodeLines(kNodeOwnerLinesEnd * kEpochLineWords, 0ULL);
                std::fill(helperBuf.begin(), helperBuf.begin() + resultOffsetBytes, 0);
                // Close all node siblings except lh=1 so DrainReady checks only lh=1.
                for (uint32_t p = 2U; p < nodeCount; ++p) peersVec[p] = 0ULL;
                peersVec[1] = reinterpret_cast<uint64_t>(helperBuf.data());
                WriteGmByPassDCache(ownerNodeLines.data() + (kNodeHelperArrivedBase + 1U) * kEpochLineWords, 1ULL);
                WriteGmByPassDCache(
                    reinterpret_cast<uint64_t*>(helperBuf.data() + uint64_t(kNodeHelperDoneBase) * 64ULL),
                    uint64_t(initialRound) + 1ULL);

                GradientTiles::OwnerDrain dr{};
                dr.count = dr.pending = 1U;
                dr.epoch = ep;
                dr.table.offsets[1] = 3U;
                dr.table.ids.Set(0, 8U * slots + 1U);
                dr.table.ids.Set(1, 16U * slots + 1U);
                dr.table.ids.Set(2, 24U * slots + 1U);
                std::vector<float> outDw2(h * f, 0.0f);
                dr.queues[0] = {0U, 1U, f, 0U, limit, 0U, false, reinterpret_cast<GM_ADDR>(outDw2.data()), 0U, false};

                // Pre-fill helperBuf with pre-reduced remote sum (3.0f = 16777216 - 16777216 + 3) for up to 24 tiles.
                for (uint32_t t = 0U; t < 24U; ++t) {
                    float* s = reinterpret_cast<float*>(helperBuf.data() + resultOffsetBytes + t * tileBytes);
                    std::fill(s, s + tileElems, 3.0f);
                }

                OwnerNodeHandoff nh{};
                nh.flagBase = ownerNodeLines.data();
                nh.peersTable = reinterpret_cast<GM_ADDR>(peersVec.data());
                nh.peerResultOff = resultOffsetBytes;
                nh.peerXqOff = 0ULL;
                nh.nodeBegin = 0U;
                nh.nodeCount = nodeCount;
                nh.perWorkerCap = 24U;
                nh.worker = 0U;
                nh.expectedAssist = expectedAssist;
                nh.rounds[1] = initialRound;
                nh.active = true;

                assert(!ownerGt.DrainReady(dr, 1U, true, nullptr, nullptr, 0U, true, &nh));
                assert(dr.pending == 0U && nh.activeMask == 0U);
                __gm__ uint64_t* offerPtr = reinterpret_cast<__gm__ uint64_t*>(
                    helperBuf.data() + uint64_t(kNodeHelperOfferBase) * 64ULL);
                const uint64_t offerVal = ReadGmByPassDCache(offerPtr);
                const uint64_t offerWord0 = ReadGmByPassDCache(offerPtr + 1U);
                assert(offerVal == kNodeOfferSkip);
                assert((nh.closedMask & (1U << 1U)) != 0U);
                if (expectSkip) {
                    assert(nh.rounds[1] == initialRound);
                    assert(offerWord0 == 0ULL);
                } else {
                    assert(nh.rounds[1] == initialRound + 1U);
                    const uint32_t packed = static_cast<uint32_t>(offerWord0 & 0xFFFFFFFFULL);
                    const uint32_t beginPos = (packed >> 6U) & 0x1FFFU;
                    const uint32_t endPos = (packed >> 19U) & 0x1FFFU;
                    assert(endPos > beginPos && (endPos - beginPos) == expectedTaken);
                }
                const uint32_t nc = f / 256U;
                for (uint32_t t = 0U; t < limit; ++t) {
                    const uint32_t r0 = (t / nc) * 128U, c0 = (t % nc) * 256U;
                    for (uint32_t r = r0; r < r0 + 128U; ++r)
                        for (uint32_t c = c0; c < c0 + 256U; ++c)
                            assert(outDw2[size_t(r) * f + c] == 3.0f);
                }
            };
            // Wave-1 expectedAssist=1 on nodeCount=8 -> remTotal=23, assistDenom=2 -> (23+1)/2 = 12 (50% offload).
            runBudgetProbe(1U, 8U, 0U, 24U, 12U, false);
            // Wave-1 minRemTotal=8U: remTotal=7 (limit=8U) -> skip!
            runBudgetProbe(1U, 8U, 0U, 8U, 0U, true);
            // Wave-1 expectedAssist=7 on nodeCount=2 -> remTotal=23, assistDenom=8 -> (23+7)/8 = 3 (12.5% offload).
            runBudgetProbe(7U, 2U, 0U, 24U, 3U, false);
            // Wave-2+ expectedAssist=7 -> minGate=28 > remTotal=23 -> skip!
            runBudgetProbe(7U, 8U, 1U, 24U, 0U, true);
            // Wave-2+ expectedAssist=1 -> minGate=4 <= remTotal=23, (23+1)/2=12 capped at <= 8U -> taken=8!
            runBudgetProbe(1U, 8U, 1U, 24U, 8U, false);

            for (uint32_t p = 0U; p < world; ++p) peerBases[p] = nullptr;
            symmetricBase = nullptr;
            expectedQp = -1;
            qps.qp_num = 33U;
        }
    }
    checkPackedReads(3584, 3584);
    checkPackedReads(3584, 1792);
    checkPackedDrain(0);
    checkPackedDrain(1);
    for (uint32_t matrix : {0U, 1U}) {
        const uint32_t cols = matrix ? 1792U : 3584U;
        const uint32_t row = 128, col = cols - 256, size = (row + 129)*cols;
        std::vector<uint16_t> src(size), second(size), local(size);
        for (uint32_t i = 0; i < size; ++i) {
            src[i] = i%17 ? roundBf16((float(i%251)-125.0f)/19.0f) : 0x8000;
            second[i] = roundBf16((float(i%239)-119.0f)/127.0f);
            local[i] = roundBf16((float(i%347)-173.0f)/31.0f);
        }
        GradientTiles tiles{};
        tiles.slots = 16; tiles.home = 8;
        std::vector<uint16_t> packedSrc(size), packedSecond(size);
        for (uint32_t r = 0; r < 256; ++r) for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t off = ((c / 256) * 256 + r) * 256 + c % 256;
            packedSrc[off] = src[r * cols + c];
            packedSecond[off] = second[r * cols + c];
        }
        GradientTiles::Contributors contributors{};
        contributors.ids.Set(2, 6*16+8);
        contributors.ids.Set(3, 22*16+8);
        contributors.offsets[5] = 2;
        for (bool localActive : {false, true}) for (uint32_t copies = 0; copies <= 2; ++copies) {
            contributors.offsets[6] = 2 + copies;
            auto expected = local;
            for (uint32_t r = row; r < row+128; ++r) for (uint32_t c = col; c < col+256; ++c) {
                const auto i = r*cols+c;
                float v = localActive ? expand(local[i]) : 0.0f;
                if (copies) v += expand(src[i]);
                if (copies > 1) v += expand(second[i]);
                expected[i] = roundBf16(v);
            }
            for (uint32_t mode : {0U, 1U, 2U})
            for (bool packed : {false, true}) for (bool prefetch : {false, true}) for (bool enabled : {false, true}) {
                std::memset(ub, 0xa5, sizeof(ub));
                loads.clear(); stores.clear(); events.clear();
                packedLoads = 0;
                tiles.packedPartials = packed;
                tiles.regions[6] = reinterpret_cast<GM_ADDR>(packed ? packedSrc.data() : src.data());
                tiles.regions[22] = reinterpret_cast<GM_ADDR>(packed ? packedSecond.data() : second.data());
                // Uncached, cached with the old strip code, cached with register SUM.
                tiles.indexedGuests = mode ? copies : UINT32_MAX;
                tiles.bf16RegisterSum = mode == 2U;
                Reg::registerAdds = 0;
                tiles.singleRemoteBf16 = enabled;
                tiles.prefetchRemote = prefetch;
                auto output = local;
                tiles.SumTile(contributors, 5, localActive, matrix,
                              reinterpret_cast<GM_ADDR>(output.data()), row, col, cols);
                assert(output == expected);
                for (auto& pair : live) assert(!pair[0] && !pair[1]);
                const bool whole = enabled && prefetch && (copies == 1 || (mode == 2 && copies == 2));
                assert(Reg::registerAdds == (mode == 2 && whole ? copies * 512U : 0U));
                const uint32_t rows = whole ? 128 : prefetch ? 64 : 32;
                assert(stores == std::vector<uint32_t>(128/rows, rows));
                assert(loads == std::vector<uint32_t>((copies+localActive)*128/rows, rows));
                assert(packedLoads == (packed ? copies * 128 / rows : 0U));
                if (whole) {
                    using E = HardEvent;
                    const std::vector<E> order{E::V_MTE2, E::MTE2_V, E::V_MTE3,
                                               E::MTE3_V, E::MTE3_MTE2, E::MTE3_S};
                    assert(events == order);
                }
            }
        }
    }
}
