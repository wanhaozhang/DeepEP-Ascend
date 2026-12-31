// Verify that peer payloads, local dY and remote relay slots do not overlap.
#include "common/mega_moe_bf16_x_relay.hpp"
#include "common/mega_moe_bf16_training.hpp"
#include "mega_moe_bf16_tiling.hpp"
#include "stage/mega_moe_staged_wave_backward.hpp"
#include <algorithm>
#include <array>
#include <random>
#include "common/mega_moe_workspace_backward.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace MegaMoeBF16Impl;

static void CheckLayout(uint32_t world, uint32_t width, uint32_t rows, uint32_t experts)
{
    constexpr uint32_t hidden = 1536;
    const uint64_t plane = uint64_t(rows) * hidden * 2;
    static_assert(UseWholeRowTopkGrad(kSaveNone, hidden));
    static_assert(UseRecomputeDhpRowReady(kSaveNone, hidden));
    static_assert(!UseGmForBackwardDataGrad(kSaveNone));
    const BackwardWorkspaceLayout ws(experts, 151552, hidden, hidden * 2, 0, kSaveNone, 64);
    assert(ws.recompute && !ws.gmDataGrad);
    assert(ws.dxReadyOffset + experts * 64 <= ws.totalBytes);
    const CompactTokenCountExchangeLayout counts(world, experts, UseCompactTokenCountExchange(world, experts));
    for (uint32_t weightBytes : {2U, 4U}) {
        const PeerPayloadLayout original(counts.payloadOffset, rows, hidden, 16, weightBytes);
        assert(original.routeIndexOffset == counts.payloadOffset + plane);
        // Direct dispatch needs no proxy even with a known multi-node topology.
        // Conversely, a forward-only relay must not allocate the backward dY plane.
        for (bool replay : {false, true}) {
            const PeerPayloadLayout selected(counts.payloadOffset, rows, hidden, 16, weightBytes, replay);
            assert(selected.totalBytes == original.totalBytes + (replay ? plane : 0));
            for (bool relay : {false, true}) {
                const Bf16Training::Window reserved(selected.totalBytes, world, relay ? width : 0, plane);
                const bool enabled = relay && width && width < world;
                const auto offset = enabled ? AlignUp(selected.totalBytes, kAlignment512) : 0;
                assert(reserved.relayBase == offset);
                assert(reserved.totalBytes == (enabled ? offset + world / width * plane : selected.totalBytes));
            }
        }
        const PeerPayloadLayout payload(counts.payloadOffset, rows, hidden, 16, weightBytes, true);
        assert(payload.totalBytes == original.totalBytes + plane);
        assert(payload.routeIndexOffset >= counts.payloadOffset + 2 * plane);
        const Bf16Training::Window window(payload.totalBytes, world, width, plane);
        const bool cross = width && width < world;
        const auto base = window.relayBase;
        assert(base == (cross ? AlignUp(payload.totalBytes, kAlignment512) : 0));
        assert(window.totalBytes == (cross ? base + world / width * plane : payload.totalBytes));
        if (rows == 8192 && width == 8) {
            assert(window.totalBytes - original.totalBytes == (world == 8 ? 1 : 1 + world / width) * (24ULL << 20));
        }
        for (uint32_t dst = 0; dst < world; ++dst) {
            const auto layout = Bf16XRelay::MakeLayout(base, dst, world, width);
            for (uint32_t src = 0; src < world; ++src) {
                assert(layout.Remote(src) == (cross && src / width != dst / width));
                if (!layout.Remote(src)) continue;
                assert(layout.Proxy(src) == dst / width * width + src % width);
                const uint64_t offset = layout.Offset(src, plane);
                assert(offset >= payload.totalBytes && offset + plane <= window.totalBytes);
                assert(offset == base + src / width * plane);
            }
        }
    }
}

static void CheckDw()
{
    std::mt19937 rng(314);
    for (uint32_t slots = 2; slots <= kMaxLocalExperts; slots += 2) {
        for (uint32_t sample = 0; sample < 32; ++sample) {
            std::array<uint32_t, kMaxLocalExperts + 1> cost{}, starts{};
            for (uint32_t i = 0; i < slots; ++i) cost[i] = sample ? rng() % 257U : 0;
            const auto original = cost;
            starts.fill(0xffffffffU);
            cost[slots] = 0xffffffffU;
            Bf16Training::PlanDw(slots, cost.data(), starts.data());
            for (uint32_t i = 0; i < slots; ++i) {
                assert(cost[i] == 0);
                if (!original[i]) {
                    assert(starts[i] == 0xffffffffU);
                    continue;
                }
                const auto dw1 = starts[i] & 255U, dw2 = starts[i] >> 8U;
                assert(dw1 < 32U && dw1 % 8U == 0U);
                assert(dw2 < 32U && dw2 % 4U == 0U);
            }
            assert(cost[slots] == 0xffffffffU && starts[slots] == 0xffffffffU);
        }
    }
}

// An interrupted core resumes at its own first uncomputed tile, including zero-work cores.
static void CheckDw2Prefixes()
{
    std::mt19937 rng(27);
    for (uint32_t cores : {16U, 28U, 32U}) {
        for (uint32_t hidden : {256U, 1536U, 3072U}) {
            const Dw2TilePlan plan(hidden, hidden + 256);
            uint32_t start = 0;
            for (uint32_t e = 0; e < kMaxLocalExperts; ++e) {
                if (e % 5 == 0) continue;
                if (e % 2 == 0) start = rng() % cores;
                std::vector<unsigned> visits(plan.total);
                for (uint32_t core = 0; core < cores; ++core) {
                    const auto count = plan.Owned(core, start, cores);
                    const auto first = plan.First(core, start, cores);
                    const auto done = rng() % (count + 1U);
                    for (uint32_t j = 0; j < done; ++j) ++visits.at(first + j * cores);
                    for (uint32_t j = first + done * cores; j < plan.total; j += cores) ++visits.at(j);
                }
                for (auto visitsPerTile : visits) assert(visitsPerTile == 1U);
                start = plan.NextStart(start, cores);
            }
        }
    }
}

static void CheckShapes()
{
    using namespace Bf16Training;
    static_assert(ExpertBackwardStages(1) == kMegaMoeBf16BalanceSwiglu);
    static_assert(ExpertBackwardStages(2) == kMegaMoeBf16BalanceDw);
    static_assert(ExpertBackwardStages(4) == kMegaMoeBf16ExpertDx);
    static_assert(!ValidExpertBackwardMask(-1) && !ValidExpertBackwardMask(0) && !ValidExpertBackwardMask(64));
    static_assert(!ValidExpertBackwardMask(128 | 4));
    for (uint32_t mask = 1; mask <= kExpertBackwardStageMask; ++mask) {
        assert(ValidExpertBackwardMask(mask) == (mask < 8 || (mask & 4U) != 0));
        const auto stages = ExpertBackwardStages(mask);
        assert(bool(stages & kMegaMoeBf16JointPublish) == bool(mask & 8U));
        assert(bool(stages & kMegaMoeBf16EarlyDw2) == bool(mask & 16U));
        assert(bool(stages & kMegaMoeBf16EarlyReplicaDw1) == bool(mask & 32U));
        assert(bool(stages & kMegaMoeBf16PriorityDw1) == bool(mask & 64U));
        assert(bool(stages & kMegaMoeBf16ExpertDx) == bool(mask & 4));
        assert(bool(stages & kMegaMoeBf16BalanceDw) == bool(mask & 2));
        assert(bool(stages & kMegaMoeBf16BalanceSwiglu) == bool(mask & 1));
        assert(!(stages & (kMegaMoeBf16SourceReplay | kMegaMoeBf16XRelay | kMegaMoeBf16ClearBwdControl)));
    }
    static_assert(UsePairedTails(72, 36, 32));
    static_assert(!UsePairedTails(72, 36, 16));
    static_assert(!UsePairedTails(128, 64, 32));
    static_assert(!FitsExpertDx(3584, 1792));
    static_assert(FitsExpertDx(1536, 1536));
    static_assert(FitsExpertDx(1024, 1792));
    static_assert(!FitsExpertDx(1024, 16640));
    // Every packed dX slice must fit its own Gate rows, including uneven and empty experts.
    for (uint32_t h : {256U, 1024U, 1536U, 2048U, 3584U, 8192U, 16384U}) {
        for (uint32_t f : {256U, 1536U, 1792U, 2048U, 4096U, 8192U, 16384U}) {
            if (!FitsExpertDx(h, f)) continue;
            uint64_t start = 0;
            for (uint32_t rows : {1U, 0U, 255U, 256U, 1023U, 65536U}) {
                assert(start * f + uint64_t(rows) * h <= (start + rows) * f);
                start += rows;
            }
        }
        for (uint32_t available : {56U << 10U, 64U << 10U}) {
            for (uint32_t indexBytes : {128U, 256U}) {
                const auto cols = std::min(h, ReplayColumns(available, indexBytes));
                assert(cols && cols % 32U == 0U);
                assert(4U * cols + indexBytes + kWqeScratchBytes <= available);
            }
        }
        for (uint32_t topk = 1; topk <= 32U; ++topk) {
            for (uint32_t row : {0U, 1U, 63U, 16383U, 65535U}) {
                for (uint32_t slot = 0; slot < topk; ++slot) assert(TokenIndex(row * topk + slot, topk) == row);
            }
            for (uint32_t tokens : {1U, 257U, 8192U, 65536U}) {
                const uint64_t plane = uint64_t(tokens) * h * 2U;
                PeerPayloadLayout payload(512, tokens, h, topk, 4, true);
                assert(payload.routeIndexOffset >= 512U + 2U * plane);
                for (uint32_t width : {2U, 4U, 8U, 16U}) {
                    Window layout(payload.totalBytes, 64, width, plane);
                    assert(layout.relayBase >= payload.totalBytes);
                    assert(layout.totalBytes - layout.relayBase == (64U / width) * plane);
                }
            }
        }
    }
}

// Model the scalar producer writing a full WQE while later token IDs are still live.
// H=256 leaves just 1024 bytes in the two X slots, less than one 32-entry batch.
static void CheckDispatchScratch()
{
    using namespace Bf16Training;
    constexpr uint32_t batch = 64;
    for (uint32_t hidden : {256U, 512U, 1536U}) {
        const Wave::DispatchScratch ub(hidden, batch);
        const uint32_t end = ub.weightBase + Wave::kWeightUbBytes;
        assert(ub.weightBase == ub.base + 2U * ub.slotElements * kBf16Bytes);
        assert(ub.wqeBase >= ub.weightBase + batch * sizeof(int32_t));
        assert(ub.wqeBase % kWqeBytes == 0 && ub.wqeBase + kWqeScratchBytes <= end);
        std::vector<uint32_t> data(end / sizeof(uint32_t));
        auto* ids = data.data() + ub.weightBase / sizeof(uint32_t);
        auto* work = data.data() + ub.wqeBase / sizeof(uint32_t);
        for (uint32_t rows : {1U, 16U, 17U, 19U, 31U, 32U, 33U, 63U, 64U}) {
            for (bool proxy : {false, true}) {
                for (uint32_t i = 0; i < rows; ++i) ids[i] = 2U * i + 1U;
                uint32_t queued = 0;
                auto post = [&](uint32_t row, uint32_t token, uint32_t count, bool submit) {
                    assert(count == 1U && token == 2U * row + 1U && queued < kWqeBatch);
                    constexpr uint32_t words = kWqeBytes / sizeof(uint32_t);
                    std::fill_n(work + queued * words, words, 0xffffffffU);
                    queued = submit ? 0U : queued + 1U;
                };
                if (proxy) {
                    Bf16XRelay::GatherRuns(rows, [&](uint32_t i) { return ids[i]; }, post);
                } else {
                    for (uint32_t i = 0; i < rows; ++i) post(i, ids[i], 1U, queued + 1U == kWqeBatch || i + 1U == rows);
                }
                assert(queued == 0U);
                for (uint32_t i = 0; i < rows; ++i) assert(ids[i] == 2U * i + 1U);
            }
        }
    }
}

static void CheckReplayScratch()
{
    for (uint32_t rows : {1U, 257U, 8192U, 151552U}) {
        for (uint32_t ffn : {256U, 1536U, 2048U, 3072U, 7168U}) {
            for (uint32_t mode : {kSaveNone, kSaveBf16, kSaveMxFp8}) {
                for (uint32_t hidden : {256U, 1536U, 4096U}) {
                    const BackwardWorkspaceLayout original(16, rows, hidden, 2 * ffn, 16, mode, 64);
                    const BackwardWorkspaceLayout replay(16, rows, hidden, 2 * ffn, 16, mode, 64, 0, true);
                    assert(original.replayHpBytes == 0 && original.replayTailBytes == 0);
                    if (mode == kSaveNone) {
                        const uint64_t plane = AlignUp(uint64_t(rows) * 2 * ffn, 512);
                        assert(replay.replayHpBytes == plane && replay.hpOffset == 0);
                        assert(replay.dzOffset == 0 && replay.dpOffset >= plane * 2);
                        assert(replay.recomputeUpOffset + plane == replay.replayTailBytes);
                    } else {
                        assert(replay.replayHpBytes == 0 && replay.replayTailBytes == 0);
                        assert(replay.hpOffset == original.hpOffset);
                    }
                    const uint64_t outside = replay.replayTailBytes + replay.replayHpBytes;
                    assert(original.controlOffset == replay.controlOffset + outside);
                    assert(original.totalBytes == replay.totalBytes + outside);
                    assert(original.ownerAssistOffset == replay.ownerAssistOffset + outside);
                    assert(replay.ownerAssistOffset % 64U == 0U);
                    assert(replay.ownerAssistOffset > replay.dxReadyOffset);
                    assert(replay.totalBytes >=
                           replay.ownerAssistOffset + 32ULL * (2 + 2 * MegaMoeBalance::kMaxHomeExperts) * 64U);
                }
            }
        }
    }
}

int main()
{
    CheckDispatchScratch();
    CheckReplayScratch();
    CheckShapes();
    CheckDw2Prefixes();
    for (uint32_t world : {8U, 16U, 32U, 64U, 128U})
        for (uint32_t width : {0U, 4U, 8U, world})
            for (uint32_t rows : {1U, 4096U, 8191U, 8192U, 65536U})
                for (uint32_t slots : {8U, 16U, 32U, 64U})
                    if (world * slots <= kMaxTotalExperts) CheckLayout(world, width, rows, slots);
    CheckDw();
    std::cout << "EP8/16/32/64/128 peer layouts and 1024 dW schedules passed\n";
}
