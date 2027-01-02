// Copyright (c) 2026, Lu Lu
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_transport.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_wgrad_schedule.hpp"
#include "kernels/mega_moe/stage/mega_moe_staged_wave_backward.hpp"

namespace {
using namespace MegaMoeTrainW8A8;

int64_t AlignUpHost(int64_t value, int64_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

uint64_t HostTokenCapacity(int64_t r, int64_t e, bool internalPitch)
{
    const int64_t baseRows = AlignUpHost(r + e * 63, 64);
    const int64_t maxPow2Experts = (internalPitch && r >= 2048) ? e : 0;
    const int64_t pow2BreakRows =
        maxPow2Experts > 0 ? AlignUpHost(r + maxPow2Experts * 511, 256) : 0;
    return static_cast<uint64_t>(std::max(baseRows, pow2BreakRows));
}

void CheckBreakPow2Multiples()
{
    for (uint32_t w : {2048U, 4096U, 6144U, 8192U, 12288U, 16384U, 24576U, 32768U}) {
        assert(BreakPow2TokenPitchOffset(w, w, static_cast<uint64_t>(w) + 256ULL) == 256U);
        assert(BreakPow2TokenPitchOffset(w, w, w) == 0U);
        const uint32_t broken = w + 256U;
        assert((broken & 2047U) != 0U);
        assert(((broken / 256U) & 1U) == 1U);
        assert(BreakPow2TokenPitchOffset(broken, broken, static_cast<uint64_t>(broken) + 256ULL) == 0U);
    }
    for (uint32_t w : {0U, 64U, 256U, 1024U, 1536U, 1792U, 3072U, 5120U}) {
        assert(BreakPow2TokenPitchOffset(w, w, static_cast<uint64_t>(w) + 256ULL) == 0U);
    }

    static_assert(SharedTokenPitch(8192U, true) == 8448U);
    static_assert(SharedTokenPitch(16384U, true) == 16640U);
    static_assert(SharedTokenPitch(6144U, true) == 6400U);
    static_assert(SharedTokenPitch(8192U, false) == 8192U);
    static_assert(SharedTokenPitch(16384U, false) == 16384U);
    assert(SharedTokenPitch(4096U, true) == 4352U);
    assert(SharedTokenPitch(1024U, true) == 1024U);
}

void CheckInitExpertPitchSimulation(int64_t r, uint32_t e, const std::vector<uint32_t>& rows)
{
    assert(rows.size() == e);
    const uint64_t tokenCapacity = HostTokenCapacity(r, static_cast<int64_t>(e), true);
    uint32_t padSum = 0U;
    std::vector<uint32_t> begins(e + 1U, 0U);
    for (uint32_t i = 0U; i < e; ++i) {
        padSum += (rows[i] + 63U) / 64U * 64U;
        begins[i + 1U] = padSum;
    }
    uint32_t extra = 0U;
    for (uint32_t i = 0U; i < e; ++i) {
        const uint32_t width = begins[i + 1U] - begins[i];
        begins[i] += extra;
        uint32_t add = (0U - width) & 255U;
        assert(uint64_t(padSum) + extra + add <= tokenCapacity);
        const uint32_t expectedBreak =
            ((width + add) >= 2048U && ((width + add) & 2047U) == 0U) ? 256U : 0U;
        const uint32_t brk = BreakPow2TokenPitchOffset(width + add, uint64_t(padSum) + extra + add, tokenCapacity);
        assert(brk == expectedBreak);
        add += brk;
        extra += add;
    }
    begins[e] += extra;
    assert(begins[e] <= tokenCapacity);
    for (uint32_t i = 0U; i < e; ++i) {
        const uint32_t pitch = begins[i + 1U] - begins[i];
        assert((begins[i] % 256U) == 0U);
        assert((pitch % 256U) == 0U);
        if (pitch >= 2048U) assert((pitch & 2047U) != 0U);
    }
}

void CheckSplitAndRotationHelpers()
{
    static_assert(UseDualNWeightTile(256U, 256U, 1024U));
    static_assert(UseDualNWeightTile(256U, 256U, 4096U));
    static_assert(!UseDualNWeightTile(256U, 256U, 8192U));
    static_assert(!UseDualNWeightTile(256U, 256U, 16384U));
    static_assert(!UseDualNWeightTile(256U, 128U, 1024U));
    static_assert(!UseDualNWeightTile(256U, 128U, 992U));
    static_assert(StandaloneDw1SplitTail(784U, 32U) == 16U);
    static_assert(StandaloneDw1SplitTail(392U, 32U) == 8U);
    static_assert(StandaloneDw1SplitTail(384U, 32U) == 0U);
    static_assert(SharedDw1SplitTail(392U, 784U, 32U) == 0U);
    static_assert(Dw1RotationPhase(392U, 6U, 32U) == 16U);
    static_assert(Dw1RotationPhase(192U, 4U, 32U) == 0U);
}

void CheckEp64DyStripeCoverage()
{
    struct FakeArgs {
        uint32_t world = 64U;
        uint32_t ranksPerNode = 8U;
        uint32_t udmaStages = MegaMoeTransport::BackwardDispatch | MegaMoeTransport::kW8A8UdmaTuning |
                              MegaMoeTransport::kW8A8UdmaSchedule;
    } args;
    constexpr uint32_t workers = 32U;
    const std::vector<std::vector<uint32_t>> cases = {
        {6144U, 8192U, 4097U, 12288U, 2048U, 2049U, 0U, 6144U, 4096U, 8192U, 4096U, 4294U},
        {1793U, 0U, 333U, 257U, 512U, 1U, 129U, 255U, 0U, 4096U, 300U, 777U},
    };
    for (const auto& counts : cases) {
        uint32_t total = 0U;
        for (uint32_t m : counts) total += m;
        std::vector<uint32_t> load(workers, 0U);
        std::vector<uint8_t> seen(total, 0U);
        uint32_t base = 0U, tiles = 0U;
        for (uint32_t e = 0U; e < counts.size(); ++e) {
            const uint32_t m = counts[e];
            if (!m) continue;
            const uint32_t nt = (m + 255U) / 256U;
            const uint32_t chunk = (nt > 3U) ? (nt / 3U) : 1U;
            MegaMoeImpl::StagedBackwardWavePlan<256U> plan(m, 3584U, workers, (e * 137U) % m, tiles, chunk);
            std::vector<uint32_t> ready(nt, 0U);
            for (uint32_t w = 0U; w < workers; ++w) {
                const uint32_t lane =
                    MegaMoeTransport::W8A8GetSourceWorker(args, w, workers, MegaMoeTransport::BackwardDispatch);
                assert(lane == (w ^ 4U));
                uint32_t prevOrd = 0U;
                plan.ForEachDyStripe(base, lane, workers, [&](uint32_t row, uint32_t first, uint32_t count) {
                    assert(count > 0U && count <= 128U);
                    assert(row % 256U == 0U && first >= row && first + count <= m && first + count <= row + 256U);
                    const uint32_t ord = plan.VisitOrdinal(row / 256U);
                    assert(ord >= prevOrd);
                    prevOrd = ord;
                    for (uint32_t i = 0U; i < count; ++i) assert(!seen[base + first + i]++);
                    ready[row / 256U] += count;
                    load[w] += count;
                });
            }
            for (uint32_t t = 0U; t < nt; ++t) {
                assert(ready[t] == std::min(256U, m - t * 256U));
            }
            base += m;
            tiles += nt;
        }
        assert(static_cast<uint32_t>(std::count(seen.begin(), seen.end(), 1U)) == total);
        const auto bounds = std::minmax_element(load.begin(), load.end());
        assert(*bounds.second - *bounds.first <= 128U);
    }
}

void CheckEarlyDw2NonSharedTailCeiling()
{
    constexpr uint32_t workers = 32U;
    auto earlyDw2NonSharedTail = [&](bool balanceMap, bool sharedHome, uint32_t e, uint32_t experts,
                                     uint32_t hotExpert, uint32_t rows, uint32_t jobs, uint32_t h,
                                     uint32_t f) -> uint32_t {
        if (balanceMap && (e >= experts / 2U || sharedHome)) return 0U;
        if (!balanceMap && e + 1U == experts && hotExpert == UINT32_MAX) return 0U;
        if (e == hotExpert || rows < 4096U || jobs <= workers || ((h | f) & 255U) != 0U) return 0U;
        return StandaloneDw1SplitTail(jobs, workers);
    };
    // Shared homes, guests, hot experts, rows < 4096U, and small shapes keep tail=0.
    assert(earlyDw2NonSharedTail(true, true, 0U, 12U, UINT32_MAX, 4096U, 392U, 7168U, 3584U) == 0U);
    assert(earlyDw2NonSharedTail(true, false, 6U, 12U, UINT32_MAX, 4096U, 392U, 7168U, 3584U) == 0U);
    assert(earlyDw2NonSharedTail(true, false, 1U, 12U, 1U, 4096U, 392U, 7168U, 3584U) == 0U);
    assert(earlyDw2NonSharedTail(true, false, 1U, 12U, UINT32_MAX, 4095U, 392U, 7168U, 3584U) == 0U);
    assert(earlyDw2NonSharedTail(true, false, 1U, 12U, UINT32_MAX, 4096U, 16U, 1024U, 1024U) == 0U);

    // Case 1 non-shared home expert (rows >= 4096U): H=7168 (28), I=3584 (14) -> jobs = 392, tail = 8, firstSplit = 384, end = 400.
    constexpr uint32_t h = 7168U, f = 3584U, jobs = 392U;
    const uint32_t tail = earlyDw2NonSharedTail(true, false, 1U, 12U, UINT32_MAX, 4096U, jobs, h, f);
    assert(tail == 8U);
    const uint32_t firstSplit = jobs - tail;
    const uint32_t end = jobs + tail;
    assert(firstSplit == 384U && end == 400U);

    // Simulate CanBorrowDw2 + TryStripedDw2 retiring a rank-mixed prefix < firstSplit, then
    // ComputeEarlyDw2 finishing remaining full tiles + 2*tail N128 halves cleanly.
    for (uint32_t borrowSteps : {0U, 5U, 12U}) {
        std::vector<uint32_t> fullSeen(jobs, 0U);
        std::vector<uint32_t> halfSeen(tail * 2U, 0U);
        for (uint32_t block = 0U; block < workers; ++block) {
            const uint32_t firstJob = block;
            uint32_t dw2Job = firstJob;
            for (uint32_t s = 0U; s < borrowSteps && dw2Job < firstSplit; ++s) {
                ++fullSeen[dw2Job];
                dw2Job += workers;
            }
            const bool partial = (dw2Job != firstJob);
            uint32_t stripedMask = 0U;
            if (!partial) {
                uint32_t bit = 1U;
                for (uint32_t j = firstJob; j < firstSplit; j += workers, bit <<= 1U) {
                    if (((j / workers + block) & 1U) == 0U || (block >= 16U)) {
                        ++fullSeen[j];
                        stripedMask |= bit;
                    }
                }
            }
            // ComputeEarlyDw2 skips only while (done && first < firstSplit), never skips when tail != 0U.
            const bool completed = (tail == 0U) && stripedMask != 0U;
            assert(!completed);
            uint32_t first = dw2Job;
            uint32_t done = stripedMask;
            while (done && first < firstSplit) {
                if (!(done & 1U)) ++fullSeen[first];
                done >>= 1U;
                first += workers;
            }
            for (uint32_t j = first; j < end; j += workers) {
                if (j < firstSplit) {
                    ++fullSeen[j];
                } else {
                    const uint32_t rel = j - firstSplit;
                    assert(rel < tail * 2U);
                    ++halfSeen[rel];
                }
            }
        }
        for (uint32_t j = 0U; j < firstSplit; ++j) assert(fullSeen[j] == 1U);
        for (uint32_t j = firstSplit; j < jobs; ++j) assert(fullSeen[j] == 0U);
        for (uint32_t hIdx = 0U; hIdx < tail * 2U; ++hIdx) assert(halfSeen[hIdx] == 1U);
    }

    // Regression: CanBorrowDw2 advances dw2DonorVisit_ past visit (visit < dw2DonorVisit_) after borrowing
    // all [0, firstSplit) tiles; ComputeEarlyDw2 must still execute all 16 [384, 400) N128 halves via
    // tailFirst + hasTailFromBorrowed with 0 skipped and 0 duplicated.
    for (uint32_t phaseShift : {0U, 8U, 16U, 24U}) {
        std::vector<uint32_t> fullSeen(jobs, 0U);
        std::vector<uint32_t> halfSeen(tail * 2U, 0U);
        constexpr uint32_t visit = 1U;
        for (uint32_t block = 0U; block < workers; ++block) {
            const uint32_t firstJob = (block + phaseShift) % workers;
            // Core borrowed ALL full tiles < firstSplit, so dw2DonorVisit_ > visit (e.g. 2U).
            uint32_t dw2DonorVisit = 2U;
            uint32_t dw2Job = firstJob;
            while (dw2Job < firstSplit) {
                ++fullSeen[dw2Job];
                dw2Job += workers;
            }
            // ComputeEarlyDw2 arrives at visit < dw2DonorVisit.
            const bool partial = (visit == dw2DonorVisit) && (dw2Job != firstJob);
            assert(!partial);
            const uint32_t tailFirst =
                firstJob < firstSplit
                    ? firstJob + ((firstSplit - firstJob + workers - 1U) / workers) * workers
                    : firstJob;
            const bool hasTailFromBorrowed = (visit < dw2DonorVisit) && (tail != 0U) && (tailFirst < end);
            const bool hasWork = (visit >= dw2DonorVisit) && (!partial || dw2Job < end);
            assert(!hasWork);
            assert(hasTailFromBorrowed == (firstJob < tail * 2U));
            if (hasTailFromBorrowed) {
                for (uint32_t j = tailFirst; j < end; j += workers) {
                    assert(j >= firstSplit && j < end);
                    ++halfSeen[j - firstSplit];
                }
            }
        }
        for (uint32_t j = 0U; j < firstSplit; ++j) assert(fullSeen[j] == 1U);
        for (uint32_t j = firstSplit; j < jobs; ++j) assert(fullSeen[j] == 0U);
        for (uint32_t hIdx = 0U; hIdx < tail * 2U; ++hIdx) assert(halfSeen[hIdx] == 1U);
    }
}
}  // namespace

int main()
{
    CheckBreakPow2Multiples();
    CheckSplitAndRotationHelpers();

    // Case 1 EP=64 epr=6 (e=12): balanced 2048, 4096, 6144, 8192, 12288, 16384, 24576
    for (uint32_t perExpert : {2048U, 4096U, 6144U, 8192U, 12288U, 16384U, 24576U}) {
        CheckInitExpertPitchSimulation(6LL * perExpert, 12U,
                                       {perExpert, perExpert, perExpert, perExpert, perExpert, perExpert,
                                        0U, 0U, 0U, 0U, 0U, 0U});
    }
    // Worst-case unaligned rows (1793 -> rounds up to 2048 -> +256 = 2304, +511 per expert)
    CheckInitExpertPitchSimulation(12LL * 1793LL, 12U, std::vector<uint32_t>(12U, 1793U));
    CheckInitExpertPitchSimulation(32LL * 1793LL, 32U, std::vector<uint32_t>(32U, 1793U));
    // Mixed skewed Case 1 EP=64 mv=0.2 / mv=3 shapes
    CheckInitExpertPitchSimulation(65536LL, 12U,
                                   {6144U, 8192U, 4097U, 12288U, 2048U, 2049U, 6144U, 4096U, 8192U, 4096U, 4096U, 4294U});
    CheckEp64DyStripeCoverage();
    CheckEarlyDw2NonSharedTailCeiling();

    std::cout << "wgrad_schedule_test passed\n";
    return 0;
}
