// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_CUBE_HD __host_aicore__
#else
#define MEGAMOE_CUBE_HD
#endif

namespace MegaMoeTrainW8A8 {

constexpr uint32_t kOwnerDxBatch = 4U;
static_assert(kOwnerDxBatch == 2 || kOwnerDxBatch == 4 || kOwnerDxBatch == 8);
// Only the extra ready queue uses one bit per physical slot and per
// worker-local tile. The regular drain has neither restriction.
MEGAMOE_CUBE_HD constexpr uint32_t LowBits(uint32_t count)
{
    return count >= 32U ? UINT32_MAX : (1U << count) - 1U;
}
MEGAMOE_CUBE_HD constexpr bool FitsReadyQueue(uint32_t cubes, uint32_t slots, uint32_t h, uint32_t f)
{
    return cubes == 32U && slots && slots <= 32U && h && f && !(h % 256U) && !(f % 256U) &&
           h / 256U < 2U * cubes && f / 256U < 2U * cubes &&
           2ULL * (h / 256U) * (f / 256U) <= 32U * cubes;
}

// DxStart rotates over the cumulative row groups of all nonempty slots.
// Avoid assigning the six largest-K dW remainders to the extra dX workers.
// Rotate the whole permutation together, preserving the dW1/dW2 pairing.
constexpr uint32_t kLargeGuestRows = 32U * 256U;
MEGAMOE_CUBE_HD constexpr uint32_t GuestWeightPhase(uint32_t groups, uint32_t largestGuest, uint32_t columns)
{
    const uint32_t tail = (groups * columns) % 32U;
    return largestGuest >= kLargeGuestRows && tail <= 26U ? tail : 0U;
}

// Bits are relative to the first job in this worker's range. Advance the
// cursor exactly once per issued tile, including the look-ahead for prefetch.
struct PendingTiles {
    uint32_t retired;

    MEGAMOE_CUBE_HD constexpr uint32_t Next(uint32_t job, uint32_t step)
    {
        while (retired & 1U) {
            job += step;
            retired >>= 1U;
        }
        retired >>= 1U;
        return job;
    }
};

// First job is always a rotation of [0, 32), so job / 32 is private to
// this Cube, even when adjacent experts start on different Cubes.
MEGAMOE_CUBE_HD constexpr uint32_t OwnedTileMask(uint32_t first, uint32_t jobs)
{
    return first < jobs ? LowBits((jobs - first + 31U) / 32U) : 0U;
}

// Each Cube has a single monotonically increasing local prefix. When priority
// work drains, the regular dW1 queue takes over at this exact expert and tile.
struct LocalDw1Cursor {
    uint32_t expert = 0, job = UINT32_MAX, xReady = 0;

    MEGAMOE_CUBE_HD constexpr void NextExpert()
    {
        ++expert;
        job = UINT32_MAX;
        xReady = 0;
    }

    MEGAMOE_CUBE_HD constexpr void RetireTile(uint32_t tiles)
    {
        job += 32U;
        if (job >= tiles) NextExpert();
    }

    MEGAMOE_CUBE_HD constexpr uint32_t Resume(uint32_t slot, uint32_t first) const
    {
        return slot == expert && job != UINT32_MAX ? job : first;
    }
};

// Rotation only changes which Cube owns a tile. The owner/guest handoffs
// have a separate, fixed-size schedule and must not inherit this predicate.
MEGAMOE_CUBE_HD constexpr bool FitsWeightRotation(uint32_t cubes, uint32_t h, uint32_t f)
{
    if (cubes != 32U || h % 256U || f % 256U) return false;
    // Rotate any shape whose per-expert dW2 tile count leaves a non-zero remainder on 32 Cubes.
    return ((h / 256U) * (f / 256U)) % cubes != 0U;
}

// dW2 and dW1 have respectively 2 and 4 extra 256x256 tiles on 32 Cubes.
// Give the five largest padded K values separate groups of six. Traverse
// backwards from Cube 31 for the next five, pairing smaller K with larger K.
MEGAMOE_CUBE_HD constexpr uint32_t WeightStart200B(uint32_t cube, uint32_t order, bool dw1)
{
    const uint32_t phase = order % 10U;
    const uint32_t offset = (phase < 5 ? 6U * phase : 56U - 6U * phase) + (dw1 ? 2U : 0U);
    return (cube + 32U - offset) % 32U;
}

// Generalized cube-start rotation for any non-zero dW2 remainder on 32 Cubes.
// Preserves WeightStart200B bit-for-bit when dw2Rem == 2; for other shapes
// (e.g. rem=8 on Case 1, rem=16, 20, 24), steps by (dw2Rem + dw1Rem) mod 32
// and mirrors every second full cycle so heavy-K experts pair with light-K
// experts instead of stacking remainders on the same low-index Cubes.
MEGAMOE_CUBE_HD constexpr uint32_t WeightStartForShape(uint32_t cube, uint32_t order, bool dw1, uint32_t dw2Rem)
{
    if (dw2Rem == 2U) return WeightStart200B(cube, order, dw1);
    if (dw2Rem == 8U) {
        // For rem=8 (Case 1: dW2=392%32=8, dW1=784%32=16), interleave quadrants
        // {0, 16, 8, 24} and mirror across 8-expert cycles so order=0 and order=1
        // are disjoint complements on both dW2 (8..15 vs 24..31 / 0..7 vs 16..23)
        // and dW1 (8..23 vs 24..31,0..7) rather than double-stacking Cubes 8..15.
        constexpr uint32_t kRem8Base[4] = {0U, 16U, 8U, 24U};
        const uint32_t phase = order % 8U;
        const uint32_t base = kRem8Base[phase < 4U ? phase : (7U - phase)];
        const uint32_t offset = (base + (dw1 ? 8U : 0U)) % 32U;
        return (cube + 32U - offset) % 32U;
    }
    const uint32_t step = (3U * dw2Rem) % 32U;
    uint32_t effective = order;
    if (step != 0U) {
        const uint32_t lsb = step & (~step + 1U);
        const uint32_t period = 32U / lsb;
        if (period <= 16U) {
            const uint32_t doublePeriod = 2U * period;
            const uint32_t phase = order % doublePeriod;
            effective = phase < period ? phase : (doublePeriod - 1U - phase);
        }
    }
    const uint32_t offset = (effective * step + (dw1 ? dw2Rem : 0U)) % 32U;
    return (cube + 32U - offset) % 32U;
}

// Cumulative dX tile rotation for shapes without weight remainder rotation
// (e.g. Case 2 H=6144, F=2048 where Dw2Jobs=192 % 32 == 0). Distributes
// per-expert dX M*N remainder waves evenly across all Cubes instead of
// stacking every expert's tail onto Cubes 0..23.
MEGAMOE_CUBE_HD constexpr uint32_t DxRemainderStart(uint32_t cube, uint32_t cubes, uint32_t priorDxTiles)
{
    return cubes ? (cube + cubes - (priorDxTiles % cubes)) % cubes : cube;
}

// Partition 32B-aligned replica weight GET payload across active QPs in
// [0, activeWorkers), shifting traffic (3:1 ratio) off 24:8 narrow-plane QPs
// ((qp & 3U) == 3U) in multi-node runs so the narrow QP never becomes the tail.
struct UdmaWeightSlice {
    uint32_t offset;
    uint32_t bytes;
};

MEGAMOE_CUBE_HD constexpr uint32_t WidePlaneQpWeight(uint32_t qp, bool avoidNarrow)
{
    return (avoidNarrow && (qp & 3U) == 3U) ? 1U : 3U;
}

MEGAMOE_CUBE_HD constexpr UdmaWeightSlice WeightedUdmaSlice(
    uint32_t totalBytes, uint32_t activeWorker, uint32_t activeWorkers,
    uint32_t firstWorker, uint32_t workers, uint32_t qpBase, bool avoidNarrow)
{
    if (!activeWorkers || !workers || activeWorker >= activeWorkers) return {0U, 0U};
    const uint32_t blocks = totalBytes / 32U;
    if (!avoidNarrow || activeWorkers < 2U) {
        const uint32_t base = blocks / activeWorkers, extra = blocks % activeWorkers;
        const uint32_t off = (activeWorker * base + (activeWorker < extra ? activeWorker : extra)) * 32U;
        const uint32_t cnt = (base + uint32_t(activeWorker < extra)) * 32U;
        return {off, cnt};
    }
    uint32_t totalW = 0U, prefixW = 0U, myW = 0U;
    for (uint32_t i = 0U; i < activeWorkers; ++i) {
        const uint32_t w = WidePlaneQpWeight(qpBase + ((firstWorker + i) % workers), true);
        if (i < activeWorker) prefixW += w;
        else if (i == activeWorker) myW = w;
        totalW += w;
    }
    const uint32_t beginBlk = static_cast<uint32_t>((uint64_t(blocks) * prefixW) / totalW);
    const uint32_t endBlk = static_cast<uint32_t>((uint64_t(blocks) * (prefixW + myW)) / totalW);
    return {beginBlk * 32U, (endBlk - beginBlk) * 32U};
}

// The owner and the two recipients must decide before any dW1 borrowing.
// Compare a worker's full rounds of remote FP32 half-tile reads to the
// largest new MXFP8 A/B read (including scales) on either recipient.
// Both quantities have a common factor 2 * 256 bytes.
MEGAMOE_CUBE_HD constexpr bool ShouldShareDw1(uint32_t cubes, uint32_t lanes, uint32_t guests,
                                              uint32_t jobs, uint32_t k, bool tsRsgActive = false)
{
    if (!cubes || lanes >= cubes || 2U * (cubes - lanes) > lanes || guests == UINT32_MAX ||
        !guests || !k || jobs < cubes) return false;
    if (tsRsgActive && jobs >= 512U && k >= 6144U) return false;
    const uint32_t effGuests = (tsRsgActive && k >= 6144U) ? 1U : guests;
    const uint32_t remote = (jobs / cubes + (2U * jobs) / cubes) * 256U;
    const uint32_t extra = (jobs + 2U * cubes - 1U) / (2U * cubes);
    return uint64_t(effGuests) * remote * 2ULL > 3ULL * uint64_t(extra) * (k + k / 32U);
}

struct Dw1ShareRange {
    uint32_t begin, end;
};

MEGAMOE_CUBE_HD constexpr Dw1ShareRange Dw1Share(uint32_t cube, uint32_t first, uint32_t jobs,
                                                 uint32_t cubes, uint32_t lanes)
{
    if (!cubes || lanes >= cubes) return {jobs, jobs};
    const uint32_t donors = cubes - lanes;
    if (2U * donors > lanes || cube >= 2U * donors) return {jobs, jobs};
    const uint32_t owner = lanes + cube % donors;
    const uint32_t start = (first + owner - cube) % cubes;
    if (start >= jobs) return {jobs, jobs};
    const uint32_t rounds = (jobs - start + cubes - 1U) / cubes;
    const uint32_t cut = start + ((rounds + 1U) / 2U) * cubes;
    const uint32_t stop = cut < jobs ? cut : jobs;
    return cube < donors ? Dw1ShareRange{start, stop} : Dw1ShareRange{stop, jobs};
}

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_CUBE_HD
