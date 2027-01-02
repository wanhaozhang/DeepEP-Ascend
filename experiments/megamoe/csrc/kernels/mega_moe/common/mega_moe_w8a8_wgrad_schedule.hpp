// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_WGRAD_HD __host_aicore__
#elif defined(__CCE__)
#define MEGAMOE_WGRAD_HD __aicore__
#else
#define MEGAMOE_WGRAD_HD
#endif

namespace MegaMoeTrainW8A8 {

// A 256x256 FP32 accumulator holds two N128 halves so FIX of the first
// half overlaps the second half's MMAD. At large K (> 4096) or already-split
// N128 tail tiles, keep DualN off so 2-step L1 lookahead and full 256x256 MMADs
// stay active across the K loop. Use the logical MX reduction length, not the
// row pitch, so a short last K tile never consumes padding as data.
MEGAMOE_WGRAD_HD constexpr bool UseDualNWeightTile(uint32_t m, uint32_t n, uint32_t k)
{
    return m == 256U && n == 256U && k != 0U && k % 64U == 0U && k <= 4096U;
}

// A full round lets dW1 start at core zero without adding another tail to
// dW2's low-index cores. Keep partial rounds staggered, even with empty experts.
MEGAMOE_WGRAD_HD constexpr uint32_t Dw1RotationPhase(uint32_t jobs, uint32_t active, uint32_t cores)
{
    return (active * jobs) % cores == 0U ? 0U : cores / 2U;
}

// Shared dW1 continues the dW2 rotation. Only split whole N tiles from
// the final dW1 round when all of their halves can run in one round.
MEGAMOE_WGRAD_HD constexpr uint32_t SharedDw1SplitTail(uint32_t dw2, uint32_t dw1, uint32_t cores)
{
    const uint32_t tail = (dw2 + dw1) % cores;
    return tail <= dw1 && 2U * tail <= cores ? tail : 0U;
}

// Standalone dW1 (e.g. BackwardMxProjection job 1 on Case 1 with 784 tiles)
// can split its own final partial round into N128 halves when 2 * tail <= cores.
MEGAMOE_WGRAD_HD constexpr uint32_t StandaloneDw1SplitTail(uint32_t dw1Tiles, uint32_t cores)
{
    if (!cores) return 0U;
    const uint32_t tail = dw1Tiles % cores;
    return tail && tail <= dw1Tiles && 2U * tail <= cores ? tail : 0U;
}

// Break exact 2048-aligned token-axis pitch multiples (e.g. 2048, 4096, 6144,
// 8192, 12288, 16384, 24576, 32768) by adding 256 rows (odd multiple of 256
// preserving MXFP8 64/128/256-row scale alignment) when scratch capacity permits,
// preventing L2/HBM bank aliasing across column-major dW1/dW2 reads.
MEGAMOE_WGRAD_HD constexpr uint32_t BreakPow2TokenPitchOffset(uint32_t width, uint64_t padUsed, uint64_t tokenCapacity)
{
    if (width >= 2048U && (width & 2047U) == 0U && padUsed + 256ULL <= tokenCapacity) {
        return 256U;
    }
    return 0U;
}

// Backward-only Shared token-axis physical pitch: keeps logical K = pad
// while breaking 2048-aligned strides (e.g. 8192, 16384) by +256 rows when
// internal backward token buffers are quantized (quantizeBackwardTokens=true).
MEGAMOE_WGRAD_HD constexpr uint32_t SharedTokenPitch(uint32_t pad, bool quantizeBackwardTokens)
{
    return quantizeBackwardTokens
               ? pad + BreakPow2TokenPitchOffset(pad, pad, static_cast<uint64_t>(pad) + 256ULL)
               : pad;
}

// Split only the last physical expert's share of the final cross-expert round.
// k is the padded reduction length, independent of the physical MX pitch.
template <class Rows>
MEGAMOE_WGRAD_HD inline uint32_t Dw2SplitTail(uint32_t jobs, uint32_t cores, uint32_t active, uint32_t k,
                                               uint32_t expert, const Rows& rows)
{
    const uint32_t tail = (active * jobs) % cores;
    // Halves must fit one round and must not add a half tile to a lane
    // already carrying ceil(jobs / cores) full tiles of this expert.
    if (!tail || tail > jobs || 2U * tail > cores || jobs % cores + tail > cores) return 0;
    // A donated half tile should cost at most one whole tile of any
    // participating expert. Empty experts do not advance the rotation.
    for (uint32_t i = 0; i < expert; ++i) {
        const uint32_t m = rows(i);
        if (m && k / 2U > (m + 63U) / 64U * 64U) return 0;
    }
    return tail;
}
}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_WGRAD_HD
