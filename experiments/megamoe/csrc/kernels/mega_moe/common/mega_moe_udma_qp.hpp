// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#include "kernel_operator.h"
#define MEGA_MOE_UDMA_QP_HD __host_aicore__
#else
#define MEGA_MOE_UDMA_QP_HD
#endif

namespace MegaMoeImpl {
MEGA_MOE_UDMA_QP_HD constexpr uint32_t InterleavedUdmaQueue(uint32_t owner, uint32_t rank)
{
    // The 24:8 policy puts narrow-plane queues in slot 3 of each quartet.
    // Rotate the owner across ranks while keeping the physical QPs fixed.
    return (owner & ~3U) | ((owner + 3U - rank % 4U) % 4U);
}

MEGA_MOE_UDMA_QP_HD constexpr uint32_t W8A8UdmaQueueForOwner(
    uint32_t owner, uint32_t rank, uint32_t world, uint32_t ranksPerNode, uint32_t workers)
{
    // At EP16, two workers serve each peer. Stagger the narrow QP across
    // ranks on the same node, but keep two workers on the same peer distinct.
    if (workers != 32U || ranksPerNode != 8U || world < 16U || world % ranksPerNode != 0U) {
        return owner;
    }
    if (world == 16U) {
        return (owner & ~7U) | (((owner & 7U) + 2U * (rank % 4U)) & 7U);
    }
    return InterleavedUdmaQueue(owner, rank);
}

// BS-adaptive even/odd QP partition for 56-QP W8A8 training forward (32 token + 24 weight):
//   BS <= 2048:        Token 16:16 (baseline 0..31 with rank rotation), Weight 12:12 (32..55)
//   2048 < BS <= 4096: Token 20:12 (0,2..38 + 1,3..23),                 Weight  8:16 (40..54 + 25..55)
//   BS > 4096:         Token 24:8  (0,2..46 + 1,3..15),                 Weight  4:20 (48..54 + 17..55)
MEGA_MOE_UDMA_QP_HD constexpr uint32_t W8A8ForwardTokenEvenQps(uint32_t bs)
{
    return bs <= 2048U ? 16U : (bs <= 4096U ? 20U : 24U);
}

MEGA_MOE_UDMA_QP_HD constexpr uint32_t W8A8ForwardTokenUdmaQueue(
    uint32_t owner, uint32_t rank, uint32_t world, uint32_t ranksPerNode, uint32_t workers, uint32_t bs)
{
    if (workers == 32U && bs > 2048U) {
        const uint32_t evenQps = W8A8ForwardTokenEvenQps(bs);
        return owner < evenQps ? (owner << 1U) : (((owner - evenQps) << 1U) | 1U);
    }
    return W8A8UdmaQueueForOwner(owner, rank, world, ranksPerNode, workers);
}

MEGA_MOE_UDMA_QP_HD constexpr uint32_t W8A8ForwardWeightUdmaQueue(uint32_t blockNum, uint32_t blockIdx, uint32_t bs)
{
    if (blockNum == 32U && bs > 2048U) {
        const uint32_t evenQps = W8A8ForwardTokenEvenQps(bs);
        const uint32_t weightEven = 28U - evenQps;
        const uint32_t tokenOdd = 32U - evenQps;
        return blockIdx < weightEven ? ((evenQps + blockIdx) << 1U)
                                     : (((tokenOdd + blockIdx - weightEven) << 1U) | 1U);
    }
    return blockNum + blockIdx;
}

MEGA_MOE_UDMA_QP_HD constexpr uint32_t TrainingUdmaQueueForOwner(
    uint32_t owner, uint32_t rank, uint32_t world, uint32_t ranksPerNode, uint32_t workers)
{
    // At EP16, two workers serve each peer. Stagger the narrow QP across
    // ranks on full nodes, just as for one worker per peer at EP32.
    if (workers != 32U || ranksPerNode != 8U || world < 16U || world % ranksPerNode != 0U) {
        return owner;
    }
    return InterleavedUdmaQueue(owner, rank);
}

// Generalized multi-node BF16 training transport (paired weight+X GET).
// Queue depth is dynamically bounded by Bf16DispatchPairFits(rows, kIndexBatch).
template <class T>
MEGA_MOE_UDMA_QP_HD constexpr bool Bf16LargeEpTrainingTransport(const T& t)
{
    return t.dispatchRanksPerNode > 0U && t.epWorldSize > t.dispatchRanksPerNode &&
           (t.epWorldSize % t.dispatchRanksPerNode) == 0U && t.routeWeightBeforeGmm2;
}

MEGA_MOE_UDMA_QP_HD constexpr bool Bf16DispatchPairFits(uint32_t rows, uint32_t xRequestLimit)
{
    return rows != 0U && rows < xRequestLimit;  // One contiguous p request plus one X request per row.
}

// As in the W8A8 dispatch scheduler, rotate logical bands inside a quartet
// across multi-node EPs (EP16/32/64/128) on full tile-aligned waves.
// The physical worker still owns the same QP and completion counter.
MEGA_MOE_UDMA_QP_HD constexpr uint32_t Bf16ForwardQuartetBand(
    uint32_t owner, uint32_t wave, uint32_t workers, uint32_t world, uint32_t ranksPerNode, uint32_t rows)
{
    return (workers == 32U && ranksPerNode == 8U && world >= 16U && (world % 8U) == 0U && (rows % 256U) == 0U)
               ? ((owner & ~3U) | ((owner + (owner >> 2U) + wave) & 3U))
               : owner;
}
}  // namespace MegaMoeImpl

#undef MEGA_MOE_UDMA_QP_HD
