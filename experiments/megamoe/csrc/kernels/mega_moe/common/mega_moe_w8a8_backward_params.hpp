// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>
#include "mega_moe_transport.hpp"
#include "mega_moe_w8a8_saved_layout.hpp"
#include "mega_moe_balance_layout.hpp"
#include "mega_moe_shared_bf16_args.hpp"

namespace MegaMoeTrainW8A8 {
constexpr uint32_t kMaxCachedExperts = 32;
constexpr uint32_t kFlexWorkers = 32;
constexpr uint32_t kDxHalfTiles = 14;
constexpr uint32_t kDxHalfColumns = kDxHalfTiles * 256;

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr bool UsesSplitDxRows(uint32_t hidden) { return hidden == 2U * kDxHalfColumns; }

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr bool HasExternalSharedBackwardOperands(const MegaMoeImpl::SharedBF16Args& a)
{
    return !a.quantizeBackwardTokens && !a.useRoutedQuantizedInput &&
           a.mxDy.data && a.mxDy.scale && a.mxXToken.data && a.mxXToken.scale &&
           a.mxDyToken.data && a.mxDyToken.scale;
}

// The handoff cursor advances in complete batches of 8 (F <= 3072, 96 KiB bank)
// or 4 (3072 < F <= 6144) rows while keeping the 1024-row FlexDpPages granularity.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint32_t DpBatchRows(uint32_t ffn)
{
    if (!ffn || ffn % 256U != 0U) return 0U;
    if (uint64_t(ffn) * 8U * sizeof(float) <= (100U - 4U) * 1024U) return 8U;
    if (uint64_t(ffn) * 4U * sizeof(float) <= (100U - 4U) * 1024U) return 4U;
    return 0U;
}

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr bool FitsDpPage(uint32_t ffn, uint32_t mapStride)
{
    return DpBatchRows(ffn) != 0U && mapStride && mapStride <= 8U;
}

// Private TrainParams::backwardTransportFlags, never part of udmaStages.
enum BackwardTransportBit : uint32_t {
    kRotateTokenQp4 = 1U,
    kReplicaW1Mte = 2U,
    kOwnerDp = 4U,
    kOwnerFold = 8U,
    kDx32 = 16U,
    kOwnerSum = 32U,
    kGuestPipe = 64U,
    kDyPipe = 128U,
    kOwnerBalance = 256U,
    kHpPipe = 512U,
    kDxWide = 1024U,
    kPackedPartials = 2048U,
    kGradFirst = 4096U,
    kDpHandoff = 8192U,
    kOwnerPrefetch = 16384U,
    kTailX = 32768U,
    kDpOverlap = 65536U,
    kMixedW1Pull = 1U << 17,
    kOwnerDwGet = 1U << 18,
    kOwnerAllPeerGet = 1U << 19,
    kDisableBalancedSplitDy = 1U << 20,
    kReuseOwnerList = 1U << 21
};

// One spare weight QP per AIV0 owner lane (24) plus one idle token QP per
// assisting AIV1 lane (32) in dense mode, with 2 ping-pong sets x 4 sources.
constexpr uint32_t kOwnerGetMask = kOwnerDwGet | kOwnerAllPeerGet;
constexpr uint32_t kOwnerGetLanes = 24U;
constexpr uint32_t kOwnerGetScratchLanes = 56U;
constexpr uint32_t kOwnerGetMaxStagedSources = 4U;
constexpr uint32_t kOwnerGetScratchTiles = 2U * kOwnerGetMaxStagedSources;
constexpr uint32_t kOwnerGetTileBytes = MegaMoeBalance::kGradTileM * MegaMoeBalance::kGradTileN * sizeof(float);

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint32_t BackwardTokenQueue(uint32_t qp, uint32_t flags)
{
    // Preserve each lane's 24:8 plane assignment and keep spare weight QPs separate.
    return (flags & kRotateTokenQp4) ? (qp + 4U) % 32U : qp;
}

// Explicit uint64 address ABI, populated by the W8A8 C++ Host. Forward and
// backward have separate entry points. The framework supplies loss/dY.
struct TrainParams {
    uint32_t rank, world, tokens, maxTokens, hidden, ffn, topk, experts;
    uint32_t capacity, saveMode, generation, topkWeightType;  // 0=BF16, 1=FP32 p/dp.
    float limit;
    uint32_t tokenXProvided;
    uint64_t peers, x, replaySourceX, routeWeightsFromMaps, output, tokenCapacity, offsets, maps, packedP;
    uint64_t w1, s1, w2, s2, w1b, s1b, w2b, s2b;
    uint64_t xq, sx, gate, up, gateq, sqg, upq, squ, gateHigh, upLow, upHigh;
    uint64_t bq, sb, packedY;
    // Reuse the obsolete dq address. Zero means separate data/scale planes.
    uint32_t replayRowBytes, dyRowBytes;
    uint64_t sd, db, dz, hp, dzq, sz, replayRows, deff;
    uint64_t dpOutput, dw1, dw2;
    uint64_t xt, sxt, dt, sdt, zt, szt, bt, sbt;
    uint32_t mapStride;  // Number of int32 fields in each saved route record.
    uint32_t ranksPerNode;
    uint32_t dispatchBf16;
    uint32_t udmaStages;
    uint64_t pipeline;
    uint64_t balanceMap, balanceOffset, balanceEpoch;
    MegaMoeBalance::ReplicaDescriptor replica;
    uint32_t flexbalFastPath;
    uint32_t backwardTransportFlags;  // Formerly reserved. Independent of the stage and pipeline masks.
    uint64_t homeWeights[4]; // W1.T, its scales, W2.T, its scales.
    MegaMoeImpl::SharedBF16Args shared;
    uint32_t transposeWeightGrad;
    uint32_t dgradSlotBase;  // First physical expert represented in the dgrad execution planes.
    uint16_t fp32WeightGrad;
    uint16_t rowMajorRecomputeWeight;
    uint64_t dispatchQpPlan;  // Local physical-QP to logical lane map, followed by weight prefixes.
    uint64_t ownerDwScratch;  // Two 128x256 FP32 partials per participating owner lane.
    uint64_t homeW1Fwd;       // Direct home forward W1 for compact FlexBal recompute.
    uint64_t homeS1Fwd;       // Direct home forward W1 scales for compact FlexBal recompute.
    uint32_t fwdW1SlotBase;   // First physical expert represented in w1/s1 recompute planes.
    uint32_t fwdW1Reserved;
};
static_assert(sizeof(TrainParams) == 608 + sizeof(MegaMoeBalance::ReplicaDescriptor) + sizeof(MegaMoeImpl::SharedBF16Args),
              "Host/device training ABI size mismatch");

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr bool FlexRecomputeParams(const TrainParams& a)
{
    return a.saveMode == kSaveNone && a.balanceMap && a.flexbalFastPath &&
           a.replaySourceX && !a.dispatchBf16;
}

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr bool UsesWaveBackwardParams(const TrainParams& a)
{
    return HasSavedGateUp(a.saveMode) || FlexRecomputeParams(a);
}

struct PeerLayout {
    uint64_t signals, numTokens, ownerNode, xq, result, dp, replayX, total;
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#elif defined(__CCE__)
    __host__ __aicore__
#endif
    PeerLayout(uint32_t world, uint32_t maxTokens, uint32_t h, uint32_t topk, uint32_t, uint32_t topkWeightType = 0,
               bool replay = false)
    {
        // Dedicated phase/rank cache lines. Monotonic generation comparisons
        // tolerate a faster rank advancing without losing a previous signal.
        signals = 0;
        numTokens = 3ULL * world * 64;
        ownerNode = numTokens + 512;
        xq = (ownerNode + 4096 + 511) / 512 * 512;
        result = xq + uint64_t(maxTokens) * h * sizeof(uint16_t);
        dp = result + uint64_t(maxTokens) * topk * h * sizeof(uint16_t);
        const uint64_t end = dp + uint64_t(maxTokens) * topk * (topkWeightType ? 4U : 2U);
        replayX = (end + 511) / 512 * 512;
        total = replay ? replayX + uint64_t(maxTokens) * h * sizeof(uint16_t) : end;
        total = (total + 2097151) / 2097152 * 2097152;
    }
};
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#elif defined(__CCE__)
__host__ __aicore__
#endif
constexpr bool BackwardIsSameNode(uint32_t rank, uint32_t peer, uint32_t ranksPerNode)
{
    return ranksPerNode == 0U || (rank / ranksPerNode) == (peer / ranksPerNode);
}

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#elif defined(__CCE__)
__host__ __aicore__
#endif
constexpr uint32_t SplitDyCapacityHint(uint32_t tokens, uint32_t topk, uint32_t capacity)
{
    const uint64_t live = uint64_t(tokens) * topk;
    const uint64_t scaled = (live * 115ULL + 99ULL) / 100ULL;
    const uint64_t withSlack = scaled > live + 256ULL ? scaled : live + 256ULL;
    const uint64_t aligned = ((withSlack + 255ULL) / 256ULL) * 256ULL;
    return aligned < capacity ? static_cast<uint32_t>(aligned) : capacity;
}

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#elif defined(__CCE__)
__host__ __aicore__
#endif
constexpr uint32_t SplitDyCapacityBound(const TrainParams& a, uint32_t totalRows = 0U)
{
    if ((a.backwardTransportFlags & kDisableBalancedSplitDy) == 0U ||
        a.fwdW1Reserved == 0U || a.fwdW1Reserved >= a.capacity) {
        return a.capacity;
    }
    const uint64_t liveAligned = totalRows > 0U ? ((uint64_t(totalRows) + 255ULL) / 256ULL) * 256ULL : 0ULL;
    const uint64_t bound = liveAligned > a.fwdW1Reserved ? liveAligned : uint64_t(a.fwdW1Reserved);
    return bound < a.capacity ? static_cast<uint32_t>(bound) : a.capacity;
}

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#elif defined(__CCE__)
__host__ __aicore__
#endif
constexpr bool ShouldDisableBalancedSplitDy(const TrainParams& a, bool hasReplicatedHome)
{
    return (a.backwardTransportFlags & kDisableBalancedSplitDy) != 0U && !hasReplicatedHome;
}

struct GemmL2Hints {
    bool cacheA;
    bool cacheB;
    bool cacheScaleA;
    bool cacheScaleB;
};

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#elif defined(__CCE__)
__host__ __aicore__
#endif
constexpr GemmL2Hints ComputeGemmL2Hints(uint32_t m, uint32_t n, uint32_t k, bool weightOrder,
                                         bool transposeWeightGrad, bool cacheScaleB = false)
{
    (void)weightOrder;
    // GemmIdentityBlockSwizzle<3,1> and SwizzleWeightTile keep each wave's active
    // A/B tiles inside L2 (~6-14 MiB) for 4x-8x intra-wave reuse across all K.
    if (transposeWeightGrad) {
        const bool cacheStream = m > 256U;
        const bool cacheHot = n > 256U;
        // Stream non-reused ga on multi-band weight-grad GEMMs when 4x8 wave exceeds ~96 MiB L2;
        // preserve n <= 2048 (e.g. Case 2 dW2) where ga fits and is reused 24x across M-bands.
        const bool streamToL2 = cacheStream && !(k >= 24576U && m >= 4096U && n > 2048U);
        return {streamToL2, cacheHot, streamToL2, cacheScaleB || cacheHot};
    }
    const bool cacheA = n > 256U;
    const bool cacheB = m > 256U;
    return {cacheA, cacheB, cacheA, cacheScaleB || cacheB};
}

enum class BackwardGuardrailStatus : uint8_t {
    Ok = 0,
    InvalidWorld = 1,
    InvalidExperts = 2,
    CapacityOverflow = 3,
    ScratchExceedsHbm = 4
};

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#elif defined(__CCE__)
__host__ __aicore__
#endif
constexpr BackwardGuardrailStatus CheckBackwardGuardrails(uint32_t world, uint32_t experts, uint32_t tokens,
                                                          uint32_t maxTokens, uint32_t topk, uint32_t capacity,
                                                          uint32_t hidden, uint32_t ffn, uint64_t scratchBytes,
                                                          uint64_t deviceTotalHbmBytes = 0ULL,
                                                          uint64_t deviceFreeHbmBytes = 0ULL)
{
    if (world == 0U || world > MegaMoeBalance::kMaxWorld) return BackwardGuardrailStatus::InvalidWorld;
    if (experts == 0U || hidden == 0U || ffn == 0U || topk == 0U) return BackwardGuardrailStatus::InvalidExperts;
    if (tokens == 0U || tokens > maxTokens || uint64_t(maxTokens) * topk > 0xffffffffULL || capacity == 0U) {
        return BackwardGuardrailStatus::CapacityOverflow;
    }
    if (uint64_t(capacity) * hidden > (1ULL << 40) || uint64_t(capacity) * ffn > (1ULL << 40) ||
        scratchBytes == 0ULL) {
        return BackwardGuardrailStatus::CapacityOverflow;
    }
    if ((deviceTotalHbmBytes > 0ULL && scratchBytes > deviceTotalHbmBytes) ||
        (deviceFreeHbmBytes > 0ULL && scratchBytes > deviceFreeHbmBytes)) {
        return BackwardGuardrailStatus::ScratchExceedsHbm;
    }
    return BackwardGuardrailStatus::Ok;
}

}  // namespace MegaMoeTrainW8A8
