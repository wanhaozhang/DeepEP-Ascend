// Copyright (c) 2026, Lu Lu
// Tile publication and FP32 Owner SUM, adapted from FlexBal's mega_moe_gradient_pipe.h.
#pragma once
#include "mega_moe_peer_slots.hpp"
#include "mega_moe_flexbal_training.hpp"

namespace MegaMoeBalance {
// One writer (AIV0) decides both the remaining SUM suffix and the second
// fold. AIV1 requests the suffix only after completing its own fold.
enum OwnerReply : int32_t { AssistSum = 1, OwnerComplete = 2, OwnerBusy = 3 };

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr int32_t OwnerReplyFor(bool share, bool dualFold)
{
    return share ? AssistSum : dualFold ? OwnerBusy : OwnerComplete;
}

// One unit is one plane of one ready 128x256 tile. A helper that must
// still fold dX/dP cannot start SUM immediately. Leave short suffixes
// on the owner to overlap that second fold and avoid rebuilding the queue.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr bool WorthOwnerAssist(uint64_t planes, bool secondFold)
{
    return planes >= (secondFold ? 10U : 4U);
}

// One round-robin over all active (projection, home) queues. The exact
// strided head, including the rotation, is preserved by OwnerAssistCut.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint32_t OwnerQueueStart(uint32_t worker, uint64_t preceding)
{
    return (worker + 32U - uint32_t(preceding % 32U)) % 32U;
}

// Ownership stays worker-strided. Keep the first unresolved tile and any
// out-of-order completions on lane 0. The helper gets a contiguous suffix
// of at most half the still-live work (or all unstarted rounds when AIV0
// has no UDMA GET channel while AIV1 has an idle token QP), without
// inheriting a stale bitmap.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint64_t OwnerAssistCut(uint64_t head, uint64_t limit,
                                  uint32_t completed, uint32_t workers,
                                  bool donateAllUnstarted = false)
{
    if (head >= limit || !workers) return limit;
    const uint64_t rounds = (limit - head + workers - 1U) / workers;
    uint32_t used = 0, keep = 1;
    for (uint32_t i = 0; completed; ++i, completed >>= 1U) {
        used += completed & 1U;
        keep = i + 1U;
    }
    if (rounds <= keep || used >= rounds) return limit;
    if (donateAllUnstarted) return head + uint64_t(keep) * workers;
    const uint64_t half = (rounds - used) / 2U;
    if (!half) return limit;
    return head + (rounds - half < keep ? keep : rounds - half) * workers;
}

enum OwnerNodeLine : uint32_t {
    kNodeHelperArrivedBase = 0U,   // + localHelper (0..7) on Owner peer.ownerNode
    kNodeOwnerStateLine = 8U,      // state (0=init, 1=open, 2=closed) | (weighted<<8) | (balance<<9)
    kNodeOwnerHomeMaskLine = 9U,   // local sharedHomes.bits[0] | (snapshotHomes<<32)
    kNodeWorkerStateBase = 16U,    // + ownerWorker (0..31) on Owner peer.ownerNode
    kNodeOwnerLinesEnd = 48U
};
enum OwnerNodeHelperXqLine : uint32_t {
    kNodeHelperDoneBase = 0U,      // + worker (0..31) on Helper peer.xq
    kNodeHelperOfferBase = 32U,    // + worker (0..31) on Helper peer.xq
    kNodeHelperBroadcastLine = 64U,// line 64 on Helper peer.xq
    kNodeHelperXqLinesEnd = 65U
};
static constexpr uint64_t kNodeStateInit = 0ULL;
static constexpr uint64_t kNodeStateOpen = 1ULL;
static constexpr uint64_t kNodeStateClosed = 2ULL;
static constexpr uint64_t kNodeOfferPending = 0ULL;
static constexpr uint64_t kNodeOfferSkip = 1ULL;
static constexpr uint64_t kNodeOfferWorkBit = 1ULL << 63;

// 56-way UDMA-engine-weighted bijection over [0, tileCount) across 32 worker
// pairs: pairs [0, laneLimit) have 2 UDMA engines (AIV0 weight QP + AIV1 token
// QP) and receive 2 tiles per (workers + laneLimit)-tile block; pairs
// [laneLimit, workers) have 1 UDMA engine (AIV1 token QP) and receive 1 tile
// per block. Every tile is interleaved across Cube waves and visited once.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint64_t WeightedOwnerCount(uint32_t worker, uint64_t tileCount,
                                      uint32_t workers = 32U, uint32_t laneLimit = 24U)
{
    const uint64_t block = uint64_t(workers) + laneLimit;
    const uint64_t full = tileCount / block;
    const uint64_t rem = tileCount % block;
    if (worker < laneLimit) {
        const uint64_t slot = uint64_t(worker) * 2U;
        return full * 2U + (rem > slot ? 1U : 0U) + (rem > slot + 1U ? 1U : 0U);
    }
    const uint64_t slot = uint64_t(laneLimit) * 2U + (worker - laneLimit);
    return full + (rem > slot ? 1U : 0U);
}

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint64_t WeightedOwnerTile(uint32_t worker, uint64_t pos,
                                     uint32_t workers = 32U, uint32_t laneLimit = 24U)
{
    const uint64_t block = uint64_t(workers) + laneLimit;
    if (worker < laneLimit) {
        return (pos >> 1U) * block + uint64_t(worker) * 2U + (pos & 1U);
    }
    return pos * block + uint64_t(laneLimit) * 2U + (worker - laneLimit);
}
}  // namespace MegaMoeBalance

#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "timer/ascend_timer_device.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

struct OwnerNodeHandoff {
    __gm__ uint64_t* flagBase = nullptr;
    GM_ADDR peersTable = nullptr;
    uint64_t peerResultOff = 0ULL;
    uint64_t peerXqOff = 0ULL;
    uint32_t nodeBegin = 0U;
    uint32_t nodeCount = 0U;
    uint32_t perWorkerCap = 0U;
    uint32_t worker = 0U;
    uint8_t activeMask = 0U;
    uint8_t closedMask = 0U;
    uint8_t expectedAssist = 0U;
    uint8_t rounds[8]{};
    bool active = false;
};

#if defined(__DAV_C310_VEC__)
// Each 64-element slice reads the home (or +0) and one or two BF16
// contributors. Preserve contributor order and round exactly once.
static constexpr Reg::CastTrait kReplicaExpandTrait{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                    Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait kReplicaRoundTrait{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <bool Local, bool TwoReplicas = false>
__simd_vf__ inline void AddReplicaInRegisters(__ubuf__ bfloat16_t* value, __ubuf__ bfloat16_t* other)
{
    for (uint16_t i = 0; i < 128U * 256U / 64U; ++i) {
        const uint32_t col = uint32_t(i) * 64U;
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<bfloat16_t> a, b, out;
        Reg::RegTensor<float> x, y, sum;
        if constexpr (Local) {
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(a, value + col);
            Reg::Cast<float, bfloat16_t, kReplicaExpandTrait>(x, a, mask);
        } else {
            Reg::Duplicate(x, 0.0f, mask);
        }
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b, other + col);
        Reg::Cast<float, bfloat16_t, kReplicaExpandTrait>(y, b, mask);
        Reg::Add(sum, x, y, mask);
        if constexpr (TwoReplicas) {
            Reg::RegTensor<bfloat16_t> c;
            Reg::RegTensor<float> z, result;
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(c, other + 128U * 256U + col);
            Reg::Cast<float, bfloat16_t, kReplicaExpandTrait>(z, c, mask);
            Reg::Add(result, sum, z, mask);
            Reg::Cast<bfloat16_t, float, kReplicaRoundTrait>(out, result, mask);
        } else {
            Reg::Cast<bfloat16_t, float, kReplicaRoundTrait>(out, sum, mask);
        }
        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(value + col, out, mask);
    }
}
#endif

// The producer writes directly to its final local dW plane or its symmetric
// replica partial plane. A unique cache line releases that tile after FIX.
__aicore__ inline void PublishGradientTile(__gm__ uint64_t* flags, uint64_t epoch,
                                          uint32_t row, uint32_t col, uint32_t columns)
{
    if (flags == nullptr) return;
    SetFlag<HardEvent::FIX_S>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_S>(EVENT_ID0);
    DataSyncBarrier<MemDsbT::ALL>();
    WriteGmByPassDCache(flags + GradientTileIndex(row, col, columns) * kEpochLineWords, epoch);
    DataSyncBarrier<MemDsbT::ALL>();
}

// Publish two vertically adjacent 128x256 owner reduction tiles from one 256x256 W8A8 FIX tile
// under a single FIX_S + DSB pair (cutting synchronization overhead in half).
__aicore__ inline void PublishGradientTilePair(__gm__ uint64_t* flags, uint64_t epoch,
                                               uint32_t row, uint32_t col, uint32_t columns)
{
    if (flags == nullptr) return;
    SetFlag<HardEvent::FIX_S>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_S>(EVENT_ID0);
    DataSyncBarrier<MemDsbT::ALL>();
    WriteGmByPassDCache(flags + GradientTileIndex(row, col, columns) * kEpochLineWords, epoch);
    WriteGmByPassDCache(flags + GradientTileIndex(row + 128U, col, columns) * kEpochLineWords, epoch);
    DataSyncBarrier<MemDsbT::ALL>();
}

// Caller has already waited on FIX_S (e.g., via 1-tile ping-pong EVENT_ID6/7).
__aicore__ inline void WriteGradientTilePairFlags(__gm__ uint64_t* flags, uint64_t epoch,
                                                  uint32_t row, uint32_t col, uint32_t columns)
{
    if (flags == nullptr) return;
    DataSyncBarrier<MemDsbT::ALL>();
    WriteGmByPassDCache(flags + GradientTileIndex(row, col, columns) * kEpochLineWords, epoch);
    WriteGmByPassDCache(flags + GradientTileIndex(row + 128U, col, columns) * kEpochLineWords, epoch);
    DataSyncBarrier<MemDsbT::ALL>();
}

static constexpr uint64_t kPreReducedFlag = 1ULL << 63;
static constexpr uint64_t kTsRsgFlag = 1ULL << 62;
static constexpr uint32_t kPreReducedBit = 1U << 31;
static constexpr uint32_t kTsRsgBit = 1U << 30;
static constexpr uint32_t kSlotIdMask = 0x3fffffffU;
static constexpr uint32_t kMaxNodeSibs = 8U;
static constexpr uint32_t kMaxShardGroups = 64U;
static constexpr uint32_t kMaxPreReduceGroups = 32U;
static constexpr uint32_t kMaxPreReduceSibs = 256U;
static constexpr uint32_t kMaxTsRsgNodes = 15U;
static constexpr uint32_t kMaxTsRsgGroups = 64U;
static constexpr uint32_t kMaxTsRsgSibs = 1024U;

struct ShardGroup {
    uint32_t count = 0U;
    uint32_t ids[kMaxNodeSibs]{};
};

static constexpr uint16_t kTsRsgNodeGroupFlag = 0x8000U;
static constexpr uint16_t kTsRsgNodeGroupMask = 0x7FFFU;

struct TsRsgOwnerGroup {
    uint16_t nodeCount = 0U;
    uint16_t nodeRefs[kMaxTsRsgNodes]{};
};

struct TsRsgNodeRef {
    uint16_t packed = 0U;
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    constexpr uint32_t Begin() const { return packed >> 4U; }
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    constexpr uint32_t Count() const { return packed & 0xFU; }
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    constexpr void Set(uint32_t b, uint32_t c)
    {
        packed = static_cast<uint16_t>((b << 4U) | (c & 0xFU));
    }
};

struct TsRsgGroup {
    uint8_t repSlot = 0U;
    uint8_t owner = 0U;
    uint8_t nodeCount = 0U;
    uint8_t myNodeIdx = 0U;
    uint8_t subAnchorIdx = 0U;
    uint8_t subAnchorCount = 1U;
    TsRsgNodeRef nodes[kMaxTsRsgNodes]{};
};

struct TsRsgPlan {
    TsRsgGroup groups[kMaxReplicaSlots]{};
    __gm__ uint64_t* aiv1Arrived = nullptr;
    __gm__ uint64_t* aiv0Reply = nullptr;
    uint16_t sibs[kMaxTsRsgSibs]{};
    uint16_t count = 0U;
    uint16_t sibCount = 0U;
    uint16_t nextGroup = 0U;
    uint16_t nextTile = 0U;
    uint16_t handoffCut = UINT16_MAX;
    uint8_t nextMatrix = 1U;  // Strict dW2 (1) before dW1 (0) acyclic order.
    uint8_t handoffMatrix = 2U;
    uint8_t handoffGroup = 0U;
    uint8_t assistParity = 0U;
    bool pending = false;
    bool collected = false;
    bool handedOff = false;
};

struct PreReduceGroup {
    uint8_t repSlot;
    uint8_t owner;
    uint8_t myIdx;
    uint16_t sibBegin;
    uint16_t sibEnd;
};

struct PreReducePlan {
    PreReduceGroup groups[kMaxPreReduceGroups]{};
    uint16_t sibs[kMaxPreReduceSibs]{};
    uint16_t count = 0U;
    uint16_t sibCount = 0U;
    uint16_t nextGroup = 0U;
    uint16_t nextTile = 0U;
    uint8_t nextMatrix = 1U;  // Strict dW2 (1) before dW1 (0) acyclic order.
    bool pending = false;
    bool collected = false;
};

// One interval for a continuous polling spell, even when a producer is
// many scans away. Stop before borrowing work or entering tile service.
struct GradientPoll {
#ifdef DEEPEP_MEGAMOE_TIMER
    int index = -1;
    MegaMoeTrainTimerDevice* active = nullptr;
    MegaMoeTrainTimer::DynamicTimingType stage{};
#endif
    __aicore__ inline void Start(MegaMoeTrainTimerDevice* timer, MegaMoeTrainTimer::DynamicTimingType type,
                                 uint32_t expert, uint32_t row, uint32_t rows, uint32_t flags)
    {
#ifdef DEEPEP_MEGAMOE_TIMER
        if (active || !timer || !timer->Enabled()) return;
        active = timer;
        stage = type;
        const auto saved = timer->SaveMetadataContext();
        timer->SetScopedTask(expert, row, rows, UINT32_MAX, 0, 0, flags);
        index = timer->BeginPassiveInterval(stage, UINT32_MAX, 256);
        timer->RestoreMetadataContext(saved);
#else
        (void)timer;
        (void)type;
        (void)expert;
        (void)row;
        (void)rows;
        (void)flags;
#endif
    }
    __aicore__ inline void Stop()
    {
#ifdef DEEPEP_MEGAMOE_TIMER
        if (active) active->EndPassiveInterval(stage, index);
        active = nullptr;
#endif
    }
};

struct GradientTiles {
    GM_ADDR regions[kMaxWorld]{};
    __gm__ int32_t* map = nullptr;
    uint32_t rank = 0, world = 0, home = 0, slots = 0, hidden = 0, ffn = 0;
    uint64_t epochOffset = 0, activeOffset = 0, flagOffset = 0, partialOffset[2]{};
    uint64_t tileCount[2]{};
    HomeMask sharedHomes;
    bool prefetchRemote = false, fp32 = false, packedPartials = false;
    bool transposedOutput = false;
    __aicore__ inline uint32_t OutputCols(uint32_t matrix) const
    {
        return transposedOutput ? (matrix ? hidden : 2U * ffn) : (matrix ? ffn : hidden);
    }
    bool singleRemoteBf16 = false;
    bool ownerPrefetch = false;
    bool balanceOwner = false;
    bool reuseAssistContributors = false;
    bool bf16RegisterSum = false;
    bool weightedOwnerDrain = false;
    uint32_t preReduceNodeRanks = 0U;
    bool tsRsgEnabled = false;
    __aicore__ inline bool TwoLevelActive() const
    {
        if (!(preReduceNodeRanks > 1U && world > preReduceNodeRanks && fp32 && packedPartials)) return false;
        if (!(slots > home && (slots - home) <= kMaxPreReduceGroups)) return false;
        if (uint64_t(slots - home) * kMaxNodeSibs > kMaxPreReduceSibs) return false;
        const uint32_t numNodes = (world + preReduceNodeRanks - 1U) / preReduceNodeRanks;
        const uint32_t maxNodeGroups = (numNodes >= 4U) ? numNodes : (numNodes - 1U);
        return numNodes > 1U && uint64_t(home) * maxNodeGroups <= kMaxShardGroups;
    }
    __aicore__ inline bool TsRsgActive() const
    {
        if (!tsRsgEnabled || !TwoLevelActive() || !prefetchRemote) return false;
        const uint32_t numNodes = (world + preReduceNodeRanks - 1U) / preReduceNodeRanks;
        const uint32_t maxTsNodes = (numNodes >= 4U) ? numNodes : (numNodes - 1U);
        const uint32_t boundedSibNodes = maxTsNodes <= kMaxTsRsgNodes ? maxTsNodes : kMaxTsRsgNodes;
        return numNodes >= 3U && home <= kMaxHomeExperts && (numNodes - 1U) <= kMaxTsRsgNodes &&
               uint64_t(slots - home) * boundedSibNodes * kMaxNodeSibs <= kMaxTsRsgSibs;
    }
    static constexpr uint32_t kOwnerWeightLanes = 32U;
    static constexpr uint64_t kTsRsgComplete = 1ULL;
    static constexpr uint64_t kTsRsgAssistTag = 1ULL << 63;
    static constexpr uint32_t kMaxTsRsgAssistWorkers = 16U;
    static constexpr uint32_t kTsRsgWaveCap = 7U;
    static constexpr uint32_t kTsRsgScratchTiles = 2U * kTsRsgWaveCap;
    static constexpr uint32_t kTsRsgWaveRemotes = 5U;
    static constexpr uint32_t kOwnerScratchTotalTiles = 128U * 8U;
    static constexpr uint32_t kMaxPairWorkers = 32U;
    static __aicore__ inline uint32_t TsRsgScratchBase(bool reserveOwner, uint32_t laneLimit = kOwnerWeightLanes,
                                                       uint32_t workers = kMaxPairWorkers)
    {
        return reserveOwner ? (laneLimit + workers) * 8U : 0U;
    }
    static __aicore__ inline uint32_t TsRsgAssistLimit(uint32_t avail, uint32_t totalScratchTiles,
                                                       bool reserveOwner = false,
                                                       uint32_t laneLimit = kOwnerWeightLanes,
                                                       uint32_t workers = kMaxPairWorkers)
    {
        const uint32_t tsBase = TsRsgScratchBase(reserveOwner, laneLimit, workers);
        if (avail == 0U || totalScratchTiles <= tsBase) return 0U;
        const uint32_t rem = totalScratchTiles - tsBase;
        if (rem < avail * kTsRsgScratchTiles) return 0U;
        const uint32_t remWorkers = (rem - avail * kTsRsgScratchTiles) / kTsRsgScratchTiles;
        return remWorkers < kMaxTsRsgAssistWorkers ? remWorkers : kMaxTsRsgAssistWorkers;
    }
    // Enable 56-way weighted owner partitioning and aggressive AIV0 24..31
    // donation when per-replica FP32 gradient volume is >= 512 128x256
    // half-tiles (64 MiB), covering both Case 1 (1568) and Case 2 (768).
    static constexpr uint64_t kWeightedOwnerMinTiles = 512U;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    static constexpr uint32_t partialBytes = kGradTileM * kGradTileN * sizeof(float);
    static constexpr uint32_t kMaxStagedSources = 4U;
    static constexpr uint32_t kScratchTilesPerLane = 2U * kMaxStagedSources;
    GM_ADDR udmaScratch = nullptr;
    uint32_t udmaQp = 0;
    GM_ADDR tsRsgScratch = nullptr;
    uint32_t tsRsgQp = 0;
    uint32_t tsRsgWorkers = 0;
    uint32_t tsRsgScratchTiles = 0;

    uint32_t ownerNodeRanks = 0, ownerWorker = 0, ownerWorkers = 0, ownerTotalQps = 0;
    uint32_t ownerLaneLimit = kOwnerWeightLanes;
    bool assistUdmaReady = false;

    // Leave bandwidth for X replay and dX, favoring cross-node traffic
    // when the same rank has both local and remote contributors.
    static constexpr uint32_t earlyGetLanes = 32U;
    static constexpr uint32_t localGetLanes = 8U;
    __aicore__ inline bool CanPullOwner(uint32_t peer) const
    {
        if (peer == rank) return false;
        return ownerWorker < localGetLanes || !ownerNodeRanks ||
               world <= ownerNodeRanks || peer / ownerNodeRanks != rank / ownerNodeRanks;
    }

    // Only bind after this AIV0 has retired its W1.T requests.
    __aicore__ inline void BindUdma(GM_ADDR scratch, uint32_t worker, uint32_t workers, uint32_t laneLimit,
                                    bool allowWithoutSharedHomes = false, uint32_t totalScratchTiles = 0U)
    {
        if (!scratch || (!allowWithoutSharedHomes && !sharedHomes.Any()) || !fp32 || !packedPartials ||
            !prefetchRemote) {
            return;
        }
        const uint32_t totalQps = aclshmemi_udma_qp_info_fetch()->qp_num;
        ownerWorker = worker;
        ownerWorkers = workers;
        ownerTotalQps = totalQps;
        ownerLaneLimit = laneLimit;
        // Record whether AIV1 will have an idle token QP so non-UDMA AIV0
        // workers (24..31) can donate remaining tiles at handoff.
        assistUdmaReady = (worker < totalQps);
        const uint32_t avail = totalQps > workers ? (totalQps - workers < workers ? totalQps - workers : workers) : 0U;
        const uint32_t capTiles = totalScratchTiles ? totalScratchTiles : (laneLimit * kScratchTilesPerLane);
        const uint32_t tsBase = TsRsgScratchBase(sharedHomes.Any(), laneLimit, workers);
        const uint32_t remTiles = capTiles > tsBase ? capTiles - tsBase : 0U;
        if (allowWithoutSharedHomes && avail > 0U && remTiles >= kScratchTilesPerLane) {
            if (avail * kTsRsgScratchTiles <= remTiles) {
                tsRsgWorkers = avail;
                tsRsgScratchTiles = kTsRsgScratchTiles;
            } else {
                const uint32_t maxFit = remTiles / kScratchTilesPerLane;
                tsRsgWorkers = avail < maxFit ? avail : maxFit;
                tsRsgScratchTiles = kScratchTilesPerLane;
            }
            if (worker < tsRsgWorkers) {
                tsRsgQp = workers + worker;
                tsRsgScratch = scratch + (uint64_t(tsBase) + uint64_t(worker) * tsRsgScratchTiles) * partialBytes;
            }
        }
        if (!sharedHomes.Any() || worker >= laneLimit) return;
        const uint32_t qp = workers + worker;
        if (qp >= totalQps) return;
        udmaQp = qp;
        udmaScratch = scratch + uint64_t(worker) * kScratchTilesPerLane * partialBytes;
    }

    __aicore__ inline void BindAssistTsRsgUdma(GM_ADDR scratch, uint32_t worker, uint32_t workers,
                                               uint32_t qp, uint32_t totalScratchTiles = kOwnerScratchTotalTiles,
                                               bool reserveOwner = false, uint32_t laneLimit = kOwnerWeightLanes)
    {
        if (!scratch || !fp32 || !packedPartials || !prefetchRemote || worker >= workers || qp >= workers) return;
        const uint32_t totalQps = aclshmemi_udma_qp_info_fetch()->qp_num;
        if (qp >= totalQps || totalQps <= workers) return;
        const uint32_t avail = totalQps - workers < workers ? totalQps - workers : workers;
        const uint32_t assistLimit = TsRsgAssistLimit(avail, totalScratchTiles, reserveOwner, laneLimit, workers);
        if (worker >= assistLimit) return;
        const uint32_t tsBase = TsRsgScratchBase(reserveOwner, laneLimit, workers);
        ownerWorker = worker;
        ownerWorkers = workers;
        ownerTotalQps = totalQps;
        tsRsgWorkers = avail;
        tsRsgScratchTiles = kTsRsgScratchTiles;
        tsRsgQp = qp;
        tsRsgScratch = scratch + (uint64_t(tsBase) + uint64_t(avail + worker) * kTsRsgScratchTiles) * partialBytes;
    }

    // Called only on assisting AIV1 strictly after FenceReturnedDxDp() / RankFence(1)
    // has quieted all token QPs across all 32 AIV1 cores.
    // Reuse this AIV1 core's own token QP (`qp = BackwardUdmaQueue()`) so the
    // L1-cached UDMA queue state stays strictly core-local with zero cross-core
    // handoff (and strictly disjoint from AIV0's weight QPs [workers, workers + laneLimit)).
    __aicore__ inline void BindAssistUdma(GM_ADDR scratch, uint32_t worker, uint32_t workers,
                                          uint32_t laneLimit, uint32_t qp)
    {
        if (!scratch || !sharedHomes.Any() || !fp32 || !packedPartials ||
            !prefetchRemote || worker >= workers || qp >= workers) return;
        const uint32_t totalQps = aclshmemi_udma_qp_info_fetch()->qp_num;
        if (qp >= totalQps) return;
        ownerWorker = worker;
        ownerWorkers = workers;
        ownerTotalQps = totalQps;
        ownerLaneLimit = laneLimit;
        udmaQp = qp;
        udmaScratch = scratch + uint64_t(laneLimit + worker) * kScratchTilesPerLane * partialBytes;
    }
#endif

    // True defers sharedHomes to the caller's existing mixed-core fence.
    __aicore__ inline bool Init(GM_ADDR physicalMap, uint64_t baseOffset, uint32_t homeCount,
                                GM_ADDR const* windows, uint32_t rankId, uint32_t ranks,
                                uint32_t physical, uint32_t h, uint32_t f, bool prefetch, bool fp32Gradient, bool transposed,
                                bool packBf16 = false, bool allowSnapshot = false, bool localRegionOnly = false)
    {
        if (physicalMap == nullptr) return false;
        map = reinterpret_cast<__gm__ int32_t*>(physicalMap);
        rank = rankId;
        world = ranks;
        home = homeCount;
        slots = physical;
        hidden = h;
        ffn = f;
        prefetchRemote = prefetch;
        fp32 = fp32Gradient;
        // Every producer and every reader must select the same layout, even
        // on ranks with no local shared homes or no active guest slots.
        // Only full 256x256 tiles can be transposed. The two 128x256
        // publication lines per tile and the total window size are invariant.
        transposedOutput = transposed;
        packedPartials = (fp32 || packBf16) && h % 256 == 0 && f % 256 == 0;
        const WindowLayout layout = WindowLayout::W8A8(world, h, f, home, slots - home);
        if (localRegionOnly) {
            // AIC only publishes local partials and flags. The physical map
            // still spans all ranks, including the no-snapshot fallback.
            regions[rank] = windows[rank] + baseOffset;
        } else {
            for (uint32_t p = 0; p < world; ++p) regions[p] = windows[p] + baseOffset;
        }
        epochOffset = layout.epochOffset;
        activeOffset = layout.activeOffset;
        flagOffset = layout.tileReadyOffset;
        partialOffset[0] = layout.grad1Offset;
        partialOffset[1] = layout.grad2Offset;
        tileCount[0] = GradientTilesPerPlane(2 * f, h);
        tileCount[1] = GradientTilesPerPlane(h, f);
        // One word for the home mask. Each cached contributor uses the
        // remaining bits of a 16-bit entry for its absolute physical slot.
        const bool fits = home && home <= kSnapshotHomes && slots > home &&
                          world && world * slots <= kSnapshotSlots && slots - home <= kSnapshotIds;
        if (allowSnapshot && fits &&
            (reinterpret_cast<uint64_t>(map) & 31U) == 0 &&
            (reinterpret_cast<uint64_t>(regions[rank] + epochOffset) & 63U) == 0) return true;
        const int32_t first = rank * home;
        for (uint32_t p = 0; p < world; ++p) {
            for (uint32_t s = home; s < slots; ++s) {
                const int32_t local = ReadGmByPassDCache(map + p * slots + s) - first;
                if (local >= 0 && static_cast<uint32_t>(local) < home) sharedHomes.Set(local);
            }
        }
        return false;
    }

    // With replicas WindowLayout reserves 320 bytes before activeOffset.
    // +0 stays the peer-visible generation. +8 is local to this rank.
    __aicore__ inline __gm__ uint64_t* HomeMaskWord() const
    {
        return reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset + sizeof(uint64_t));
    }

    // Local part of the existing 320-byte epoch reservation. The header holds a
    // mask and a count. Up to 32 words hold four 16-bit (home, guest index)
    // entries each, in ascending peer/slot order. Overflow uses Collect's
    // original scan. Only the mapping is cached, never peer activation.
    static constexpr uint32_t kIndexedGuests = 128U;
    static_assert(2U * sizeof(uint64_t) + kIndexedGuests * sizeof(uint16_t) <= 320U,
                  "kIndexedGuests must fit inside WindowLayout's 320-byte epoch reservation");
    uint32_t indexedGuests = UINT32_MAX;

    static constexpr uint32_t kSnapshotIdBits = 11U;
    static constexpr uint32_t kSnapshotSlots = 1U << kSnapshotIdBits;
    static constexpr uint32_t kSnapshotHomes = 1U << (16U - kSnapshotIdBits);
    static constexpr uint32_t kSnapshotIds = 1024U / sizeof(int32_t);

    // Cumulative ends from the current kernel's offset cache, excluding offset 0.
    // Preserve Begin's previous=0, capacity clipping, write order and DSB.
    __aicore__ inline void BeginCached(const uint32_t* ends, uint64_t capacity, uint64_t epoch) const
    {
        WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset), epoch);
        uint64_t previous = 0;
        for (uint32_t e = 0; e < slots; ++e) {
            const uint64_t end = ends[e];
            WriteGmByPassDCache(Active(rank) + e, static_cast<uint32_t>(end > previous && previous < capacity));
            previous = end;
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }

    // Only AIV0 worker 0. Reuse UB [16,17) KiB in peer order.
    // DataCopyPad rounds each guest row to a 32-byte UB block. Never inspect
    // padding, even when the final copy contains fewer rows than the batch.
    __aicore__ inline void PublishHomeMask(const uint32_t* ends = nullptr, uint64_t capacity = 0,
                                          uint64_t epoch = 0) const
    {
        const uint32_t width = slots - home;
        const uint32_t stride = (width + 7U) & ~7U;
        const uint32_t batch = kSnapshotIds / stride;
        LocalTensor<int32_t> ids{TPosition::VECIN, 16U * 1024U, kSnapshotIds};
        uint32_t mask = 0, count = 0;
        uint64_t word = 0;
        auto* header = HomeMaskWord();
        for (uint32_t base = 0; base < world; base += batch) {
            const uint32_t rows = world - base < batch ? world - base : batch;
            GlobalTensor<int32_t> guests;
            guests.SetGlobalBuffer(map + base * slots + home);
            if (base) SyncFunc<HardEvent::S_MTE2>();
            DataCopyPad(ids, guests, DataCopyExtParams{static_cast<uint16_t>(rows), width * 4U, home * 4U, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            // Only the independent map read may overlap Begin. Epoch and
            // mask share one line and remain ordered on the same writer.
            if (!base && ends) BeginCached(ends, capacity, epoch);
            SyncFunc<HardEvent::MTE2_S>();
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t j = 0; j < width; ++j) {
                    const uint32_t local = static_cast<uint32_t>(ids.GetValue(r * stride + j)) - rank * home;
                    if (local >= home) continue;
                    mask |= 1U << local;
                    if (count < kIndexedGuests) {
                        const uint32_t physical = (base + r) * slots + home + j;
                        word |= uint64_t((local << kSnapshotIdBits) | physical) << (16U * (count % 4U));
                        if (count % 4U == 3U) {
                            WriteGmByPassDCache(header + 1U + count / 4U, word);
                            word = 0;
                        }
                    }
                    ++count;
                }
            }
        }
        if (count <= kIndexedGuests && count % 4U)
            WriteGmByPassDCache(header + 1U + count / 4U, word);
        WriteGmByPassDCache(header, (uint64_t(count) << 32U) | mask);
        DataSyncBarrier<MemDsbT::ALL>();
    }

    __aicore__ inline void LoadHomeMask()
    {
        const uint64_t header = ReadGmByPassDCache(HomeMaskWord());
        sharedHomes.bits[0] = static_cast<uint32_t>(header);
        indexedGuests = static_cast<uint32_t>(header >> 32U);
        // Expanding the mapping cache must not switch the BF16 instruction path.
        // Preserve the old one- and two-guest register SUM eligibility, even on
        // list overflow where Collect must fall back to a full scan.
        bf16RegisterSum = !fp32 && indexedGuests != UINT32_MAX &&
                          hidden % 256U == 0U && ffn % 256U == 0U;
    }

    __aicore__ inline uint64_t Epoch() const
    {
        return ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset));
    }
    __aicore__ inline __gm__ uint32_t* Active(uint32_t peer) const
    {
        return reinterpret_cast<__gm__ uint32_t*>(regions[peer] + activeOffset);
    }
    __aicore__ inline __gm__ uint64_t* Flags(uint32_t peer, uint32_t slot, uint32_t matrix) const
    {
        const uint64_t first = slot * (tileCount[0] + tileCount[1]) + (matrix ? tileCount[0] : 0);
        return reinterpret_cast<__gm__ uint64_t*>(regions[peer] + flagOffset) + first * kEpochLineWords;
    }
    __aicore__ inline bool SharedHome(uint32_t expert) const
    {
        return sharedHomes.Has(expert);
    }
    __aicore__ inline GM_ADDR Partial(uint32_t peer, uint32_t slot, uint32_t matrix) const
    {
        const uint64_t elements = uint64_t(hidden) * ffn * (matrix ? 1 : 2);
        return regions[peer] + partialOffset[matrix] + (slot - home) * elements * ElementBytes();
    }

    __aicore__ inline uint32_t ElementBytes() const { return fp32 ? sizeof(float) : sizeof(bfloat16_t); }

    // P0-A's existing rank barrier publishes both the epoch and row-presence
    // bits. Only active slots have producers. The final P5/P6 barriers retire
    // all consumers before the next kernel may overwrite these regions.
    __aicore__ inline void Begin(GlobalTensor<int32_t> groups, bool cumulative, uint64_t capacity, uint64_t epoch)
    {
        auto* generation = reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset);
        WriteGmByPassDCache(generation, epoch);
        uint64_t previous = 0;
        for (uint32_t e = 0; e < slots; ++e) {
            const uint64_t count = static_cast<uint32_t>(groups.GetValue(e));
            const uint64_t end = cumulative ? count : previous + count;
            WriteGmByPassDCache(Active(rank) + e, static_cast<uint32_t>(end > previous && previous < capacity));
            previous = end;
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }

    __aicore__ inline void Wait(uint32_t peer, uint32_t slot, uint32_t matrix, uint64_t tile, uint64_t epoch) const
    {
        auto* flag = Flags(peer, slot, matrix) + tile * kEpochLineWords;
        while (ReadGmByPassDCache(flag) != epoch) {}
    }

    static constexpr uint32_t vectorRows = 32;
    static constexpr uint32_t vectorElements = vectorRows * kGradTileN;
    // This phase binds raw UB after P1 has drained. No TPipe owns the event pool.
    template <HardEvent event>
    __aicore__ static inline void Fence()
    {
        SetFlag<event>(EVENT_ID0);
        WaitFlag<event>(EVENT_ID0);
    }

    template <uint32_t Rows, typename Element, bool CacheLocal = false>
    __aicore__ inline void CopyToUb(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        constexpr uint32_t bytes = sizeof(Element);
        GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(plane) + start);
        // Match AIC TrainingGmWrite (CACHE_MODE_DISABLE) so reused weight_grad_out
        // never mixes bypass writes with NORMAL L2 reads across steps.
        (void)CacheLocal;
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{Rows, kGradTileN * bytes, (stride - kGradTileN) * bytes, 0, 0};
        DataCopyPadExtParams<Element> pad{false, 0, 0, 0};
        DataCopyPad(ub, gm, cp, pad);
    }
    template <uint32_t Rows, typename Element, bool CacheLocal = false>
    __aicore__ inline void Load(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        Fence<HardEvent::V_MTE2>();
        CopyToUb<Rows, Element, CacheLocal>(ub, plane, start, stride);
        Fence<HardEvent::MTE2_V>();
    }
    template <uint32_t Rows, typename Element, bool CacheLocal = false>
    __aicore__ inline void Store(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        constexpr uint32_t bytes = sizeof(Element);
        GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(plane) + start);
        // Match AIC TrainingGmWrite (CACHE_MODE_DISABLE) so reused weight_grad_out
        // never mixes bypass writes with NORMAL L2 reads across steps.
        (void)CacheLocal;
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{Rows, kGradTileN * bytes, 0, (stride - kGradTileN) * bytes, 0};
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(gm, ub, cp);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
    }

    struct Contributors {
        PeerSlots ids;
        uint32_t offsets[kTrainingHomeCapacity + 1]{};
        HomeMask localRows;
        ShardGroup shardGroups[kMaxShardGroups]{};
        uint32_t shardGroupCount = 0U;
        TsRsgOwnerGroup tsRsgGroups[kMaxHomeExperts]{};
        uint32_t tsRsgGroupCount = 0U;
    };

    __aicore__ inline uint32_t ResolveContributor(const Contributors& table, uint32_t idx,
                                                  uint64_t tile, uint64_t& flagBit) const
    {
        const uint32_t raw = table.ids.Get(idx);
        if (raw & kTsRsgBit) {
            flagBit = kTsRsgFlag;
            const auto& tg = table.tsRsgGroups[raw & kSlotIdMask];
            const uint32_t ni = static_cast<uint32_t>(tile % tg.nodeCount);
            const uint16_t ref = tg.nodeRefs[ni];
            if (ref & kTsRsgNodeGroupFlag) {
                const auto& sg = table.shardGroups[ref & kTsRsgNodeGroupMask];
                return sg.ids[static_cast<uint32_t>((tile / tg.nodeCount) % sg.count)];
            }
            return ref;
        }
        if (raw & kPreReducedBit) {
            flagBit = kPreReducedFlag;
            const auto& sg = table.shardGroups[raw & kSlotIdMask];
            return sg.ids[tile % sg.count];
        }
        flagBit = 0ULL;
        return raw & kSlotIdMask;
    }

    __aicore__ inline uint32_t ResolveContributor(const Contributors& table, uint32_t idx,
                                                  uint64_t tile, bool& pre) const
    {
        uint64_t flagBit = 0ULL;
        const uint32_t id = ResolveContributor(table, idx, tile, flagBit);
        pre = (flagBit == kPreReducedFlag);
        return id;
    }

    __aicore__ inline bool IncludeOwnerNodeForExpert(uint32_t numNodes, uint32_t totalContribs) const
    {
        return numNodes >= 8U || totalContribs >= 8U;
    }

    __aicore__ inline uint32_t CountTotalExpertContribs(uint32_t g, uint32_t owner) const
    {
        uint32_t total = (regions[owner] != nullptr && ReadGmByPassDCache(Active(owner) + (g % home))) ? 1U : 0U;
        for (uint32_t p = 0U; p < world; ++p) {
            for (uint32_t ps = home; ps < slots; ++ps) {
                if (ReadGmByPassDCache(map + p * slots + ps) == static_cast<int32_t>(g) &&
                    ReadGmByPassDCache(Active(p) + ps)) {
                    ++total;
                }
            }
        }
        return total;
    }

    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void Collect(Contributors& table) const
    {
        const bool twoLevel = TwoLevelActive();
        const bool tsRsg = TsRsgActive();
        const uint32_t selfNode = twoLevel ? (rank / preReduceNodeRanks) : 0U;
        const uint32_t numNodes = twoLevel ? ((world + preReduceNodeRanks - 1U) / preReduceNodeRanks) : 1U;
        table.shardGroupCount = 0U;
        table.tsRsgGroupCount = 0U;
        uint32_t next = 0;
        for (uint32_t e = 0; e < home; ++e) {
            if (SharedHome(e)) {
                if (ReadGmByPassDCache(Active(rank) + e)) table.localRows.Set(e);
                uint32_t totalContribs = table.localRows.Has(e) ? 1U : 0U;
                if (twoLevel) {
                    if (indexedGuests <= kIndexedGuests) {
                        uint64_t word = 0ULL;
                        for (uint32_t j = 0U; j < indexedGuests; ++j, word >>= 16U) {
                            if (j % 4U == 0U) word = ReadGmByPassDCache(HomeMaskWord() + 1U + j / 4U);
                            if (((word >> kSnapshotIdBits) & (kSnapshotHomes - 1U)) != e) continue;
                            const uint32_t id = word & (kSnapshotSlots - 1U);
                            const uint32_t p = id / slots, s = id - p * slots;
                            if (ReadGmByPassDCache(Active(p) + s)) ++totalContribs;
                        }
                    } else {
                        for (uint32_t p = 0U; p < world; ++p) {
                            for (uint32_t s = home; s < slots; ++s) {
                                if (ReadGmByPassDCache(map + p * slots + s) == static_cast<int32_t>(rank * home + e) &&
                                    ReadGmByPassDCache(Active(p) + s)) {
                                    ++totalContribs;
                                }
                            }
                        }
                    }
                }
                const bool includeOwnerNode = twoLevel && IncludeOwnerNodeForExpert(numNodes, totalContribs);
                uint32_t curNode = UINT32_MAX;
                uint32_t curNodeCount = 0U;
                bool curNodeOverflow = false;
                uint32_t curNodeIds[kMaxNodeSibs]{};
                const auto flushNode = [&]() __aicore__ {
                    if (curNodeCount == 0U) return;
                    if (!curNodeOverflow && curNodeCount >= 2U && curNodeCount <= kMaxNodeSibs &&
                        table.shardGroupCount < kMaxShardGroups) {
                        const uint32_t gIdx = table.shardGroupCount++;
                        auto& sg = table.shardGroups[gIdx];
                        sg.count = curNodeCount;
                        for (uint32_t k = 0U; k < curNodeCount; ++k) sg.ids[k] = curNodeIds[k];
                        table.ids.Set(next++, gIdx | kPreReducedBit);
                    } else {
                        for (uint32_t k = 0U; k < curNodeCount; ++k) {
                            table.ids.Set(next++, curNodeIds[k]);
                        }
                    }
                    curNodeCount = 0U;
                };
                const auto emitGuest = [&](uint32_t p, uint32_t s) __aicore__ {
                    const uint32_t id = p * slots + s;
                    if (twoLevel && (includeOwnerNode || p / preReduceNodeRanks != selfNode)) {
                        const uint32_t node = p / preReduceNodeRanks;
                        if (node != curNode) {
                            flushNode();
                            curNode = node;
                            curNodeOverflow = false;
                        }
                        if (!curNodeOverflow && curNodeCount < kMaxNodeSibs) {
                            curNodeIds[curNodeCount++] = id;
                        } else {
                            curNodeOverflow = true;
                            flushNode();
                            table.ids.Set(next++, id);
                        }
                        return;
                    }
                    flushNode();
                    curNode = UINT32_MAX;
                    curNodeOverflow = false;
                    table.ids.Set(next++, id);
                };
                bool usedTsRsg = false;
                if (tsRsg && totalContribs >= 6U && table.tsRsgGroupCount < kMaxHomeExperts) {
                    const uint32_t savedShardGroupCount = table.shardGroupCount;
                    uint32_t remNodes = 0U;
                    uint16_t remNodeRefs[kMaxTsRsgNodes]{};
                    uint32_t curRemNode = UINT32_MAX;
                    uint32_t curRemCount = 0U;
                    uint32_t curSingleId = 0U;
                    uint32_t curSgIdx = UINT32_MAX;
                    bool remOverflow = false;
                    uint32_t sameIds[kMaxNodeSibs]{};
                    uint32_t sameCount = 0U;
                    const auto flushTsNode = [&]() __aicore__ {
                        if (curRemNode == UINT32_MAX || curRemCount == 0U) return;
                        if (curRemCount == 1U) {
                            if (curSingleId >= kTsRsgNodeGroupFlag) {
                                remOverflow = true;
                            } else {
                                remNodeRefs[remNodes - 1U] = static_cast<uint16_t>(curSingleId);
                            }
                        } else {
                            if (curSgIdx >= kMaxShardGroups) {
                                remOverflow = true;
                            } else {
                                table.shardGroups[curSgIdx].count = curRemCount;
                                remNodeRefs[remNodes - 1U] =
                                    static_cast<uint16_t>(kTsRsgNodeGroupFlag | curSgIdx);
                                ++table.shardGroupCount;
                            }
                        }
                        curRemNode = UINT32_MAX;
                        curRemCount = 0U;
                        curSgIdx = UINT32_MAX;
                    };
                    const auto recordTs = [&](uint32_t p, uint32_t s) __aicore__ {
                        if (remOverflow) return;
                        const uint32_t id = p * slots + s;
                        const uint32_t node = p / preReduceNodeRanks;
                        if (!includeOwnerNode && node == selfNode) {
                            if (sameCount < kMaxNodeSibs) sameIds[sameCount++] = id;
                            else remOverflow = true;
                            return;
                        }
                        if (node != curRemNode) {
                            flushTsNode();
                            if (remOverflow) return;
                            if (remNodes >= kMaxTsRsgNodes) {
                                remOverflow = true;
                                return;
                            }
                            curRemNode = node;
                            curRemCount = 1U;
                            curSingleId = id;
                            ++remNodes;
                        } else if (curRemCount == 1U) {
                            if (table.shardGroupCount >= kMaxShardGroups) {
                                remOverflow = true;
                                return;
                            }
                            curSgIdx = table.shardGroupCount;
                            auto& sg = table.shardGroups[curSgIdx];
                            sg.ids[0] = curSingleId;
                            sg.ids[1] = id;
                            curRemCount = 2U;
                        } else if (curRemCount < kMaxNodeSibs) {
                            table.shardGroups[curSgIdx].ids[curRemCount++] = id;
                        } else {
                            remOverflow = true;
                        }
                    };
                    if (indexedGuests <= kIndexedGuests) {
                        uint64_t word = 0;
                        for (uint32_t j = 0; j < indexedGuests; ++j, word >>= 16U) {
                            if (j % 4U == 0U) word = ReadGmByPassDCache(HomeMaskWord() + 1U + j / 4U);
                            if (((word >> kSnapshotIdBits) & (kSnapshotHomes - 1U)) != e) continue;
                            const uint32_t id = word & (kSnapshotSlots - 1U);
                            const uint32_t p = id / slots, s = id - p * slots;
                            if (ReadGmByPassDCache(Active(p) + s)) recordTs(p, s);
                        }
                    } else {
                        for (uint32_t p = 0; p < world; ++p) {
                            for (uint32_t s = home; s < slots; ++s) {
                                if (ReadGmByPassDCache(map + p * slots + s) == static_cast<int32_t>(rank * home + e) &&
                                    ReadGmByPassDCache(Active(p) + s)) {
                                    recordTs(p, s);
                                }
                            }
                        }
                    }
                    flushTsNode();
                    if (!remOverflow && remNodes >= 3U && remNodes <= kMaxTsRsgNodes &&
                        totalContribs >= 6U && totalContribs >= remNodes + 2U) {
                        for (uint32_t k = 0U; k < sameCount; ++k) table.ids.Set(next++, sameIds[k]);
                        const uint32_t tgIdx = table.tsRsgGroupCount++;
                        auto& tg = table.tsRsgGroups[tgIdx];
                        tg.nodeCount = static_cast<uint16_t>(remNodes);
                        for (uint32_t ni = 0U; ni < remNodes; ++ni) tg.nodeRefs[ni] = remNodeRefs[ni];
                        table.ids.Set(next++, tgIdx | kTsRsgBit);
                        usedTsRsg = true;
                    } else {
                        table.shardGroupCount = savedShardGroupCount;
                    }
                }
                if (!usedTsRsg) {
                    if (indexedGuests <= kIndexedGuests) {
                        uint64_t word = 0;
                        for (uint32_t j = 0; j < indexedGuests; ++j, word >>= 16U) {
                            if (j % 4U == 0U) word = ReadGmByPassDCache(HomeMaskWord() + 1U + j / 4U);
                            if (((word >> kSnapshotIdBits) & (kSnapshotHomes - 1U)) != e) continue;
                            const uint32_t id = word & (kSnapshotSlots - 1U);
                            const uint32_t p = id / slots, s = id - p * slots;
                            if (ReadGmByPassDCache(Active(p) + s)) emitGuest(p, s);
                        }
                        flushNode();
                        table.offsets[e + 1] = next;
                        continue;
                    }
                    for (uint32_t p = 0; p < world; ++p) {
                        for (uint32_t s = home; s < slots; ++s) {
                            if (ReadGmByPassDCache(map + p * slots + s) == static_cast<int32_t>(rank * home + e) &&
                                ReadGmByPassDCache(Active(p) + s)) {
                                emitGuest(p, s);
                            }
                        }
                    }
                    flushNode();
                }
            }
            table.offsets[e + 1] = next;
        }
    }

    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void CollectPreReduce(PreReducePlan& plan) const
    {
        plan.count = 0U;
        plan.sibCount = 0U;
        plan.nextMatrix = 1U;
        plan.nextGroup = 0U;
        plan.nextTile = 0U;
        plan.pending = false;
        plan.collected = true;
        if (!TwoLevelActive()) return;
        const uint32_t selfNode = rank / preReduceNodeRanks;
        const uint32_t numNodes = (world + preReduceNodeRanks - 1U) / preReduceNodeRanks;
        const uint32_t nodeBegin = selfNode * preReduceNodeRanks;
        const uint32_t nodeEnd = nodeBegin + preReduceNodeRanks < world ? nodeBegin + preReduceNodeRanks : world;
        for (uint32_t s = home; s < slots; ++s) {
            if (!ReadGmByPassDCache(Active(rank) + s)) continue;
            const int32_t g = ReadGmByPassDCache(map + rank * slots + s);
            if (g < 0 || static_cast<uint32_t>(g) >= world * home) continue;
            const uint32_t owner = static_cast<uint32_t>(g) / home;
            if (owner / preReduceNodeRanks == selfNode && numNodes < 8U) {
                const uint32_t totalContribs = CountTotalExpertContribs(static_cast<uint32_t>(g), owner);
                if (!IncludeOwnerNodeForExpert(numNodes, totalContribs)) continue;
            }
            const uint16_t sibBegin = plan.sibCount;
            uint32_t myIdx = 0U;
            uint32_t cnt = 0U;
            bool overflow = false;
            for (uint32_t p = nodeBegin; p < nodeEnd && !overflow; ++p) {
                for (uint32_t ps = home; ps < slots; ++ps) {
                    if (ReadGmByPassDCache(map + p * slots + ps) != g) continue;
                    if (!ReadGmByPassDCache(Active(p) + ps)) continue;
                    if (cnt >= kMaxNodeSibs || plan.sibCount >= kMaxPreReduceSibs) {
                        overflow = true;
                        break;
                    }
                    if (p == rank && ps == s) myIdx = cnt;
                    plan.sibs[plan.sibCount++] = static_cast<uint16_t>(p * slots + ps);
                    ++cnt;
                }
            }
            if (!overflow && cnt >= 2U && cnt <= kMaxNodeSibs && plan.count < kMaxPreReduceGroups) {
                plan.groups[plan.count++] = {static_cast<uint8_t>(s), static_cast<uint8_t>(owner),
                                             static_cast<uint8_t>(myIdx), sibBegin, plan.sibCount};
            } else {
                plan.sibCount = sibBegin;
            }
        }
        plan.pending = (plan.count > 0U);
    }

    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void PreReduceFp32Tile(const PreReducePlan& plan, const PreReduceGroup& grp,
                                             uint32_t matrix, uint64_t tile, uint32_t cols) const
    {
        static_assert(kGradTileM == 128U && kGradTileN == 256U);
        constexpr uint32_t Rows = 64U;
        constexpr uint32_t n = Rows * kGradTileN;
        // 3 * 64 KiB = 192 KiB UB: double-buffered MTE2 prefetch in exact ascending sibling order.
        LocalTensor<float> sum(TPosition::VECCALC, 0, n);
        LocalTensor<float> value(TPosition::VECCALC, n * sizeof(float), n);
        LocalTensor<float> nextValue(TPosition::VECCALC, 2U * n * sizeof(float), n);
        const uint32_t nc = cols / kGradTileN;
        const uint64_t halfRow = tile / nc;
        const uint64_t block = (halfRow / 2U) * nc + tile % nc;
        const uint64_t tileOffset = (2ULL * block + (halfRow & 1U)) * uint64_t(kGradTileM * kGradTileN);
        const uint32_t kCount = grp.sibEnd - grp.sibBegin;
        DataCopyExtParams stCp{Rows, kGradTileN * uint32_t(sizeof(float)), 0, 0, 0};
        const auto loadSib = [&](LocalTensor<float> dst, uint32_t si, uint64_t stripStart) __aicore__ {
            const uint32_t sibId = plan.sibs[si] & kSlotIdMask;
            const uint32_t peer = sibId / slots;
            GlobalTensor<float> sibGm;
            sibGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(Partial(peer, sibId % slots, matrix)) + stripStart);
            sibGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopy(dst, sibGm, n);
        };
        for (uint32_t j = 0U; j < kGradTileM; j += Rows) {
            const uint64_t stripStart = tileOffset + uint64_t(j) * kGradTileN;
            Fence<HardEvent::V_MTE2>();
            loadSib(sum, grp.sibBegin, stripStart);
            if (kCount > 1U) {
                loadSib(value, grp.sibBegin + 1U, stripStart);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                for (uint32_t idx = 1U; idx < kCount; ++idx) {
                    const bool alt = ((idx - 1U) & 1U) != 0U;
                    WaitFlag<HardEvent::MTE2_V>(alt ? EVENT_ID1 : EVENT_ID0);
                    if (idx + 1U < kCount) {
                        if (idx > 1U) Fence<HardEvent::V_MTE2>();
                        loadSib(alt ? value : nextValue, grp.sibBegin + idx + 1U, stripStart);
                        SetFlag<HardEvent::MTE2_V>(alt ? EVENT_ID0 : EVENT_ID1);
                    }
                    LocalTensor<float> cur = alt ? nextValue : value;
                    for (uint32_t k = 0U; k < n; k += vectorElements) {
                        Add(sum[k], sum[k], cur[k], vectorElements);
                    }
                    PipeBarrier<PIPE_V>();
                }
            } else {
                Fence<HardEvent::MTE2_V>();
            }
            GlobalTensor<float> repGm;
            repGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(Partial(rank, grp.repSlot, matrix)) + stripStart);
            repGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(repGm, sum, stCp);
            Fence<HardEvent::MTE3_V>();
            Fence<HardEvent::MTE3_MTE2>();
        }
        Fence<HardEvent::MTE3_S>();
    }

    // Sharded intra-node FP32 pre-reduction: each sibling rank owns tiles where
    // (tile % K) == myIdx and writes the pre-reduced tile into its own local
    // Partial(rank, repSlot, m). Strictly drains matrix=1 (dW2) before matrix=0 (dW1).
    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline bool DrainPreReduce(PreReducePlan& plan, uint32_t worker, uint32_t workers,
                                          bool wait = false, uint32_t maxTiles = UINT32_MAX,
                                          bool dw2Only = false) const
    {
        if (!plan.pending || plan.count == 0U) {
            plan.pending = false;
            return true;
        }
        const uint64_t epoch = Epoch();
        const uint64_t preEpoch = epoch | kPreReducedFlag;
        const uint64_t tsEpoch = epoch | kTsRsgFlag;
        uint32_t budget = maxTiles;
        while (plan.pending) {
            const uint32_t m = plan.nextMatrix;
            if (dw2Only && m == 0U) return false;
            const uint64_t totalTiles = tileCount[m];
            const uint32_t cols = OutputCols(m);
            uint32_t firstOpenGroup = plan.count;
            uint32_t firstOpenTile = 0U;
            bool madeProgress = false;
            for (uint32_t gIdx = plan.nextGroup; gIdx < plan.count; ++gIdx) {
                const auto& grp = plan.groups[gIdx];
                const uint32_t kCount = grp.sibEnd - grp.sibBegin;
                const uint64_t stride = uint64_t(kCount) * workers;
                const uint64_t startTile = (gIdx == plan.nextGroup && plan.nextTile)
                                               ? uint64_t(plan.nextTile)
                                               : uint64_t(grp.myIdx) + uint64_t(kCount) * worker;
                for (uint64_t tile = startTile; tile < totalTiles; tile += stride) {
                    const uint64_t flagIdx = tile * kEpochLineWords;
                    __gm__ uint64_t* repFlag = Flags(rank, grp.repSlot, m) + flagIdx;
                    const uint64_t repVal = ReadGmByPassDCache(repFlag);
                    if (repVal == preEpoch || repVal == tsEpoch) continue;  // Already reduced; idempotent.
                    bool ready = true;
                    for (uint32_t si = grp.sibBegin; ready && si < grp.sibEnd; ++si) {
                        const uint32_t sibId = plan.sibs[si] & kSlotIdMask;
                        const uint64_t sibVal = ReadGmByPassDCache(Flags(sibId / slots, sibId % slots, m) + flagIdx);
                        if (sibVal != epoch) ready = false;
                    }
                    if (!ready) {
                        if (firstOpenGroup == plan.count) {
                            firstOpenGroup = gIdx;
                            firstOpenTile = static_cast<uint32_t>(tile);
                        }
                        continue;
                    }
                    DataSyncBarrier<MemDsbT::ALL>();
                    SyncFunc<HardEvent::S_MTE2>();
                    PreReduceFp32Tile(plan, grp, m, tile, cols);
                    DataSyncBarrier<MemDsbT::ALL>();
                    WriteGmByPassDCache(repFlag, preEpoch);
                    DataSyncBarrier<MemDsbT::ALL>();
                    madeProgress = true;
                    if (!wait && --budget == 0U) {
                        if (firstOpenGroup < plan.count) {
                            plan.nextGroup = static_cast<uint16_t>(firstOpenGroup);
                            plan.nextTile = static_cast<uint16_t>(firstOpenTile);
                        } else if (tile + stride < totalTiles) {
                            plan.nextGroup = static_cast<uint16_t>(gIdx);
                            plan.nextTile = static_cast<uint16_t>(tile + stride);
                        } else if (gIdx + 1U < plan.count) {
                            plan.nextGroup = static_cast<uint16_t>(gIdx + 1U);
                            plan.nextTile = 0U;
                        } else if (m == 1U) {
                            plan.nextMatrix = 0U;
                            plan.nextGroup = 0U;
                            plan.nextTile = 0U;
                            if (dw2Only) return false;
                        } else {
                            plan.pending = false;
                            return true;
                        }
                        return false;
                    }
                }
            }
            if (firstOpenGroup < plan.count) {
                plan.nextGroup = static_cast<uint16_t>(firstOpenGroup);
                plan.nextTile = static_cast<uint16_t>(firstOpenTile);
                if (!wait) return false;
                if (!madeProgress) {
                    const auto start = GetSystemCycle();
                    while (GetSystemCycle() - start < 100) {}
                }
            } else if (m == 1U) {
                plan.nextMatrix = 0U;
                plan.nextGroup = 0U;
                plan.nextTile = 0U;
                if (dw2Only) return false;
            } else {
                plan.pending = false;
                return true;
            }
        }
        return true;
    }

    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void CollectTsRsg(TsRsgPlan& plan) const
    {
        plan.count = 0U;
        plan.sibCount = 0U;
        plan.nextMatrix = 1U;
        plan.nextGroup = 0U;
        plan.nextTile = 0U;
        plan.pending = false;
        plan.collected = true;
        if (!TsRsgActive()) return;
        const uint32_t selfNode = rank / preReduceNodeRanks;
        const uint32_t numNodes = (world + preReduceNodeRanks - 1U) / preReduceNodeRanks;
        for (uint32_t s = home; s < slots; ++s) {
            if (!ReadGmByPassDCache(Active(rank) + s)) continue;
            const int32_t g = ReadGmByPassDCache(map + rank * slots + s);
            if (g < 0 || static_cast<uint32_t>(g) >= world * home) continue;
            const uint32_t owner = static_cast<uint32_t>(g) / home;
            const uint32_t ownerNode = owner / preReduceNodeRanks;
            const uint32_t totalContribs = CountTotalExpertContribs(static_cast<uint32_t>(g), owner);
            if (totalContribs < 6U) continue;
            const bool includeOwnerNode = IncludeOwnerNodeForExpert(numNodes, totalContribs);
            if (!includeOwnerNode && ownerNode == selfNode) continue;

            const uint32_t savedSibCount = plan.sibCount;
            TsRsgGroup grp{};
            grp.repSlot = static_cast<uint8_t>(s);
            grp.owner = static_cast<uint8_t>(owner);
            uint32_t curNode = UINT32_MAX;
            uint32_t pNodes = 0U;
            uint32_t curSibBegin = plan.sibCount;
            uint32_t curSibCnt = 0U;
            uint32_t myNodeIdx = UINT32_MAX;
            bool overflow = false;
            bool isSelfMember = false;
            uint8_t mySubIdx = 0U;
            uint8_t mySubCount = 0U;

            const auto flushCurNode = [&]() __aicore__ {
                if (curNode == UINT32_MAX || curSibCnt == 0U) return;
                if (curSibCnt > kMaxNodeSibs || pNodes >= kMaxTsRsgNodes) {
                    overflow = true;
                    return;
                }
                grp.nodes[pNodes].Set(curSibBegin, curSibCnt);
                if (curNode == selfNode) {
                    myNodeIdx = pNodes;
                    mySubCount = static_cast<uint8_t>(curSibCnt);
                }
                ++pNodes;
                curSibBegin = plan.sibCount;
                curSibCnt = 0U;
            };

            uint32_t ownerNodeCount = 0U;
            for (uint32_t p = 0U; p < world && !overflow; ++p) {
                const uint32_t node = p / preReduceNodeRanks;
                for (uint32_t ps = home; ps < slots; ++ps) {
                    if (ReadGmByPassDCache(map + p * slots + ps) != g) continue;
                    if (!ReadGmByPassDCache(Active(p) + ps)) continue;
                    if (!includeOwnerNode && node == ownerNode) {
                        if (++ownerNodeCount > kMaxNodeSibs) {
                            overflow = true;
                            break;
                        }
                        continue;
                    }
                    if (node != curNode) {
                        flushCurNode();
                        if (overflow) break;
                        curNode = node;
                        curSibBegin = plan.sibCount;
                        curSibCnt = 0U;
                    }
                    if (curSibCnt >= kMaxNodeSibs || plan.sibCount >= kMaxTsRsgSibs) {
                        overflow = true;
                        break;
                    }
                    if (node == selfNode && p == rank && ps == s) {
                        isSelfMember = true;
                        mySubIdx = static_cast<uint8_t>(curSibCnt);
                    }
                    plan.sibs[plan.sibCount++] = static_cast<uint16_t>(p * slots + ps);
                    ++curSibCnt;
                }
            }
            flushCurNode();
            if (!overflow && isSelfMember && myNodeIdx < pNodes && mySubCount >= 1U &&
                pNodes >= 3U && pNodes <= kMaxTsRsgNodes &&
                totalContribs >= 6U && totalContribs >= pNodes + 2U && plan.count < kMaxReplicaSlots) {
                grp.nodeCount = static_cast<uint8_t>(pNodes);
                grp.myNodeIdx = static_cast<uint8_t>(myNodeIdx);
                grp.subAnchorIdx = mySubIdx;
                grp.subAnchorCount = mySubCount;
                plan.groups[plan.count++] = grp;
            } else {
                plan.sibCount = savedSibCount;
            }
        }
        plan.pending = (plan.count > 0U);
    }

    __aicore__ inline void CompleteTsRsgHandoff(TsRsgPlan& plan) const
    {
        if (plan.aiv0Reply != nullptr && !plan.handedOff) {
            plan.handedOff = true;
            DataSyncBarrier<MemDsbT::ALL>();
            WriteGmByPassDCache(plan.aiv0Reply, kTsRsgComplete);
            DataSyncBarrier<MemDsbT::ALL>();
        }
    }

    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void TsRsgFp32Tile(const TsRsgPlan& plan, const TsRsgGroup& grp,
                                         uint32_t matrix, uint64_t tile, uint32_t cols,
                                         uint32_t stagedBank = UINT32_MAX) const
    {
        static_assert(kGradTileM == 128U && kGradTileN == 256U);
        constexpr uint32_t Rows = 64U;
        constexpr uint32_t n = Rows * kGradTileN;
        LocalTensor<float> sum(TPosition::VECCALC, 0, n);
        LocalTensor<float> value(TPosition::VECCALC, n * sizeof(float), n);
        LocalTensor<float> nextValue(TPosition::VECCALC, 2U * n * sizeof(float), n);
        const uint32_t nc = cols / kGradTileN;
        const uint64_t halfRow = tile / nc;
        const uint64_t block = (halfRow / 2U) * nc + tile % nc;
        const uint64_t tileOffset = (2ULL * block + (halfRow & 1U)) * uint64_t(kGradTileM * kGradTileN);
        const uint32_t pCount = grp.nodeCount;
        const uint32_t myIdx = grp.myNodeIdx;
        DataCopyExtParams stCp{Rows, kGradTileN * uint32_t(sizeof(float)), 0, 0, 0};
        const auto providerId = [&](uint32_t ni) __aicore__ -> uint32_t {
            const auto& nr = grp.nodes[ni];
            return plan.sibs[nr.Begin() + static_cast<uint32_t>(tile % nr.Count())];
        };
        const auto loadDirect = [&](LocalTensor<float> dst, GM_ADDR addr) __aicore__ {
            GlobalTensor<float> gm;
            gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(addr));
            gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopy(dst, gm, n);
        };
        const auto nodeAddr = [&](uint32_t ni, uint64_t stripBytesOff) __aicore__ -> GM_ADDR {
            const uint32_t pid = providerId(ni);
            return Partial(pid / slots, pid % slots, matrix) + tileOffset * sizeof(float) + stripBytesOff;
        };
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (tsRsgScratch != nullptr) {
            if (pCount - 1U <= kTsRsgWaveCap && pCount - 1U <= tsRsgScratchTiles) {
                uint8_t slotForNode[kMaxTsRsgNodes]{};
                if (stagedBank != UINT32_MAX) {
                    uint32_t rSlot = stagedBank * kTsRsgWaveCap;
                    for (uint32_t ni = 0U; ni < pCount; ++ni) {
                        if (ni == myIdx) continue;
                        slotForNode[ni] = static_cast<uint8_t>(rSlot++);
                    }
                } else {
                    uint32_t rSlot = 0U;
                    for (uint32_t ni = 0U; ni < pCount; ++ni) {
                        if (ni == myIdx) continue;
                        const uint32_t pid = providerId(ni);
                        GM_ADDR src = Partial(rank, pid % slots, matrix) + tileOffset * sizeof(float);
                        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                            tsRsgScratch + uint64_t(rSlot) * partialBytes, src, nullptr, partialBytes,
                            pid / slots, tsRsgQp);
                        slotForNode[ni] = static_cast<uint8_t>(rSlot++);
                    }
                    for (uint32_t ni = 0U; ni < pCount; ++ni) {
                        if (ni == myIdx) continue;
                        aclshmemx_udma_qp_quiet(static_cast<int>(providerId(ni) / slots), tsRsgQp);
                    }
                    DataSyncBarrier<MemDsbT::ALL>();
                }
                const auto stagedOrLocalAddr = [&](uint32_t ni, uint64_t stripBytesOff) __aicore__ -> GM_ADDR {
                    if (ni == myIdx) return nodeAddr(ni, stripBytesOff);
                    return tsRsgScratch + uint64_t(slotForNode[ni]) * partialBytes + stripBytesOff;
                };
                for (uint32_t j = 0U; j < kGradTileM; j += Rows) {
                    const uint64_t stripBytesOff = uint64_t(j) * kGradTileN * sizeof(float);
                    Fence<HardEvent::V_MTE2>();
                    loadDirect(sum, stagedOrLocalAddr(0U, stripBytesOff));
                    loadDirect(value, stagedOrLocalAddr(1U, stripBytesOff));
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    for (uint32_t ni = 1U; ni < pCount; ++ni) {
                        const bool alt = ((ni - 1U) & 1U) != 0U;
                        WaitFlag<HardEvent::MTE2_V>(alt ? EVENT_ID1 : EVENT_ID0);
                        if (ni + 1U < pCount) {
                            if (ni > 1U) Fence<HardEvent::V_MTE2>();
                            loadDirect(alt ? value : nextValue, stagedOrLocalAddr(ni + 1U, stripBytesOff));
                            SetFlag<HardEvent::MTE2_V>(alt ? EVENT_ID0 : EVENT_ID1);
                        }
                        LocalTensor<float> cur = alt ? nextValue : value;
                        for (uint32_t k = 0; k < n; k += vectorElements) {
                            Add(sum[k], sum[k], cur[k], vectorElements);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    GlobalTensor<float> repGm;
                    repGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                        Partial(rank, grp.repSlot, matrix) + tileOffset * sizeof(float) + stripBytesOff));
                    repGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    Fence<HardEvent::V_MTE3>();
                    DataCopyPad(repGm, sum, stCp);
                    Fence<HardEvent::MTE3_V>();
                    Fence<HardEvent::MTE3_MTE2>();
                }
                Fence<HardEvent::MTE3_S>();
                return;
            }
            const uint32_t waveRemotes = (tsRsgScratchTiles >= kTsRsgScratchTiles) ? kTsRsgWaveRemotes : 3U;
            uint32_t waveStarts[kMaxTsRsgNodes + 1U]{};
            uint32_t numWaves = 0U;
            {
                uint32_t ni = 0U;
                while (ni < pCount) {
                    waveStarts[numWaves++] = ni;
                    uint32_t rem = 0U;
                    while (ni < pCount && (ni == myIdx || rem < waveRemotes)) {
                        if (ni != myIdx) ++rem;
                        ++ni;
                    }
                }
                waveStarts[numWaves] = pCount;
            }
            const auto postWave = [&](uint32_t w, uint32_t bank) __aicore__ {
                uint32_t slot = bank * waveRemotes;
                for (uint32_t ni = waveStarts[w]; ni < waveStarts[w + 1U]; ++ni) {
                    if (ni == myIdx) continue;
                    const uint32_t pid = providerId(ni);
                    GM_ADDR src = Partial(rank, pid % slots, matrix) + tileOffset * sizeof(float);
                    aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                        tsRsgScratch + uint64_t(slot++) * partialBytes, src, nullptr, partialBytes,
                        pid / slots, tsRsgQp);
                }
            };
            const auto quietWave = [&](uint32_t w) __aicore__ {
                for (uint32_t ni = waveStarts[w]; ni < waveStarts[w + 1U]; ++ni) {
                    if (ni == myIdx) continue;
                    aclshmemx_udma_qp_quiet(static_cast<int>(providerId(ni) / slots), tsRsgQp);
                }
                DataSyncBarrier<MemDsbT::ALL>();
            };
            GM_ADDR spillBase = tsRsgScratch + uint64_t(2U * waveRemotes) * partialBytes;
            postWave(0U, 0U);
            for (uint32_t w = 0U; w < numWaves; ++w) {
                const uint32_t curBank = w & 1U;
                quietWave(w);
                if (w + 1U < numWaves) postWave(w + 1U, curBank ^ 1U);
                const uint32_t wBegin = waveStarts[w];
                const uint32_t wEnd = waveStarts[w + 1U];
                uint8_t slotForW[kMaxTsRsgNodes]{};
                uint32_t slot = curBank * waveRemotes;
                for (uint32_t ni = wBegin; ni < wEnd; ++ni) {
                    if (ni != myIdx) slotForW[ni] = static_cast<uint8_t>(slot++);
                }
                const auto wAddr = [&](uint32_t ni, uint64_t stripBytesOff) __aicore__ -> GM_ADDR {
                    if (ni == myIdx) return nodeAddr(ni, stripBytesOff);
                    return tsRsgScratch + uint64_t(slotForW[ni]) * partialBytes + stripBytesOff;
                };
                for (uint32_t j = 0U; j < kGradTileM; j += Rows) {
                    const uint64_t stripBytesOff = uint64_t(j) * kGradTileN * sizeof(float);
                    Fence<HardEvent::V_MTE2>();
                    loadDirect(sum, (w == 0U) ? wAddr(wBegin, stripBytesOff) : (spillBase + stripBytesOff));
                    const uint32_t firstAdd = (w == 0U) ? (wBegin + 1U) : wBegin;
                    if (firstAdd < wEnd) {
                        loadDirect(value, wAddr(firstAdd, stripBytesOff));
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                        for (uint32_t ni = firstAdd; ni < wEnd; ++ni) {
                            const bool alt = ((ni - firstAdd) & 1U) != 0U;
                            WaitFlag<HardEvent::MTE2_V>(alt ? EVENT_ID1 : EVENT_ID0);
                            if (ni + 1U < wEnd) {
                                if (ni > firstAdd) Fence<HardEvent::V_MTE2>();
                                loadDirect(alt ? value : nextValue, wAddr(ni + 1U, stripBytesOff));
                                SetFlag<HardEvent::MTE2_V>(alt ? EVENT_ID0 : EVENT_ID1);
                            }
                            LocalTensor<float> cur = alt ? nextValue : value;
                            for (uint32_t k = 0; k < n; k += vectorElements) {
                                Add(sum[k], sum[k], cur[k], vectorElements);
                            }
                            PipeBarrier<PIPE_V>();
                        }
                    } else {
                        Fence<HardEvent::MTE2_V>();
                    }
                    GM_ADDR outAddr = (w + 1U < numWaves)
                                          ? (spillBase + stripBytesOff)
                                          : (Partial(rank, grp.repSlot, matrix) + tileOffset * sizeof(float) + stripBytesOff);
                    GlobalTensor<float> outGm;
                    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outAddr));
                    outGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    Fence<HardEvent::V_MTE3>();
                    DataCopyPad(outGm, sum, stCp);
                    Fence<HardEvent::MTE3_V>();
                    Fence<HardEvent::MTE3_MTE2>();
                }
                Fence<HardEvent::MTE3_S>();
            }
            return;
        }
#endif
        for (uint32_t j = 0U; j < kGradTileM; j += Rows) {
            const uint64_t stripBytesOff = uint64_t(j) * kGradTileN * sizeof(float);
            Fence<HardEvent::V_MTE2>();
            loadDirect(sum, nodeAddr(0U, stripBytesOff));
            loadDirect(value, nodeAddr(1U, stripBytesOff));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t ni = 1U; ni < pCount; ++ni) {
                const bool alt = ((ni - 1U) & 1U) != 0U;
                WaitFlag<HardEvent::MTE2_V>(alt ? EVENT_ID1 : EVENT_ID0);
                if (ni + 1U < pCount) {
                    if (ni > 1U) Fence<HardEvent::V_MTE2>();
                    loadDirect(alt ? value : nextValue, nodeAddr(ni + 1U, stripBytesOff));
                    SetFlag<HardEvent::MTE2_V>(alt ? EVENT_ID0 : EVENT_ID1);
                }
                LocalTensor<float> cur = alt ? nextValue : value;
                for (uint32_t k = 0; k < n; k += vectorElements) {
                    Add(sum[k], sum[k], cur[k], vectorElements);
                }
                PipeBarrier<PIPE_V>();
            }
            GlobalTensor<float> repGm;
            repGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                Partial(rank, grp.repSlot, matrix) + tileOffset * sizeof(float) + stripBytesOff));
            repGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(repGm, sum, stCp);
            Fence<HardEvent::MTE3_V>();
            Fence<HardEvent::MTE3_MTE2>();
        }
        Fence<HardEvent::MTE3_S>();
    }

    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline bool DrainTsRsg(TsRsgPlan& plan, uint32_t worker, uint32_t workers,
                                      bool wait = false, uint32_t maxTiles = UINT32_MAX) const
    {
        if (!plan.pending || plan.count == 0U) {
            plan.pending = false;
            CompleteTsRsgHandoff(plan);
            return true;
        }
        uint32_t tsWorkers = workers;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (tsRsgWorkers > 0U) {
            tsWorkers = tsRsgWorkers;
        } else if (ownerWorkers > 0U && ownerTotalQps > workers) {
            const uint32_t avail = ownerTotalQps - workers;
            tsWorkers = avail < ownerLaneLimit ? avail : ownerLaneLimit;
            if (workers < tsWorkers) tsWorkers = workers;
        }
#endif
        if (worker >= tsWorkers) {
            plan.pending = false;
            CompleteTsRsgHandoff(plan);
            return true;
        }
        const uint64_t epoch = Epoch();
        const uint64_t preEpoch = epoch | kPreReducedFlag;
        const uint64_t tsEpoch = epoch | kTsRsgFlag;
        uint32_t budget = maxTiles;
        const auto atOrAfterCut = [&](uint32_t curM, uint32_t curG, uint64_t curT) __aicore__ -> bool {
            if (curM != plan.handoffMatrix) return curM < plan.handoffMatrix;
            if (curG != plan.handoffGroup) return curG > plan.handoffGroup;
            return curT >= uint64_t(plan.handoffCut);
        };
        while (plan.pending) {
            const uint32_t m = plan.nextMatrix;
            const uint64_t totalTiles = tileCount[m];
            const uint32_t cols = OutputCols(m);
            const uint32_t nc = cols / kGradTileN;
            uint32_t firstOpenGroup = plan.count;
            uint32_t firstOpenTile = 0U;
            bool madeProgress = false;
            for (uint32_t gIdx = plan.nextGroup; gIdx < plan.count; ++gIdx) {
                const auto& grp = plan.groups[gIdx];
                const uint32_t pCount = grp.nodeCount;
                const uint64_t subCount = grp.subAnchorCount ? uint64_t(grp.subAnchorCount) : 1ULL;
                const uint64_t groupStride = uint64_t(pCount) * subCount;
                const uint64_t baseTile = uint64_t(grp.myNodeIdx) + uint64_t(pCount) * grp.subAnchorIdx +
                                          groupStride * worker;
                const uint64_t stride = groupStride * tsWorkers;
                const uint64_t startTile = (gIdx == plan.nextGroup && plan.nextTile)
                                               ? uint64_t(plan.nextTile)
                                               : baseTile;
                const auto advanceAfter = [&](uint64_t doneTile) __aicore__ {
                    if (firstOpenGroup < plan.count) {
                        plan.nextGroup = static_cast<uint16_t>(firstOpenGroup);
                        plan.nextTile = static_cast<uint16_t>(firstOpenTile);
                    } else if (doneTile + stride < totalTiles) {
                        plan.nextGroup = static_cast<uint16_t>(gIdx);
                        plan.nextTile = static_cast<uint16_t>(doneTile + stride);
                    } else if (gIdx + 1U < plan.count) {
                        plan.nextGroup = static_cast<uint16_t>(gIdx + 1U);
                        plan.nextTile = 0U;
                    } else if (m == 1U) {
                        plan.nextMatrix = 0U;
                        plan.nextGroup = 0U;
                        plan.nextTile = 0U;
                    } else {
                        plan.pending = false;
                        CompleteTsRsgHandoff(plan);
                        return true;
                    }
                    return false;
                };
                const bool canPrefetch =
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                    (tsRsgScratch != nullptr && tsRsgScratchTiles >= kTsRsgScratchTiles &&
                     pCount - 1U <= kTsRsgWaveCap && (wait || budget > 1U));
#else
                    false;
#endif
                bool staged = false;
                uint64_t stagedTile = 0U;
                uint8_t stagedBank = 0U;
                const auto flushStaged = [&](bool postNext, uint64_t nextTileVal) __aicore__ {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                    const auto postTile = [&](uint64_t tVal, uint32_t bank) __aicore__ {
                        const uint64_t hr = tVal / nc;
                        const uint64_t blk = (hr / 2U) * nc + tVal % nc;
                        const uint64_t tOff = (2ULL * blk + (hr & 1U)) * uint64_t(kGradTileM * kGradTileN);
                        uint32_t rSlot = bank * kTsRsgWaveCap;
                        for (uint32_t ni = 0U; ni < pCount; ++ni) {
                            if (ni == grp.myNodeIdx) continue;
                            const auto& nr = grp.nodes[ni];
                            const uint32_t pid = plan.sibs[nr.Begin() + static_cast<uint32_t>(tVal % nr.Count())];
                            GM_ADDR src = Partial(rank, pid % slots, m) + tOff * sizeof(float);
                            aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                                tsRsgScratch + uint64_t(rSlot++) * partialBytes, src, nullptr, partialBytes,
                                pid / slots, tsRsgQp);
                        }
                    };
                    for (uint32_t ni = 0U; ni < pCount; ++ni) {
                        if (ni == grp.myNodeIdx) continue;
                        const auto& nr = grp.nodes[ni];
                        const uint32_t pid = plan.sibs[nr.Begin() + static_cast<uint32_t>(stagedTile % nr.Count())];
                        aclshmemx_udma_qp_quiet(static_cast<int>(pid / slots), tsRsgQp);
                    }
                    DataSyncBarrier<MemDsbT::ALL>();
                    if (postNext) postTile(nextTileVal, stagedBank ^ 1U);
                    SyncFunc<HardEvent::S_MTE2>();
                    TsRsgFp32Tile(plan, grp, m, stagedTile, cols, stagedBank);
                    DataSyncBarrier<MemDsbT::ALL>();
                    WriteGmByPassDCache(Flags(rank, grp.repSlot, m) + stagedTile * kEpochLineWords, tsEpoch);
                    DataSyncBarrier<MemDsbT::ALL>();
                    madeProgress = true;
                    if (postNext) {
                        stagedTile = nextTileVal;
                        stagedBank ^= 1U;
                    } else {
                        staged = false;
                    }
#else
                    (void)postNext;
                    (void)nextTileVal;
                    (void)nc;
                    (void)stagedTile;
                    (void)stagedBank;
#endif
                };
                for (uint64_t tile = startTile; tile < totalTiles; tile += stride) {
                    if (!staged && wait && plan.assistParity == 0U && !plan.handedOff &&
                        plan.aiv1Arrived != nullptr && plan.aiv0Reply != nullptr &&
                        ReadGmByPassDCache(plan.aiv1Arrived) != 0ULL) {
                        plan.handoffMatrix = static_cast<uint8_t>(m);
                        plan.handoffGroup = static_cast<uint8_t>(gIdx);
                        plan.handoffCut = static_cast<uint16_t>(tile);
                        plan.assistParity = 1U;
                        plan.handedOff = true;
                        const uint64_t reply = kTsRsgAssistTag | (uint64_t(m) << 40) |
                                               (uint64_t(gIdx) << 24) | tile;
                        DataSyncBarrier<MemDsbT::ALL>();
                        WriteGmByPassDCache(plan.aiv0Reply, reply);
                        DataSyncBarrier<MemDsbT::ALL>();
                    }
                    if (plan.assistParity != 0U && atOrAfterCut(m, gIdx, tile)) {
                        const uint64_t step = (tile - baseTile) / stride;
                        if ((step & 1ULL) != uint64_t(plan.assistParity - 1U)) continue;
                    }
                    const uint64_t flagIdx = tile * kEpochLineWords;
                    __gm__ uint64_t* repFlag = Flags(rank, grp.repSlot, m) + flagIdx;
                    const uint64_t repVal = ReadGmByPassDCache(repFlag);
                    if (repVal == tsEpoch) continue;  // Already TS-RSG reduced; idempotent.
                    bool ready = true;
                    for (uint32_t ni = 0U; ready && ni < pCount; ++ni) {
                        const auto& nr = grp.nodes[ni];
                        const uint32_t pid = plan.sibs[nr.Begin() + static_cast<uint32_t>(tile % nr.Count())];
                        const uint64_t expected = (nr.Count() >= 2U) ? preEpoch : epoch;
                        if (ReadGmByPassDCache(Flags(pid / slots, pid % slots, m) + flagIdx) != expected) {
                            ready = false;
                        }
                    }
                    if (!ready) {
                        if (staged) {
                            flushStaged(false, 0U);
                            if (!wait && --budget == 0U) {
                                if (firstOpenGroup == plan.count) {
                                    firstOpenGroup = gIdx;
                                    firstOpenTile = static_cast<uint32_t>(tile);
                                }
                                return advanceAfter(stagedTile);
                            }
                        }
                        if (firstOpenGroup == plan.count) {
                            firstOpenGroup = gIdx;
                            firstOpenTile = static_cast<uint32_t>(tile);
                        }
                        continue;
                    }
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                    if (canPrefetch) {
                        if (!staged) {
                            const uint64_t hr = tile / nc;
                            const uint64_t blk = (hr / 2U) * nc + tile % nc;
                            const uint64_t tOff = (2ULL * blk + (hr & 1U)) * uint64_t(kGradTileM * kGradTileN);
                            uint32_t rSlot = 0U;
                            for (uint32_t ni = 0U; ni < pCount; ++ni) {
                                if (ni == grp.myNodeIdx) continue;
                                const auto& nr = grp.nodes[ni];
                                const uint32_t pid = plan.sibs[nr.Begin() + static_cast<uint32_t>(tile % nr.Count())];
                                GM_ADDR src = Partial(rank, pid % slots, m) + tOff * sizeof(float);
                                aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                                    tsRsgScratch + uint64_t(rSlot++) * partialBytes, src, nullptr, partialBytes,
                                    pid / slots, tsRsgQp);
                            }
                            staged = true;
                            stagedTile = tile;
                            stagedBank = 0U;
                            continue;
                        }
                        const bool pipelineNext = (wait || budget > 1U);
                        flushStaged(pipelineNext, tile);
                        if (!wait && --budget == 0U) {
                            return advanceAfter(pipelineNext ? tile : stagedTile);
                        }
                        if (!wait && staged && budget == 1U) {
                            flushStaged(false, 0U);
                            --budget;
                            return advanceAfter(tile);
                        }
                        continue;
                    }
#endif
                    DataSyncBarrier<MemDsbT::ALL>();
                    SyncFunc<HardEvent::S_MTE2>();
                    TsRsgFp32Tile(plan, grp, m, tile, cols);
                    DataSyncBarrier<MemDsbT::ALL>();
                    WriteGmByPassDCache(repFlag, tsEpoch);
                    DataSyncBarrier<MemDsbT::ALL>();
                    madeProgress = true;
                    if (!wait && --budget == 0U) {
                        return advanceAfter(tile);
                    }
                }
                if (staged) {
                    flushStaged(false, 0U);
                    if (!wait && --budget == 0U) {
                        return advanceAfter(stagedTile);
                    }
                }
            }
            if (firstOpenGroup < plan.count) {
                plan.nextGroup = static_cast<uint16_t>(firstOpenGroup);
                plan.nextTile = static_cast<uint16_t>(firstOpenTile);
                if (!wait) return false;
                if (!madeProgress) {
                    const auto start = GetSystemCycle();
                    while (GetSystemCycle() - start < 100) {}
                }
            } else if (m == 1U) {
                plan.nextMatrix = 0U;
                plan.nextGroup = 0U;
                plan.nextTile = 0U;
            } else {
                plan.pending = false;
                CompleteTsRsgHandoff(plan);
                return true;
            }
        }
        CompleteTsRsgHandoff(plan);
        return true;
    }

    __aicore__ inline bool TileReady(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                     uint64_t tile, uint64_t epoch) const
    {
        const uint64_t index = tile * kEpochLineWords;
        if (local && ReadGmByPassDCache(Flags(rank, e, matrix) + index) != epoch) return false;
        for (uint32_t i = table.offsets[e]; i < table.offsets[e + 1]; ++i) {
            uint64_t flagBit = 0ULL;
            const uint32_t id = ResolveContributor(table, i, tile, flagBit);
            const uint64_t expected = epoch | flagBit;
            if (ReadGmByPassDCache(Flags(id / slots, id % slots, matrix) + index) != expected) return false;
        }
        return true;
    }

    // Only guest partials use the FIX block layout. Both 128-row ready
    // flags keep their original logical coordinates. Rows is one complete
    // strip within the acquired half, so a copy never touches its sibling.
    template <uint32_t Rows>
    __aicore__ inline void CopyBf16Partial(LocalTensor<bfloat16_t> dst, GM_ADDR partial, uint32_t row,
                                         uint32_t col, uint32_t cols) const
    {
        static_assert(kGradTileM == 128U && kGradTileN == 256U && kGradTileM % Rows == 0U);
        if (packedPartials) {
            const uint64_t block = uint64_t(row / 256U) * (cols / 256U) + col / 256U;
            const uint64_t start = block * 256U * 256U + (row % 256U) * 256U;
            GlobalTensor<bfloat16_t> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(partial) + start);
            source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopy(dst, source, Rows * kGradTileN);
        } else {
            CopyToUb<Rows>(dst, partial, uint64_t(row) * cols + col, cols);
        }
    }

    // TileReady and its acquire barrier cover the entire 128x256 tile. For
    // exactly one remote contributor, load both halves in one DMA
    // and keep the 32-row FP32 conversion and addition order unchanged.
    __aicore__ inline void SumSingleRemoteBf16(GM_ADDR remote, bool local, GM_ADDR output,
                                             uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t tile = kGradTileM * kGradTileN;
        constexpr uint32_t plane = tile * sizeof(bfloat16_t);
        constexpr uint32_t work = vectorElements * sizeof(float);
        static_assert(tile % vectorElements == 0 && 2 * plane + 2 * work == 192U * 1024U);
        // KiB [0,64) local/result, [64,128) remote, [128,160) tmp,
        // [160,192) accumulator. Same UB extent as the two-strip path.
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, tile);
        LocalTensor<bfloat16_t> partial(TPosition::VECCALC, plane, tile);
        LocalTensor<float> tmp(TPosition::VECCALC, 2 * plane, vectorElements);
        LocalTensor<float> sum(TPosition::VECCALC, 2 * plane + work, vectorElements);
        const uint64_t start = uint64_t(row) * cols + col;
        Fence<HardEvent::V_MTE2>();
        CopyBf16Partial<kGradTileM>(partial, remote, row, col, cols);
        if (local) CopyToUb<kGradTileM, bfloat16_t, true>(value, output, start, cols);
        Fence<HardEvent::MTE2_V>();
#if defined(__DAV_C310_VEC__)
        if (bf16RegisterSum) {
            static_assert(tile == 128U * 256U);
            auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(value.GetPhyAddr());
            auto* src = reinterpret_cast<__ubuf__ bfloat16_t*>(partial.GetPhyAddr());
            if (local) {
                __VEC_SCOPE__ { AddReplicaInRegisters<true>(dst, src); }
            } else {
                __VEC_SCOPE__ { AddReplicaInRegisters<false>(dst, src); }
            }
            Store<kGradTileM, bfloat16_t, true>(value, output, start, cols);
            Fence<HardEvent::MTE3_S>();
            return;
        }
#endif
        for (uint32_t i = 0; i < tile; i += vectorElements) {
            if (local) Cast(sum, value[i], RoundMode::CAST_NONE, vectorElements);
            else Duplicate(sum, 0.0f, vectorElements);
            Cast(tmp, partial[i], RoundMode::CAST_NONE, vectorElements);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, tmp, vectorElements);
            PipeBarrier<PIPE_V>();
            Cast(value[i], sum, RoundMode::CAST_RINT, vectorElements);
            // Retire this read before reusing the two FP32 workspaces.
            PipeBarrier<PIPE_V>();
        }
        // Store includes V->MTE3 and both MTE3->V/MTE2 reuse edges.
        Store<kGradTileM, bfloat16_t, true>(value, output, start, cols);
        Fence<HardEvent::MTE3_S>();
    }

#if defined(__DAV_C310_VEC__)
    // The 128x256 home and two replica planes exactly occupy the existing
    // 192 KiB workspace. TileReady acquired all three writers before entry.
    __aicore__ inline void SumTwoRemoteBf16(const Contributors& table, uint32_t first, bool local, uint32_t matrix,
                                           GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t tile = kGradTileM * kGradTileN;
        constexpr uint32_t plane = tile * sizeof(bfloat16_t);
        static_assert(tile == 128U * 256U && 3 * plane == 192U * 1024U);
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, tile);
        LocalTensor<bfloat16_t> partials(TPosition::VECCALC, plane, 2 * tile);
        const uint64_t start = uint64_t(row) * cols + col;
        const uint32_t lhs = table.ids.Get(first) & kSlotIdMask, rhs = table.ids.Get(first + 1U) & kSlotIdMask;
        Fence<HardEvent::V_MTE2>();
        CopyBf16Partial<kGradTileM>(partials, Partial(lhs / slots, lhs % slots, matrix), row, col, cols);
        CopyBf16Partial<kGradTileM>(partials[tile], Partial(rhs / slots, rhs % slots, matrix), row, col, cols);
        if (local) CopyToUb<kGradTileM, bfloat16_t, true>(value, output, start, cols);
        Fence<HardEvent::MTE2_V>();
        auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(value.GetPhyAddr());
        auto* src = reinterpret_cast<__ubuf__ bfloat16_t*>(partials.GetPhyAddr());
        if (local) {
            __VEC_SCOPE__ { AddReplicaInRegisters<true, true>(dst, src); }
        } else {
            __VEC_SCOPE__ { AddReplicaInRegisters<false, true>(dst, src); }
        }
        Store<kGradTileM, bfloat16_t, true>(value, output, start, cols);
        Fence<HardEvent::MTE3_S>();
    }
#endif

    template <uint32_t Rows, bool Prefetch>
    __aicore__ inline void SumTileStrips(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                         GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t n = Rows * kGradTileN;
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, n);
        LocalTensor<float> tmp(TPosition::VECCALC, n * sizeof(bfloat16_t), n);
        LocalTensor<float> sum(TPosition::VECCALC, n * (sizeof(bfloat16_t) + sizeof(float)), n);
        LocalTensor<bfloat16_t> nextValue(TPosition::VECCALC, n * (sizeof(bfloat16_t) + 2 * sizeof(float)), n);
        const uint32_t first = table.offsets[e], end = table.offsets[e + 1];
        const auto remote = [&](uint32_t i) __aicore__ {
            const uint32_t id = table.ids.Get(i) & kSlotIdMask;
            return Partial(id / slots, id % slots, matrix);
        };
        const auto accumulate = [&](LocalTensor<bfloat16_t> input) __aicore__ {
            for (uint32_t i = 0; i < n; i += vectorElements)
                Cast(tmp[i], input[i], RoundMode::CAST_NONE, vectorElements);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < n; i += vectorElements)
                Add(sum[i], sum[i], tmp[i], vectorElements);
            PipeBarrier<PIPE_V>();
        };
        for (uint32_t j = 0; j < kGradTileM; j += Rows) {
            const uint64_t start = uint64_t(row + j) * cols + col;
            if (local) {
                Load<Rows, bfloat16_t, true>(value, output, start, cols);
                for (uint32_t i = 0; i < n; i += vectorElements)
                    Cast(sum[i], value[i], RoundMode::CAST_NONE, vectorElements);
            } else {
                for (uint32_t i = 0; i < n; i += vectorElements)
                    Duplicate(sum[i], 0.0f, vectorElements);
            }
            PipeBarrier<PIPE_V>();
            if (Prefetch && end - first > 1) {
                Fence<HardEvent::V_MTE2>();
                CopyBf16Partial<Rows>(value, remote(first), row + j, col, cols);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                for (uint32_t i = first; i < end; ++i) {
                    const bool alternate = (i - first) & 1U;
                    WaitFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID1 : EVENT_ID0);
                    if (i + 1 < end) {
                        if (i != first) Fence<HardEvent::V_MTE2>();
                        CopyBf16Partial<Rows>(alternate ? value : nextValue, remote(i + 1), row + j, col, cols);
                        SetFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID0 : EVENT_ID1);
                    }
                    // The next copy can overlap this cast/add. Addition still
                    // follows the original rank/slot order.
                    accumulate(alternate ? nextValue : value);
                }
            } else {
                for (uint32_t i = first; i < end; ++i) {
                    Fence<HardEvent::V_MTE2>();
                    CopyBf16Partial<Rows>(value, remote(i), row + j, col, cols);
                    Fence<HardEvent::MTE2_V>();
                    accumulate(value);
                }
            }
            for (uint32_t i = 0; i < n; i += vectorElements)
                Cast(value[i], sum[i], RoundMode::CAST_RINT, vectorElements);
            Store<Rows, bfloat16_t, true>(value, output, start, cols);
        }
        // The output belongs to this worker until the final write retires.
        Fence<HardEvent::MTE3_S>();
    }

    template <uint32_t Rows, bool Prefetch, bool ContigOut = false>
    __aicore__ inline void SumFp32TileStrips(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                             GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols,
                                             GM_ADDR staged = nullptr, uint32_t stagedMask = 1U,
                                             uint32_t waveOffset = 0U, uint32_t waveCount = 0U) const
    {
        constexpr uint32_t n = Rows * kGradTileN;
        // 64-row prefetch uses 3 * 64 KiB = 192 KiB UB (matching BF16 SumTileStrips<64, true>).
        LocalTensor<float> sum(TPosition::VECCALC, 0, n);
        LocalTensor<float> value(TPosition::VECCALC, n * sizeof(float), n);
        LocalTensor<float> nextValue(TPosition::VECCALC, 2 * n * sizeof(float), n);
        const uint32_t first = table.offsets[e] + waveOffset;
        const uint32_t end = waveCount ? (first + waveCount) : table.offsets[e + 1];
        const uint64_t tileIdx = uint64_t(row / kGradTileM) * (cols / kGradTileN) + (col / kGradTileN);
        const auto copyRemote = [&](LocalTensor<float> dst, uint32_t idx, uint32_t j, uint64_t start) __aicore__ {
            const uint32_t rel = idx - first;
            if (staged != nullptr && rel < 4U && (stagedMask & (1U << rel))) {
                GlobalTensor<float> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(staged) +
                                       (rel * kGradTileM + j) * kGradTileN);
                source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                DataCopy(dst, source, n);
                return;
            }
            bool pre = false;
            const uint32_t id = ResolveContributor(table, idx, tileIdx, pre);
            GM_ADDR partial = Partial(id / slots, id % slots, matrix);
            if (packedPartials) {
                const uint64_t block = uint64_t(row / 256) * (cols / 256) + col / 256;
                const uint64_t packedStart = block * 256 * 256 + (row % 256 + j) * 256;
                GlobalTensor<float> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial) + packedStart);
                source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                DataCopy(dst, source, n);
            } else {
                CopyToUb<Rows>(dst, partial, start, cols);
            }
        };
        const auto accumulate = [&](LocalTensor<float> input) __aicore__ {
            for (uint32_t k = 0; k < n; k += vectorElements)
                Add(sum[k], sum[k], input[k], vectorElements);
            PipeBarrier<PIPE_V>();
        };
        // CP-SAT V2-B1 2D-UB optimal 192 KiB cross-strip pipelining for 1-contributor FP32 tiles:
        // L2-cached local output + back-to-back Load(sum0)+Load(rem0) + overlapped Store(sum0) || Load(sum1)+Load(rem1).
        if constexpr (Prefetch && Rows == 64U && kGradTileM == 128U) {
            if (end - first == 1U) {
                const uint64_t start0 = uint64_t(row) * cols + col;
                const uint64_t start1 = uint64_t(row + 64U) * cols + col;
                const uint64_t outStart0 = ContigOut ? 0ULL : start0;
                const uint64_t outStart1 = ContigOut ? uint64_t(Rows) * kGradTileN : start1;
                const uint32_t outCols = ContigOut ? kGradTileN : cols;
                auto& sum0 = sum;
                auto& rem = value;
                auto& sum1 = nextValue;
                GlobalTensor<float> out0, out1;
                out0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + outStart0);
                out1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + outStart1);
                out0.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                out1.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                constexpr uint32_t bytes = sizeof(float);
                DataCopyExtParams stCp{Rows, kGradTileN * bytes, 0, (outCols - kGradTileN) * bytes, 0};

                Fence<HardEvent::V_MTE2>();
                if (local) {
                    CopyToUb<Rows, float, true>(sum0, output, outStart0, outCols);
                }
                copyRemote(rem, first, 0U, start0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (!local) {
                    for (uint32_t k = 0; k < n; k += vectorElements) Duplicate(sum0[k], 0.0f, vectorElements);
                    PipeBarrier<PIPE_V>();
                }
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                accumulate(rem);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyPad(out0, sum0, stCp);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                if (local) {
                    CopyToUb<Rows, float, true>(sum1, output, outStart1, outCols);
                }
                copyRemote(rem, first, 64U, start1);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if (!local) {
                    for (uint32_t k = 0; k < n; k += vectorElements) Duplicate(sum1[k], 0.0f, vectorElements);
                    PipeBarrier<PIPE_V>();
                }
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                for (uint32_t k = 0; k < n; k += vectorElements)
                    Add(sum1[k], sum1[k], rem[k], vectorElements);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopyPad(out1, sum1, stCp);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                Fence<HardEvent::MTE3_V>();
                Fence<HardEvent::MTE3_S>();
                return;
            }
        }
        for (uint32_t j = 0; j < kGradTileM; j += Rows) {
            const uint64_t start = uint64_t(row + j) * cols + col;
            const uint64_t outStart = ContigOut ? uint64_t(j) * kGradTileN : start;
            const uint32_t outCols = ContigOut ? kGradTileN : cols;
            if (local) {
                Load<Rows, float, true>(sum, output, outStart, outCols);
            } else {
                for (uint32_t k = 0; k < n; k += vectorElements)
                    Duplicate(sum[k], 0.0f, vectorElements);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (Prefetch) {
                if (end - first > 1) {
                    Fence<HardEvent::V_MTE2>();
                    copyRemote(value, first, j, start);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    for (uint32_t i = first; i < end; ++i) {
                        const bool alternate = ((i - first) & 1U) != 0U;
                        WaitFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID1 : EVENT_ID0);
                        if (i + 1 < end) {
                            if (i != first) Fence<HardEvent::V_MTE2>();
                            copyRemote(alternate ? value : nextValue, i + 1, j, start);
                            SetFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID0 : EVENT_ID1);
                        }
                        // Overlap remote HCCS MTE2 read with vector Add while preserving exact summation order.
                        accumulate(alternate ? nextValue : value);
                    }
                } else if (end - first == 1) {
                    Fence<HardEvent::V_MTE2>();
                    copyRemote(value, first, j, start);
                    Fence<HardEvent::MTE2_V>();
                    accumulate(value);
                }
            } else {
                for (uint32_t i = first; i < end; ++i) {
                    Fence<HardEvent::V_MTE2>();
                    copyRemote(value, i, j, start);
                    Fence<HardEvent::MTE2_V>();
                    accumulate(value);
                }
            }
            Store<Rows, float, true>(sum, output, outStart, outCols);
        }
        Fence<HardEvent::MTE3_S>();
    }

    template <bool KnownPrefetch = false>
    __aicore__ inline void SumTile(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                   GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols,
                                   GM_ADDR staged = nullptr, uint32_t stagedMask = 0U) const
    {
        // The Ascend 950 prefetch path uses 192 KiB of UB with 64-row transfers.
        if (fp32) {
            if ((KnownPrefetch || prefetchRemote)) {
                SumFp32TileStrips<2 * vectorRows, true>(table, e, local, matrix, output, row, col, cols, staged, stagedMask);
            } else {
                SumFp32TileStrips<vectorRows, false>(table, e, local, matrix, output, row, col, cols);
            }
        } else if ((KnownPrefetch || prefetchRemote) && singleRemoteBf16 && table.offsets[e + 1] - table.offsets[e] == 1U) {
            const uint32_t id = table.ids.Get(table.offsets[e]) & kSlotIdMask;
            SumSingleRemoteBf16(Partial(id / slots, id % slots, matrix), local, output, row, col, cols);
#if defined(__DAV_C310_VEC__)
        } else if ((KnownPrefetch || prefetchRemote) && singleRemoteBf16 && bf16RegisterSum &&
                   table.offsets[e + 1] - table.offsets[e] == 2U) {
            SumTwoRemoteBf16(table, table.offsets[e], local, matrix, output, row, col, cols);
#endif
        } else if ((KnownPrefetch || prefetchRemote)) {
            SumTileStrips<2 * vectorRows, true>(table, e, local, matrix, output, row, col, cols);
        } else {
            SumTileStrips<vectorRows, false>(table, e, local, matrix, output, row, col, cols);
        }
    }

    struct OwnerQueue {
        uint32_t expert, matrix, cols;
        uint64_t head, limit;
        uint32_t completed;
        bool local;
        GM_ADDR output;
        uint32_t worker = 0;
        bool weighted = false;
    };

    __aicore__ inline uint32_t QueueStep(const OwnerQueue& q, uint32_t workers) const
    {
        return q.weighted ? 1U : workers;
    }

    __aicore__ inline uint64_t QueueTile(const OwnerQueue& q, uint64_t pos) const
    {
        return q.weighted ? WeightedOwnerTile(q.worker, pos, 32U, kOwnerWeightLanes) : pos;
    }

    // A final owner drain can acquire several ready tiles of the same
    // worker-strided queue together. This never crosses an unready flag,
    // an out-of-order completion, the eight-bit scan or an assist cut.
    __aicore__ inline uint32_t ReadyRun(const Contributors& table, const OwnerQueue& q,
                                       uint32_t i, uint32_t workers, uint64_t epoch,
                                       bool allowLongRun = false) const
    {
        const uint32_t step = QueueStep(q, workers);
        const uint32_t maxEnd = (i == 0U && fp32) ? (allowLongRun ? 30U : 16U) : 8U;
        uint32_t count = 1;  // The caller already validated q.head + i * step.
        for (uint32_t j = i + 1U; j < maxEnd; ++j) {
            const uint64_t pos = q.head + uint64_t(j) * step;
            if (pos >= q.limit || (q.completed & (1U << j)) ||
                !TileReady(table, q.expert, q.local, q.matrix, QueueTile(q, pos), epoch)) break;
            ++count;
        }
        return count;
    }

#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    // 4-bit mask of UDMA-eligible contributors in [waveBase, min(waveBase + kMaxStagedSources, sources)).
    __aicore__ inline uint32_t OwnerWaveMask(const Contributors& table, uint32_t e, uint32_t waveBase,
                                             uint64_t tile = 0ULL) const
    {
        const uint32_t first = table.offsets[e] + waveBase;
        const uint32_t end = table.offsets[e + 1];
        uint32_t mask = 0U;
        for (uint32_t j = 0; j < kMaxStagedSources && first + j < end; ++j) {
            uint64_t flagBit = 0ULL;
            if (CanPullOwner(ResolveContributor(table, first + j, tile, flagBit) / slots)) mask |= (1U << j);
        }
        return mask;
    }

    __aicore__ inline bool HasAnyOwnerSource(const Contributors& table, uint32_t e) const
    {
        const uint32_t first = table.offsets[e], end = table.offsets[e + 1];
        for (uint32_t i = first; i < end; ++i) {
            const uint32_t raw = table.ids.Get(i);
            if (raw & kTsRsgBit) {
                const auto& tg = table.tsRsgGroups[raw & kSlotIdMask];
                for (uint32_t q = 0U; q < tg.nodeCount; ++q) {
                    const uint16_t ref = tg.nodeRefs[q];
                    const uint32_t id = (ref & kTsRsgNodeGroupFlag)
                                            ? table.shardGroups[ref & kTsRsgNodeGroupMask].ids[0]
                                            : ref;
                    if (CanPullOwner(id / slots)) return true;
                }
            } else {
                uint64_t flagBit = 0ULL;
                if (CanPullOwner(ResolveContributor(table, i, 0ULL, flagBit) / slots)) return true;
            }
        }
        return false;
    }

    // Stage up to kMaxStagedSources (4) UDMA-eligible contributors starting at waveBase into bankPair (0 or 1).
    __aicore__ inline void PostOwnerSources(const Contributors& table, const OwnerQueue& q,
                                           uint64_t tile, uint32_t mask, uint32_t bankPair = 0U,
                                           uint32_t waveBase = 0U) const
    {
        const uint32_t nc = q.cols / kGradTileN;
        const uint64_t halfIndex = tile / nc;
        const uint64_t offset = (2U * ((halfIndex / 2U) * nc + tile % nc) + (halfIndex & 1U)) * partialBytes;
        GM_ADDR bankBase = udmaScratch + uint64_t(bankPair * kMaxStagedSources) * partialBytes;
        const uint32_t first = table.offsets[q.expert] + waveBase;
        const uint32_t end = table.offsets[q.expert + 1];
        for (uint32_t j = 0; j < kMaxStagedSources && first + j < end; ++j) {
            if (!(mask & (1U << j))) continue;
            bool pre = false;
            const uint32_t id = ResolveContributor(table, first + j, tile, pre);
            GM_ADDR src = Partial(rank, id % slots, q.matrix) + offset;
            aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                bankBase + uint64_t(j) * partialBytes, src, nullptr, partialBytes, id / slots, udmaQp);
        }
    }

    __aicore__ inline void WaitOwnerSources(const Contributors& table, uint32_t e, uint32_t mask,
                                            uint64_t tile, uint32_t waveBase = 0U) const
    {
        const uint32_t first = table.offsets[e] + waveBase;
        const uint32_t end = table.offsets[e + 1];
        uint32_t previous = UINT32_MAX;
        for (uint32_t j = 0; j < kMaxStagedSources && first + j < end; ++j) {
            if (!(mask & (1U << j))) continue;
            bool pre = false;
            const uint32_t peer = ResolveContributor(table, first + j, tile, pre) / slots;
            if (peer != previous) aclshmemx_udma_qp_quiet(peer, udmaQp);
            previous = peer;
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }

    // Cross-wave, cross-tile double-buffered UDMA GET pipeline for multi-replica
    // (sources >= 2) FP32 owner reduction. Streams ALL UDMA-eligible contributors
    // 0..R-1 in waves of kMaxStagedSources (4) across the two 4-tile scratch banks,
    // issuing one merged quiet per distinct peer per wave and accumulating FP32
    // partial sums across waves in exact contributor order.
    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void SumUdmaMultiRun(const Contributors& table, const OwnerQueue& q, uint64_t firstPos,
                                           uint32_t step, uint32_t count, uint32_t firstMask,
                                           MegaMoeTrainTimerDevice* timer, bool alreadyPosted = false) const
    {
        static_assert(kGradTileM == 128U && kGradTileN == 256U);
        const uint32_t nc = q.cols / kGradTileN;
        const uint32_t sources = table.offsets[q.expert + 1] - table.offsets[q.expert];
        const uint32_t numWaves = (sources + kMaxStagedSources - 1U) / kMaxStagedSources;
        const uint32_t firstBit = (firstMask & 1U) ? 0U : (firstMask & 2U) ? 1U :
                                  (firstMask & 4U) ? 2U : 3U;
        bool pre0 = false;
        const uint32_t peer0 = firstMask
                                   ? (ResolveContributor(table, table.offsets[q.expert] + firstBit,
                                                         QueueTile(q, firstPos), pre0) / slots)
                                   : UINT32_MAX;
        const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                    : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
        uint32_t curBank = 0U;
        uint32_t postedMask = alreadyPosted ? firstMask : 0U;
        uint32_t curMask = firstMask;
        bool isFirst = true;
        for (uint32_t j = 0; j < count; ++j) {
            const uint64_t pos = firstPos + uint64_t(j) * step;
            const uint64_t tile = QueueTile(q, pos);
            const uint32_t row = tile / nc * kGradTileM, col = tile % nc * kGradTileN;
            MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN,
                                               0, kGradTileM, kGradTileN, j ? 0x47d4U : 0x47d3U, peer0);
            for (uint32_t w = 0; w < numWaves; ++w) {
                const uint32_t waveBase = w * kMaxStagedSources;
                const uint32_t rem = sources - waveBase;
                const uint32_t waveCount = rem < kMaxStagedSources ? rem : kMaxStagedSources;
                const uint32_t waveMask = (w == 0U && isFirst)
                                              ? firstMask
                                              : (postedMask ? curMask : OwnerWaveMask(table, q.expert, waveBase, tile));
                if (waveMask && !postedMask) {
                    PostOwnerSources(table, q, tile, waveMask, curBank, waveBase);
                    postedMask = waveMask;
                }
                if (postedMask) {
                    WaitOwnerSources(table, q.expert, postedMask, tile, waveBase);
                }
                uint32_t nextJ = j, nextW = w + 1U;
                if (nextW >= numWaves) {
                    ++nextJ;
                    nextW = 0U;
                }
                uint32_t nextMask = 0U;
                const uint32_t nextBank = curBank ^ 1U;
                if (nextJ < count) {
                    const uint32_t nextWaveBase = nextW * kMaxStagedSources;
                    const uint64_t nextTile = QueueTile(q, firstPos + uint64_t(nextJ) * step);
                    nextMask = OwnerWaveMask(table, q.expert, nextWaveBase, nextTile);
                    if (nextMask) {
                        PostOwnerSources(table, q, nextTile, nextMask, nextBank, nextWaveBase);
                    }
                }
                // SumFp32TileStrips retires all local MTE2/MTE3 reads via MTE3_S before returning.
                const bool initLocal = (w == 0U) ? q.local : true;
                SumFp32TileStrips<64U, true>(
                    table, q.expert, initLocal, q.matrix, q.output, row, col, q.cols,
                    waveMask ? (udmaScratch + uint64_t(curBank * kMaxStagedSources) * partialBytes) : nullptr,
                    waveMask, waveBase, waveCount);
                curBank = nextBank;
                postedMask = nextMask;
                curMask = nextMask;
                isFirst = false;
            }
        }
    }

    // TileReady acquired both producers before this bounded run. Use a local
    // symmetric address for GET, not the translated MTE peer pointer.
    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void SumUdmaRun(const Contributors& table, const OwnerQueue& q, uint64_t firstPos,
                                    uint32_t step, uint32_t count, MegaMoeTrainTimerDevice* timer) const
    {
        static_assert(kGradTileM == 128U && kGradTileN == 256U);
        const uint32_t contribIdx = table.offsets[q.expert];
        const uint32_t nc = q.cols / kGradTileN;
        const auto pull = [&](uint64_t tile, uint32_t bank) __aicore__ -> uint32_t {
            bool pre = false;
            const uint32_t id = ResolveContributor(table, contribIdx, tile, pre);
            const uint32_t peer = id / slots;
            const uint64_t halfRow = tile / nc;
            const uint64_t block = (halfRow / 2U) * nc + tile % nc;
            GM_ADDR src = Partial(rank, id % slots, q.matrix) + (2U * block + (halfRow & 1U)) * partialBytes;
            aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                udmaScratch + bank * partialBytes, src, nullptr, partialBytes, peer, udmaQp);
            return peer;
        };
        const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                    : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
        uint32_t curPeer = 0U;
        for (uint32_t j = 0; j < count; ++j) {
            const uint64_t pos = firstPos + uint64_t(j) * step;
            const uint64_t tile = QueueTile(q, pos);
            const uint32_t row = tile / nc * kGradTileM, col = tile % nc * kGradTileN;
            if (!j) curPeer = pull(tile, 0U);
            MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN,
                                               0, kGradTileM, kGradTileN, j ? 0x47d2U : 0x47d1U, curPeer);
            aclshmemx_udma_qp_quiet(curPeer, udmaQp);
            DataSyncBarrier<MemDsbT::ALL>();
            uint32_t nextPeer = curPeer;
            if (j + 1U < count) nextPeer = pull(QueueTile(q, pos + step), (j + 1U) & 1U);
            // This routine retires both local MTE2 reads before the buffer is reused.
            SumFp32TileStrips<64U, true>(table, q.expert, q.local, q.matrix, q.output, row, col, q.cols,
                                         udmaScratch + (j & 1U) * partialBytes);
            curPeer = nextPeer;
        }
    }
#endif

    // Only one contributor, hence every element still performs the same
    // (local or +0) + remote in FP32, followed by the same BF16 RINT.
    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void SumPackedRun(const Contributors& table, const OwnerQueue& q, uint64_t first,
                                       uint32_t workers, uint32_t count, MegaMoeTrainTimerDevice* timer) const
    {
        constexpr uint32_t tile = kGradTileM * kGradTileN;
        constexpr uint32_t plane = tile * sizeof(bfloat16_t);
        constexpr uint32_t chunk = 16U * kGradTileN, scratch = chunk * sizeof(float);
        static_assert(tile % chunk == 0 && 3U * plane + 2U * scratch == 224U * 1024U);
        // KiB [0,64) local/result, [64,128) and [128,192) remote ping-pong,
        // [192,208) and [208,224) FP32 scratch. No live dP or quantizer UB.
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, tile);
        LocalTensor<bfloat16_t> even(TPosition::VECCALC, plane, tile);
        LocalTensor<bfloat16_t> odd(TPosition::VECCALC, 2U * plane, tile);
        LocalTensor<float> tmp(TPosition::VECCALC, 3U * plane, chunk);
        LocalTensor<float> sum(TPosition::VECCALC, 3U * plane + scratch, chunk);
        const uint32_t id = table.ids.Get(table.offsets[q.expert]) & kSlotIdMask;
        GM_ADDR remote = Partial(id / slots, id % slots, q.matrix);
        const uint32_t nc = q.cols / kGradTileN;
        const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                    : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
        for (uint32_t j = 0; j < count; ++j) {
            const uint64_t current = first + uint64_t(j) * workers;
            const uint32_t row = current / nc * kGradTileM, col = current % nc * kGradTileN;
            MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN,
                                               0, kGradTileM, kGradTileN, 0U);
            const uint64_t start = uint64_t(row) * q.cols + col;
            if (j == 0) {
                Fence<HardEvent::V_MTE2>();
                CopyBf16Partial<kGradTileM>(even, remote, row, col, q.cols);
            }
            if (q.local) CopyToUb<kGradTileM, bfloat16_t, true>(value, q.output, start, q.cols);
            // Acquire this remote load and any local read. Issue the next
            // load AFTER the event, so V need not wait on an unrelated tile.
            Fence<HardEvent::MTE2_V>();
            if (j + 1U < count) {
                const uint64_t next = current + workers;
                CopyBf16Partial<kGradTileM>(j & 1U ? even : odd, remote,
                    next / nc * kGradTileM, next % nc * kGradTileN, q.cols);
            }
            auto partial = j & 1U ? odd : even;
            for (uint32_t k = 0; k < tile; k += chunk) {
                if (q.local) Cast(sum, value[k], RoundMode::CAST_NONE, chunk);
                else Duplicate(sum, 0.0f, chunk);
                Cast(tmp, partial[k], RoundMode::CAST_NONE, chunk);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, tmp, chunk);
                PipeBarrier<PIPE_V>();
                Cast(value[k], sum, RoundMode::CAST_RINT, chunk);
                PipeBarrier<PIPE_V>();
            }
            // V -> MTE3 -> MTE2 protects both local reuse and the previous
            // remote bank. MTE3 -> V also protects a missing local input.
            Store<kGradTileM, bfloat16_t, true>(value, q.output, start, q.cols);
            if (j + 1U == count) Fence<HardEvent::MTE3_S>();
        }
    }

    struct OwnerDrain {
        Contributors table;
        OwnerQueue queues[2 * kMaxHomeExperts];
        uint64_t epoch;
        uint32_t count = 0, pending = 0, next = 0;
        bool started = false, assisting = false, takeFold = false, handedOff = false;
        // next and q.head stay pinned until the next entry consumes this bit.
        // An issued tile has not completed and must not escape into an assist suffix.
        uint32_t issuedMask = 0, issuedBit = 0;
    };

    enum class DrainPart : uint32_t { All, Leading, Trailing };

    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void StartDrain(OwnerDrain& drain, uint32_t worker, uint32_t workers, GM_ADDR dw1, GM_ADDR dw2,
                                  bool dw2First, DrainPart part = DrainPart::All) const
    {
        if (!sharedHomes.Any()) return;
        drain.started = true;
        drain.handedOff = false;
        auto& table = drain.table;
        table.ids.Init(regions[rank], WindowLayout::W8A8(world, hidden, ffn, home, slots - home), worker + (part == DrainPart::Trailing ? workers : 0));
        Collect(table);
        drain.epoch = Epoch();
        QueueHomes(drain, worker, workers, dw1, dw2, dw2First, part, 0);
    }

    // Reuse one bounded pair of queues per home. The contributor snapshot
    // and its epoch stay immutable until the final rank fence.
    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void QueueHomes(OwnerDrain& drain, uint32_t worker, uint32_t workers, GM_ADDR dw1, GM_ADDR dw2,
                                      bool dw2First, DrainPart part, uint32_t firstHome) const
    {
        const auto& table = drain.table;
        drain.count = drain.next = 0;
        drain.handedOff = false;
        const uint32_t stop = firstHome + kMaxHomeExperts < home ? firstHome + kMaxHomeExperts : home;
        const bool weighted = weightedOwnerDrain && part == DrainPart::All && workers == 32U;
        const bool rotate = !weighted && balanceOwner && part == DrainPart::All && workers == 32U &&
                            tileCount[0] >= workers && tileCount[1] >= workers;
        uint64_t preceding = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t m = dw2First ? 1 - pass : pass;
            const uint32_t cols = OutputCols(m);
            const uint64_t elements = uint64_t(hidden) * ffn * (m ? 1U : 2U);
            // Reserve a disjoint tail for the sister lane after it has delivered
            // dX/dP and finished unpermute. The split is a whole worker round.
            const uint64_t cut = ((tileCount[m] / workers) * 3 / 4) * workers;
            const uint64_t begin = weighted ? 0ULL : uint64_t(worker) + (part == DrainPart::Trailing ? cut : 0);
            const uint64_t end = weighted ? WeightedOwnerCount(worker, tileCount[m], workers, kOwnerWeightLanes)
                                          : (part == DrainPart::Leading ? cut : tileCount[m]);
            if (begin >= end) continue;
            for (uint32_t e = firstHome; e < stop; ++e) {
                const bool local = table.localRows.Has(e);
                if (!SharedHome(e) || (local && table.offsets[e] == table.offsets[e + 1])) continue;
                GM_ADDR output = (m ? dw2 : dw1) + uint64_t(e) * elements * ElementBytes();
                const uint64_t first = rotate ? OwnerQueueStart(worker, preceding) : begin;
                drain.queues[drain.count++] = {e, m, cols, first, end, 0, local, output, worker, weighted};
                preceding += end;
            }
        }
        // Retain static tile ownership and the exact contributor summation order.
        // A stalled tile never blocks progress of another expert or projection.
        drain.pending = drain.count;
    }

    struct AdaptiveHandoff {
        __gm__ int32_t* aiv1Arrived = nullptr;
        __gm__ int32_t* aiv0Done = nullptr;
        __gm__ int32_t* midBase = nullptr;
        uint64_t midStrideInts = 0;
        bool active = false, flex = false, fold = false;
    };

    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void StartAdaptiveAssistDrain(OwnerDrain& drain, uint32_t worker, uint32_t workers,
                                                    GM_ADDR dw1, GM_ADDR dw2, bool dw2First,
                                                    __gm__ int32_t* midBase, uint64_t midStrideInts) const
    {
        if (home > kMaxHomeExperts || !sharedHomes.Any()) return;
        auto& table = drain.table;
        const WindowLayout layout = WindowLayout::W8A8(world, hidden, ffn, home, slots - home);
        // The caller acquired AssistSum and set assisting from the same flex flag.
        // Only a GM-backed owner list can be shared with the paired helper.
        if (reuseAssistContributors && drain.assisting && layout.listStride && !TwoLevelActive()) {
            table.ids.Init(regions[rank], layout, worker);
            auto* snapshot = reinterpret_cast<__gm__ uint32_t*>(midBase);
            table.localRows.bits[0] = ReadGmByPassDCache(snapshot + 1);
            table.offsets[0] = 0;
            for (uint32_t e = 0; e < home; ++e)
                table.offsets[e + 1] = ReadGmByPassDCache(snapshot + uint64_t(e) * midStrideInts + 2);
        } else {
            table.ids.Init(regions[rank], layout, worker + workers);
            Collect(table);
        }
        drain.epoch = Epoch();
        drain.count = 0;
        drain.next = 0;
        const bool weighted = weightedOwnerDrain && workers == 32U;
        uint32_t qi = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t m = dw2First ? 1 - pass : pass;
            const uint32_t cols = OutputCols(m);
            const uint64_t elements = uint64_t(hidden) * ffn * (m ? 1U : 2U);
            const uint64_t defaultEnd = weighted ? WeightedOwnerCount(worker, tileCount[m], workers, kOwnerWeightLanes)
                                                 : tileCount[m];
            const uint64_t checkBegin = weighted ? 0ULL : uint64_t(worker);
            if (checkBegin >= defaultEnd) continue;
            for (uint32_t e = 0; e < home; ++e) {
                const bool local = table.localRows.Has(e);
                if (!SharedHome(e) || (local && table.offsets[e] == table.offsets[e + 1])) continue;
                const uint64_t begin =
                    static_cast<uint64_t>(ReadGmByPassDCache(midBase + uint64_t(qi) * midStrideInts));
                const int32_t rawEnd = ReadGmByPassDCache(midBase + uint64_t(qi) * midStrideInts + 3);
                const uint64_t end = (rawEnd > 0 && uint64_t(rawEnd) < defaultEnd)
                                         ? static_cast<uint64_t>(rawEnd)
                                         : defaultEnd;
                ++qi;
                if (begin >= end) continue;
                GM_ADDR output = (m ? dw2 : dw1) + uint64_t(e) * elements * ElementBytes();
                drain.queues[drain.count++] = {e, m, cols, begin, end, 0, local, output, worker, weighted};
            }
        }
        drain.pending = drain.count;
    }

    // A posted or retired SUM takes this nonblocking slice away from dP.
    // Early drains are created only under the full replica schedule, whose
    // Init already sets prefetchRemote. Final drains also support the fallback.
    template <bool KnownPrefetch = false>
    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline bool DrainReady(OwnerDrain& drain, uint32_t workers, bool wait,
                                      MegaMoeTrainTimerDevice* timer,
                                      const AdaptiveHandoff* handoff = nullptr,
                                      uint32_t maxReady = 0, bool allowPost = true,
                                      OwnerNodeHandoff* nodeHandoff = nullptr) const
    {
        const auto& table = drain.table;
        const auto epoch = drain.epoch;
        const uint32_t count = drain.count;
        auto& pending = drain.pending;
        auto& next = drain.next;
        bool& handedOff = drain.handedOff;
        const bool early = maxReady != 0;
        const uint32_t budget = maxReady;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        const bool allowEarly = early && allowPost && udmaScratch && !drain.assisting &&
                                ownerWorker < earlyGetLanes;
#else
        constexpr bool allowEarly = false;
#endif
        const bool prefetch = ownerPrefetch && wait && !early && !drain.assisting && workers == 32U &&
                              !fp32 && packedPartials && prefetchRemote && singleRemoteBf16;
        const bool nodeAssist = nodeHandoff != nullptr && nodeHandoff->active && wait && !early && !drain.assisting &&
                                fp32 && nodeHandoff->flagBase != nullptr && nodeHandoff->peersTable != nullptr;
        const auto consumeNodeHelper = [&](uint32_t lh) __aicore__ -> bool {
            const uint32_t hRank = nodeHandoff->nodeBegin + lh;
            const uint64_t hBase =
                ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(nodeHandoff->peersTable) + hRank);
            if (hBase == 0ULL) {
                nodeHandoff->activeMask &= static_cast<uint8_t>(~(1U << lh));
                return true;
            }
            auto* donePtr = reinterpret_cast<__gm__ uint64_t*>(
                hBase + nodeHandoff->peerXqOff + uint64_t(kNodeHelperDoneBase + nodeHandoff->worker) * 64ULL);
            if (ReadGmByPassDCache(donePtr) < uint64_t(nodeHandoff->rounds[lh])) return false;
            DataSyncBarrier<MemDsbT::ALL>();
            __gm__ uint64_t* line = reinterpret_cast<__gm__ uint64_t*>(
                hBase + nodeHandoff->peerXqOff + uint64_t(kNodeHelperOfferBase + nodeHandoff->worker) * 64ULL);
            const uint64_t tag = ReadGmByPassDCache(line);
            const uint32_t numPairs = static_cast<uint32_t>((tag >> 40U) & 0x3FFFU);
            const uint32_t bufSlotBase = static_cast<uint32_t>((tag >> 20U) & 0xFFFFFU);
            uint32_t outIdx = 0U;
            constexpr uint64_t tileBytes = uint64_t(kGradTileM) * kGradTileN * sizeof(float);
            for (uint32_t pi = 0U; pi < numPairs; ++pi) {
                const uint64_t w = ReadGmByPassDCache(line + 1U + (pi >> 1U));
                const uint32_t packed = static_cast<uint32_t>(w >> ((pi & 1U) * 32U));
                const uint32_t qi = packed & 0x3FU;
                const uint32_t beginPos = (packed >> 6U) & 0x1FFFU;
                const uint32_t endPos = (packed >> 19U) & 0x1FFFU;
                if (qi >= count) continue;
                const auto& q = drain.queues[qi];
                const uint32_t step = QueueStep(q, workers);
                const uint32_t nc = q.cols / kGradTileN;
                for (uint32_t pos = beginPos; pos < endPos; pos += step) {
                    const uint64_t tile = QueueTile(q, pos);
                    const uint32_t row = static_cast<uint32_t>(tile / nc) * kGradTileM;
                    const uint32_t col = static_cast<uint32_t>(tile % nc) * kGradTileN;
                    GM_ADDR stagedTile = reinterpret_cast<GM_ADDR>(
                        hBase + nodeHandoff->peerResultOff + uint64_t(bufSlotBase + outIdx++) * tileBytes);
                    SumFp32TileStrips<64U, true>(table, q.expert, q.local, q.matrix, q.output, row, col, q.cols,
                                                 stagedTile, 1U, 0U, 1U);
                }
            }
            nodeHandoff->activeMask &= static_cast<uint8_t>(~(1U << lh));
            return true;
        };
        const auto tryGrantNodeHelper = [&](uint32_t lh, uint32_t minRemTotal) __aicore__ {
            if ((nodeHandoff->closedMask | nodeHandoff->activeMask) & (1U << lh)) return;
            const uint32_t hRank = nodeHandoff->nodeBegin + lh;
            const uint64_t hBase = (hRank == rank) ? 0ULL
                : ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(nodeHandoff->peersTable) + hRank);
            if (hBase == 0ULL || nodeHandoff->perWorkerCap == 0U || nodeHandoff->rounds[lh] >= 64U) {
                if (hBase != 0ULL) {
                    __gm__ uint64_t* line = reinterpret_cast<__gm__ uint64_t*>(
                        hBase + nodeHandoff->peerXqOff + uint64_t(kNodeHelperOfferBase + nodeHandoff->worker) * 64ULL);
                    WriteGmByPassDCache(line, kNodeOfferSkip);
                }
                nodeHandoff->closedMask |= static_cast<uint8_t>(1U << lh);
                return;
            }
            __gm__ uint64_t* line = reinterpret_cast<__gm__ uint64_t*>(
                hBase + nodeHandoff->peerXqOff + uint64_t(kNodeHelperOfferBase + nodeHandoff->worker) * 64ULL);
            uint32_t remTotal = 0U;
            for (uint32_t qi = 0U; qi < count; ++qi) {
                const auto& q = drain.queues[qi];
                if (q.head >= q.limit || q.limit > 8191U || table.offsets[q.expert + 1] == table.offsets[q.expert]) continue;
                const uint32_t step = QueueStep(q, workers);
                uint32_t comp = q.completed, keep = 1U;
                for (uint32_t b = 0U; comp; ++b, comp >>= 1U) keep = b + 1U;
                const uint64_t rounds = (q.limit - q.head + step - 1U) / step;
                if (rounds > keep) remTotal += static_cast<uint32_t>(rounds - keep);
            }
            const uint32_t assistDenom = nodeHandoff->expectedAssist > 0U
                                             ? (uint32_t(nodeHandoff->expectedAssist) + 1U)
                                             : nodeHandoff->nodeCount;
            const uint32_t minGate =
                (nodeHandoff->rounds[lh] > 0U)
                    ? (4U * (nodeHandoff->expectedAssist > 0U ? uint32_t(nodeHandoff->expectedAssist) : 1U))
                    : minRemTotal;
            if (remTotal < minGate) {
                WriteGmByPassDCache(line, kNodeOfferSkip);
                nodeHandoff->closedMask |= static_cast<uint8_t>(1U << lh);
                return;
            }
            uint32_t budgetTiles = (remTotal + assistDenom - 1U) / assistDenom;
            if (nodeHandoff->rounds[lh] > 0U && budgetTiles > 8U) budgetTiles = 8U;
            if (budgetTiles < 1U) budgetTiles = 1U;
            if (budgetTiles > nodeHandoff->perWorkerCap) budgetTiles = nodeHandoff->perWorkerCap;
            uint64_t words[7]{};
            uint32_t numPairs = 0U;
            uint32_t totalTiles = 0U;
            for (uint32_t qi = 0U; qi < count && totalTiles < budgetTiles && numPairs < 14U; ++qi) {
                auto& q = drain.queues[qi];
                if (q.head >= q.limit || q.limit > 8191U || table.offsets[q.expert + 1] == table.offsets[q.expert]) continue;
                const uint32_t step = QueueStep(q, workers);
                uint32_t comp = q.completed, keep = 1U;
                for (uint32_t b = 0U; comp; ++b, comp >>= 1U) keep = b + 1U;
                const uint64_t rounds = (q.limit - q.head + step - 1U) / step;
                if (rounds <= keep) continue;
                const uint32_t avail = static_cast<uint32_t>(rounds - keep);
                const uint32_t remBudget = budgetTiles - totalTiles;
                const uint32_t take = avail < remBudget ? avail : remBudget;
                const uint64_t newLimit = q.head + (rounds - take) * step;
                const uint32_t beginPos = static_cast<uint32_t>(newLimit);
                const uint32_t endPos = static_cast<uint32_t>(q.limit);
                q.limit = newLimit;
                const uint32_t packed = (qi & 0x3FU) | ((beginPos & 0x1FFFU) << 6U) | ((endPos & 0x1FFFU) << 19U);
                words[numPairs >> 1U] |= uint64_t(packed) << ((numPairs & 1U) * 32U);
                ++numPairs;
                totalTiles += take;
            }
            if (totalTiles == 0U || numPairs == 0U) {
                WriteGmByPassDCache(line, kNodeOfferSkip);
                nodeHandoff->closedMask |= static_cast<uint8_t>(1U << lh);
                return;
            }
            ++nodeHandoff->rounds[lh];
            for (uint32_t wi = 0U; wi < 7U; ++wi) {
                WriteGmByPassDCache(line + 1U + wi, words[wi]);
            }
            DataSyncBarrier<MemDsbT::ALL>();
            const uint32_t bufSlotBase = nodeHandoff->worker * nodeHandoff->perWorkerCap;
            const uint64_t tag = kNodeOfferWorkBit |
                                 (uint64_t(nodeHandoff->rounds[lh] & 0x1FFU) << 54U) |
                                 (uint64_t(numPairs & 0x3FFFU) << 40U) |
                                 (uint64_t(bufSlotBase & 0xFFFFFU) << 20U) |
                                 uint64_t(totalTiles & 0xFFFFFU);
            WriteGmByPassDCache(line, tag);
            DataSyncBarrier<MemDsbT::ALL>();
            nodeHandoff->activeMask |= static_cast<uint8_t>(1U << lh);
        };
        GradientPoll poll;
        while (pending != 0) {
#ifdef DEEPEP_MEGAMOE_TIMER
            {
                const auto& q = drain.queues[next];
                const auto type = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_WAIT
                                           : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_WAIT;
                poll.Start(timer, type, q.expert, 0, pending, 0x4501);
            }
#endif
            if (nodeAssist && !drain.issuedMask) {
                for (uint32_t lh = 0U; lh < nodeHandoff->nodeCount; ++lh) {
                    if (nodeHandoff->activeMask & (1U << lh)) {
                        if (consumeNodeHelper(lh)) tryGrantNodeHelper(lh, 4U);
                    } else if (!(nodeHandoff->closedMask & (1U << lh))) {
                        if (ReadGmByPassDCache(nodeHandoff->flagBase +
                                               (kNodeHelperArrivedBase + lh) * kEpochLineWords) != 0ULL) {
                            tryGrantNodeHelper(lh, 8U);
                        }
                    }
                }
            }
            if (!drain.issuedMask && handoff != nullptr && handoff->active && !handedOff &&
                ReadGmByPassDCache(handoff->aiv1Arrived) >= 1) {
                // For 196/392 tiles, eight reserved rounds can exceed the
                // entire queue. Estimate shareable SUM work from active
                // contributors and *remaining* tiles, after early service.
                uint64_t work = 0;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                const bool aiv0SlowDonate = weightedOwnerDrain && !udmaScratch && assistUdmaReady &&
                                            fp32 && packedPartials;
#else
                constexpr bool aiv0SlowDonate = false;
#endif
                if (handoff->flex) {
                    for (uint32_t qi = 0; qi < count; ++qi) {
                        const auto& q = drain.queues[qi];
                        const uint32_t step = QueueStep(q, workers);
                        const auto cut = OwnerAssistCut(q.head, q.limit, q.completed, step, aiv0SlowDonate);
                        const auto copies = table.offsets[q.expert + 1] - table.offsets[q.expert];
                        work += ((q.limit - cut + step - 1U) / step) * (copies + 1U);
                    }
                }
                const bool share = !handoff->flex || (aiv0SlowDonate ? work > 0U : WorthOwnerAssist(work, handoff->fold));
                for (uint32_t qi = 0; share && qi < count; ++qi) {
                    auto& q = drain.queues[qi];
                    const uint32_t step = QueueStep(q, workers);
                    const uint64_t safeHead = q.head + 8ULL * step;
                    const uint64_t assistEnd = q.limit;
                    uint64_t mid = assistEnd;
                    if (handoff->flex) {
                        mid = OwnerAssistCut(q.head, q.limit, q.completed, step, aiv0SlowDonate);
                        q.limit = mid;
                    } else if (safeHead < q.limit) {
                        const uint64_t remRounds = (q.limit - safeHead + step - 1ULL) / step;
                        const uint64_t aiv0Extra = (remRounds / 2ULL) * step;
                        const uint64_t splitTile = safeHead + aiv0Extra;
                        if (splitTile < q.limit) {
                            q.limit = splitTile;
                            mid = splitTile;
                        }
                    }
                    WriteGmByPassDCache(handoff->midBase + uint64_t(qi) * handoff->midStrideInts,
                                        static_cast<int32_t>(mid));
                    WriteGmByPassDCache(handoff->midBase + uint64_t(qi) * handoff->midStrideInts + 3,
                                        static_cast<int32_t>(assistEnd));
                }
                // Each paired worker owns one 64-byte G2_SEQUENCE line per slot.
                // Word 0 keeps the queue cut. Publish the local bitmap and the
                // expert offsets with those cuts, before the existing reply fence.
                // StartDrain(All) leaves the worker's ordered GM ids read-only
                // until both lanes reach the final rank fence.
                if (share && reuseAssistContributors && handoff->flex &&
                    WindowLayout::W8A8(world, hidden, ffn, home, slots - home).listStride) {
                    auto* snapshot = reinterpret_cast<__gm__ uint32_t*>(handoff->midBase);
                    WriteGmByPassDCache(snapshot + 1, table.localRows.bits[0]);
                    for (uint32_t e = 0; e < home; ++e)
                        WriteGmByPassDCache(snapshot + uint64_t(e) * handoff->midStrideInts + 2, table.offsets[e + 1]);
                }
                DataSyncBarrier<MemDsbT::ALL>();
                // The request arrived before completion. In dual-fold mode
                // AIV1 takes the remaining fold even for an unsplittable SUM.
                WriteGmByPassDCache(handoff->aiv0Done, OwnerReplyFor(share, handoff->fold));
                DataSyncBarrier<MemDsbT::ALL>();
                handedOff = true;
            }
            bool progressed = false;
            for (uint32_t scan = 0; scan < count; ++scan) {
                const uint32_t index = (next + scan) % count;
                auto& q = drain.queues[index];
                const uint32_t inbound = drain.issuedMask;
                // A miss here holds up the next dZ/dY tile. Check only the
                // nearest two positions per queue during a nonblocking FP32
                // slice. A posted GET pins the cursor until it is retired.
                // Both the blocking drain and the assist path keep all eight.
                const uint32_t depth = fp32 && early && !wait && !inbound ? 2U : 8U;
                const uint32_t step = QueueStep(q, workers);
                for (uint32_t i = inbound ? drain.issuedBit : 0U; i < depth; ++i) {
                    const uint64_t pos = q.head + uint64_t(i) * step;
                    if (pos >= q.limit) break;
                    const uint64_t tile = QueueTile(q, pos);
                    if (!inbound && ((q.completed & (1U << i)) ||
                        !TileReady(table, q.expert, q.local, q.matrix, tile, epoch))) continue;
                    const uint32_t first = table.offsets[q.expert];
                    const uint32_t sources = table.offsets[q.expert + 1] - first;
                    const bool single = sources == 1U;
                    uint32_t stagedMask = inbound, stagedPeer = UINT32_MAX;
                    GM_ADDR staged = nullptr;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                    const bool finalGet = !inbound && udmaScratch && wait && !early;
                    const bool multi = sources > 1U;
                    const bool anyRemote = finalGet && multi && HasAnyOwnerSource(table, q.expert);
                    if (!inbound && ((allowEarly && sources) || (finalGet && multi))) {
                        stagedMask = OwnerWaveMask(table, q.expert, 0U, tile);
                    }
                    if (stagedMask) {
                        const uint32_t firstBit = (stagedMask & 1U) ? 0U : (stagedMask & 2U) ? 1U :
                                                  (stagedMask & 4U) ? 2U : 3U;
                        bool pre = false;
                        stagedPeer = ResolveContributor(table, first + firstBit, tile, pre) / slots;
                        staged = udmaScratch;
                    }
                    bool preSingle = false;
                    const bool useGet = finalGet && single &&
                                        CanPullOwner(ResolveContributor(table, first, tile, preSingle) / slots);
                    const bool useMultiGet = finalGet && multi && anyRemote;
#else
                    constexpr bool useGet = false;
                    constexpr bool useMultiGet = false;
#endif
                    // When the retired quota is exhausted only a new asynchronous
                    // issue is allowed. Never consume another MTE tile here.
                    if (early && !maxReady && !stagedMask) {
                        poll.Stop();
                        return true;
                    }
                    const bool allowLongRun = !handoff || !handoff->active || handedOff;
                    const uint32_t run = (prefetch && single) || useGet || useMultiGet
                                           ? ReadyRun(table, q, i, workers, epoch, allowLongRun) : 1U;
                    const uint32_t nc = q.cols / kGradTileN;
                    const uint32_t row = (tile / nc) * kGradTileM, col = (tile % nc) * kGradTileN;
                    DataSyncBarrier<MemDsbT::ALL>();
                    const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                                : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
                    poll.Stop();
#ifdef DEEPEP_MEGAMOE_TIMER
                    // P0-1 diagnostic: all contributors ready for this owner tile.
                    if (timer != nullptr && timer->Enabled()) {
                        const auto before = timer->SaveMetadataContext();
                        {
                            MegaMoeTrainTimerPassiveScope ready(
                                timer, q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_WAIT
                                                : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_WAIT,
                                q.expert, row, kGradTileM, col, kGradTileM, kGradTileN, 0, q.cols,
                                q.matrix ? 0x4507 : 0x4506);
                        }
                        timer->RestoreMetadataContext(before);
                    }
#endif
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                    if (early && !inbound && stagedMask) {
                        const auto issue = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_WAIT
                                                    : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_WAIT;
                        MegaMoeTrainTimerTileScope submit(timer, issue, q.expert, row, col, kGradTileM, kGradTileN,
                                                         0, kGradTileM, kGradTileN, 0x47f0U | stagedMask, stagedPeer);
                        PostOwnerSources(table, q, tile, stagedMask);
                        next = index;
                        drain.issuedBit = i;
                        drain.issuedMask = stagedMask;
                        return true;
                    }
                    if (useGet) {
                        SumUdmaRun(table, q, pos, step, run, timer);
                    } else if (useMultiGet) {
                        SumUdmaMultiRun(table, q, pos, step, run, stagedMask, timer);
                    } else if (inbound && sources > kMaxStagedSources) {
                        SumUdmaMultiRun(table, q, pos, step, 1U, inbound, timer, true);
                        drain.issuedMask = 0;
                    } else
#endif
                    if (run > 1U) {
                        SumPackedRun(table, q, tile, workers, run, timer);
                    } else {
                        const uint32_t tag = stagedMask ? ((inbound ? 0x47e0U : 0x47c0U) | stagedMask) :
                                             early ? 0x4502U : drain.assisting ? 0x4504U : 0U;
                        MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN,
                                                          0, kGradTileM, kGradTileN, tag, stagedPeer);
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                        if (stagedMask) {
                            if (!inbound) PostOwnerSources(table, q, tile, stagedMask);
                            WaitOwnerSources(table, q.expert, stagedMask, tile);
                        }
#endif
                        SumTile<KnownPrefetch>(table, q.expert, q.local, q.matrix, q.output, row, col, q.cols,
                                               staged, stagedMask);
                        drain.issuedMask = 0;
                    }
                    // The whole run retired before its bitmap or a new
                    // handoff can become visible. No prefetched suffix escapes.
                    q.completed |= ((1U << run) - 1U) << i;
                    while (q.completed & 1U) {
                        q.completed >>= 1U;
                        q.head += step;
                    }
                    if (q.head >= q.limit) --pending;
                    next = (index + 1) % count;
                    // Only the pre-tail, non-blocking caller supplies a slice limit.
                    // Leave pending/head/completed/next intact for the regular final drain.
                    if (!wait && !handoff && maxReady && --maxReady == 0 &&
                        (!allowEarly || !pending)) return true;
                    progressed = true;
                    break;
                }
                if (progressed) break;
            }
            if (!progressed) {
                if (!wait) {
                    poll.Stop();
                    return early && maxReady != budget;
                }
                const auto start = GetSystemCycle();
                while (GetSystemCycle() - start < 100) {}
            }
        }
        poll.Stop();
        if (nodeAssist) {
            while (nodeHandoff->activeMask != 0U) {
                for (uint32_t lh = 0U; lh < nodeHandoff->nodeCount; ++lh) {
                    if (nodeHandoff->activeMask & (1U << lh)) {
                        consumeNodeHelper(lh);
                    }
                }
                if (nodeHandoff->activeMask != 0U) {
                    const auto start = GetSystemCycle();
                    while (GetSystemCycle() - start < 64) {}
                }
            }
            for (uint32_t lh = 0U; lh < nodeHandoff->nodeCount; ++lh) {
                if (!(nodeHandoff->closedMask & (1U << lh))) {
                    const uint32_t hRank = nodeHandoff->nodeBegin + lh;
                    if (hRank != rank &&
                        ReadGmByPassDCache(nodeHandoff->flagBase +
                                           (kNodeHelperArrivedBase + lh) * kEpochLineWords) != 0ULL) {
                        const uint64_t hBase =
                            ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(nodeHandoff->peersTable) + hRank);
                        if (hBase != 0ULL) {
                            __gm__ uint64_t* line = reinterpret_cast<__gm__ uint64_t*>(
                                hBase + nodeHandoff->peerXqOff +
                                uint64_t(kNodeHelperOfferBase + nodeHandoff->worker) * 64ULL);
                            WriteGmByPassDCache(line, kNodeOfferSkip);
                        }
                    }
                    nodeHandoff->closedMask |= static_cast<uint8_t>(1U << lh);
                }
            }
            WriteGmByPassDCache(
                nodeHandoff->flagBase + (kNodeWorkerStateBase + nodeHandoff->worker) * kEpochLineWords,
                kNodeStateClosed);
            DataSyncBarrier<MemDsbT::ALL>();
        }
        if (handoff != nullptr && handoff->active && !handedOff) {
            drain.takeFold = handoff->fold;
            DataSyncBarrier<MemDsbT::ALL>();
            WriteGmByPassDCache(handoff->aiv0Done, int32_t(OwnerComplete));
            DataSyncBarrier<MemDsbT::ALL>();
        }
        return early && maxReady != budget;
    }

#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline void PullOwnerNodeBatch(const OwnerDrain& drain, uint32_t selfRank, uint32_t workers,
                                              uint32_t qp, uint32_t numPairs, uint32_t bufSlotBase,
                                              const uint64_t* words, GM_ADDR dstResultBase,
                                              GM_ADDR peersTable) const
    {
        const auto& table = drain.table;
        const uint64_t epoch = drain.epoch;
        const uint32_t node = selfRank / preReduceNodeRanks;
        uint32_t outIdx = 0U;
        uint64_t dirtyLo = 0ULL;
        uint64_t dirtyHi = 0ULL;
        for (uint32_t pi = 0U; pi < numPairs; ++pi) {
            const uint32_t packed = static_cast<uint32_t>(words[pi >> 1U] >> ((pi & 1U) * 32U));
            const uint32_t qi = packed & 0x3FU;
            const uint32_t beginPos = (packed >> 6U) & 0x1FFFU;
            const uint32_t endPos = (packed >> 19U) & 0x1FFFU;
            if (qi >= drain.count) continue;
            const auto& q = drain.queues[qi];
            const uint32_t first = table.offsets[q.expert];
            const uint32_t sources = table.offsets[q.expert + 1] - first;
            const uint32_t step = QueueStep(q, workers);
            if (sources != 1U) {
                for (uint32_t pos = beginPos; pos < endPos; pos += step) ++outIdx;
                continue;
            }
            const uint32_t nc = q.cols / kGradTileN;
            for (uint32_t pos = beginPos; pos < endPos; pos += step) {
                const uint64_t tile = QueueTile(q, pos);
                while (!TileReady(table, q.expert, false, q.matrix, tile, epoch)) {
                }
                uint64_t flagBit = 0ULL;
                const uint32_t id = ResolveContributor(table, first, tile, flagBit);
                const uint32_t peerRank = id / slots;
                const uint32_t peerSlot = id % slots;
                const uint64_t hr = tile / nc;
                const uint64_t blk = (hr / 2U) * nc + tile % nc;
                const uint64_t tOff = (2ULL * blk + (hr & 1U)) * uint64_t(kGradTileM * kGradTileN);
                GM_ADDR dst = dstResultBase + uint64_t(bufSlotBase + outIdx++) * partialBytes;
                const bool sameNodeMapped =
                    (peerRank == selfRank) ||
                    (preReduceNodeRanks > 1U && peerRank / preReduceNodeRanks == node &&
                     ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(peersTable) + peerRank) != 0ULL);
                if (sameNodeMapped) {
                    GM_ADDR src = Partial(peerRank, peerSlot, q.matrix) + tOff * sizeof(float);
                    LocalTensor<float> buf(TPosition::VECCALC, 0, (kGradTileM / 2U) * kGradTileN);
                    for (uint32_t j = 0U; j < 2U; ++j) {
                        const uint64_t stripStart = uint64_t(j) * (kGradTileM / 2U) * kGradTileN;
                        Load<kGradTileM / 2U, float, true>(buf, src, stripStart, kGradTileN);
                        Store<kGradTileM / 2U, float, true>(buf, dst, stripStart, kGradTileN);
                    }
                    Fence<HardEvent::MTE3_S>();
                } else {
                    GM_ADDR symSrc = Partial(selfRank, peerSlot, q.matrix) + tOff * sizeof(float);
                    aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(dst, symSrc, nullptr, partialBytes, peerRank, qp);
                    if (peerRank < 64U) dirtyLo |= (1ULL << peerRank);
                    else if (peerRank < 128U) dirtyHi |= (1ULL << (peerRank - 64U));
                    else aclshmemx_udma_qp_quiet(static_cast<int>(peerRank), qp);
                }
            }
        }
        while (dirtyLo != 0ULL) {
            const uint32_t p = static_cast<uint32_t>(__builtin_ctzll(dirtyLo));
            aclshmemx_udma_qp_quiet(static_cast<int>(p), qp);
            dirtyLo &= dirtyLo - 1ULL;
        }
        while (dirtyHi != 0ULL) {
            const uint32_t p = static_cast<uint32_t>(__builtin_ctzll(dirtyHi));
            aclshmemx_udma_qp_quiet(static_cast<int>(64U + p), qp);
            dirtyHi &= dirtyHi - 1ULL;
        }
        DataSyncBarrier<MemDsbT::ALL>();
        outIdx = 0U;
        for (uint32_t pi = 0U; pi < numPairs; ++pi) {
            const uint32_t packed = static_cast<uint32_t>(words[pi >> 1U] >> ((pi & 1U) * 32U));
            const uint32_t qi = packed & 0x3FU;
            const uint32_t beginPos = (packed >> 6U) & 0x1FFFU;
            const uint32_t endPos = (packed >> 19U) & 0x1FFFU;
            if (qi >= drain.count) continue;
            const auto& q = drain.queues[qi];
            const uint32_t first = table.offsets[q.expert];
            const uint32_t sources = table.offsets[q.expert + 1] - first;
            const uint32_t step = QueueStep(q, workers);
            if (sources == 1U) {
                for (uint32_t pos = beginPos; pos < endPos; pos += step) ++outIdx;
                continue;
            }
            const uint32_t nc = q.cols / kGradTileN;
            const uint32_t numWaves = (sources + kMaxStagedSources - 1U) / kMaxStagedSources;
            const auto postWave = [&](uint64_t tileVal, uint32_t wvVal, uint32_t bank,
                                      uint32_t& outMask, uint64_t& outDirtyLo, uint64_t& outDirtyHi) __aicore__ {
                outMask = 0U;
                outDirtyLo = 0ULL;
                outDirtyHi = 0ULL;
                if (udmaScratch == nullptr) return;
                const uint32_t waveBase = wvVal * kMaxStagedSources;
                const uint32_t rem = sources - waveBase;
                const uint32_t waveCount = rem < kMaxStagedSources ? rem : kMaxStagedSources;
                const uint64_t hr = tileVal / nc;
                const uint64_t blk = (hr / 2U) * nc + tileVal % nc;
                const uint64_t tOff = (2ULL * blk + (hr & 1U)) * uint64_t(kGradTileM * kGradTileN);
                GM_ADDR bankBase = udmaScratch + uint64_t(bank * kMaxStagedSources) * partialBytes;
                for (uint32_t j = 0U; j < waveCount; ++j) {
                    bool pre = false;
                    const uint32_t id = ResolveContributor(table, first + waveBase + j, tileVal, pre);
                    const uint32_t peerRank = id / slots;
                    const bool remotePull =
                        peerRank != selfRank &&
                        (preReduceNodeRanks <= 1U || peerRank / preReduceNodeRanks != node ||
                         ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(peersTable) + peerRank) == 0ULL);
                    if (remotePull) {
                        GM_ADDR symSrc = Partial(selfRank, id % slots, q.matrix) + tOff * sizeof(float);
                        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                            bankBase + uint64_t(j) * partialBytes, symSrc, nullptr,
                            partialBytes, peerRank, qp);
                        outMask |= (1U << j);
                        if (peerRank < 64U) outDirtyLo |= (1ULL << peerRank);
                        else if (peerRank < 128U) outDirtyHi |= (1ULL << (peerRank - 64U));
                        else aclshmemx_udma_qp_quiet(static_cast<int>(peerRank), qp);
                    }
                }
            };
            const auto quietWave = [&](uint64_t wDirtyLo, uint64_t wDirtyHi) __aicore__ {
                while (wDirtyLo != 0ULL) {
                    const uint32_t p = static_cast<uint32_t>(__builtin_ctzll(wDirtyLo));
                    aclshmemx_udma_qp_quiet(static_cast<int>(p), qp);
                    wDirtyLo &= wDirtyLo - 1ULL;
                }
                while (wDirtyHi != 0ULL) {
                    const uint32_t p = static_cast<uint32_t>(__builtin_ctzll(wDirtyHi));
                    aclshmemx_udma_qp_quiet(static_cast<int>(64U + p), qp);
                    wDirtyHi &= wDirtyHi - 1ULL;
                }
                DataSyncBarrier<MemDsbT::ALL>();
            };
            uint32_t curBank = 0U;
            uint32_t curMask = 0U;
            uint64_t curDirtyLo = 0ULL, curDirtyHi = 0ULL;
            bool curPosted = false;
            for (uint32_t pos = beginPos; pos < endPos; pos += step) {
                const uint64_t tile = QueueTile(q, pos);
                const uint32_t row = static_cast<uint32_t>(tile / nc) * kGradTileM;
                const uint32_t col = static_cast<uint32_t>(tile % nc) * kGradTileN;
                GM_ADDR dstSlot = dstResultBase + uint64_t(bufSlotBase + outIdx++) * partialBytes;
                for (uint32_t wv = 0U; wv < numWaves; ++wv) {
                    const uint32_t waveBase = wv * kMaxStagedSources;
                    const uint32_t rem = sources - waveBase;
                    const uint32_t waveCount = rem < kMaxStagedSources ? rem : kMaxStagedSources;
                    if (!curPosted) {
                        if (wv == 0U) {
                            while (!TileReady(table, q.expert, false, q.matrix, tile, epoch)) {
                            }
                        }
                        postWave(tile, wv, curBank, curMask, curDirtyLo, curDirtyHi);
                    }
                    quietWave(curDirtyLo, curDirtyHi);
                    uint32_t nextWv = wv + 1U;
                    uint32_t nextPos = pos;
                    if (nextWv >= numWaves) {
                        nextWv = 0U;
                        nextPos = pos + step;
                    }
                    uint32_t nextMask = 0U;
                    uint64_t nextDirtyLo = 0ULL, nextDirtyHi = 0ULL;
                    bool nextPosted = false;
                    const uint32_t nextBank = curBank ^ 1U;
                    if (nextPos < endPos) {
                        const uint64_t nextTile = QueueTile(q, nextPos);
                        if (nextWv != 0U || TileReady(table, q.expert, false, q.matrix, nextTile, epoch)) {
                            postWave(nextTile, nextWv, nextBank, nextMask, nextDirtyLo, nextDirtyHi);
                            nextPosted = true;
                        }
                    }
                    GM_ADDR curBankAddr =
                        (curMask && udmaScratch != nullptr)
                            ? (udmaScratch + uint64_t(curBank * kMaxStagedSources) * partialBytes)
                            : nullptr;
                    SumFp32TileStrips<64U, true, true>(
                        table, q.expert, wv > 0U, q.matrix, dstSlot, row, col, q.cols,
                        curBankAddr, curMask, waveBase, waveCount);
                    curBank = nextBank;
                    curMask = nextMask;
                    curDirtyLo = nextDirtyLo;
                    curDirtyHi = nextDirtyHi;
                    curPosted = nextPosted;
                }
                DataSyncBarrier<MemDsbT::ALL>();
            }
        }
    }
#endif
};
}  // namespace MegaMoeBalance
#endif
