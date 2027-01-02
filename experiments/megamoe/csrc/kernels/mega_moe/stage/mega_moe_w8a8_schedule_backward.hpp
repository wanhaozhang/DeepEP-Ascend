// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ordinary full-K tile pipeline. Include inside MegaMoeTrainW8A8.
#pragma once

// Per-producer cache lines. GM tile outputs are disjoint and remain valid
// until the invocation drains, so a monotonic sequence needs no tile ACK.
enum PipelineFlag : uint32_t {
    G1_SEQUENCE = 0,
    ACTIVATION_DONE = 1,
    G2_SEQUENCE = 2,
    DB_SEQUENCE = 3,
    DZ_DONE = 4,
    DX_SEQUENCE = 5,
    WGRAD_READY = 6,
    DW_DONE = 7,
    DX_DP_RETURNED = 8,
    DISPATCH_ROW_READY = 9,
    DISPATCH_EXPERT_DONE = 10,
    D_WGRAD_READY = 11,
    SHARED_CUBE,
    SHARED_VECTOR,
    REPLAY_READY,
    SOURCE_PEERS_READY
};

__aicore__ inline uint64_t FusedTrain::FlagAddress(uint32_t section, uint32_t e, uint32_t worker) const
{
    // The two handshakes each need one line per Cube. Give the source-ready
    // handoff the unused second half of the per-Vector DX_DP_RETURNED section.
    if (section == SOURCE_PEERS_READY) {
        section = DX_DP_RETURNED;
        worker += GetBlockNum();
    }
    if (section >= SHARED_CUBE) {
        const uint64_t base = RowFlagCount() + uint64_t(a.experts) * (11 * VCores() + DzStripes());
        return a.pipeline + (base + (section - SHARED_CUBE) * GetBlockNum() + worker) * 64;
    }
    const uint64_t index = section == DISPATCH_ROW_READY ? uint64_t(e) * ((a.capacity + 255) / 256) + worker
                                                         : uint64_t(RowFlagCount()) +
                                                               (uint64_t(section == DISPATCH_EXPERT_DONE ? 9
                                                                         : section == D_WGRAD_READY      ? 10
                                                                                                         : section) *
                                                                    a.experts +
                                                                e) *
                                                                   VCores() +
                                                               worker;
    return a.pipeline + index * 64;
}

// D_WGRAD_READY uses only line 0 for the aggregate. Stripe lines in its
// 64-line per-expert reservation are zeroed by the same entry fence.
__aicore__ inline __gm__ int32_t* FusedTrain::DyStripeLine(uint32_t e, uint32_t stripe) const
{
    return reinterpret_cast<__gm__ int32_t*>(FlagAddress(D_WGRAD_READY, e, 1U + stripe));
}

// WGRAD_READY[0] is still the 32-worker release. The next H/256 lines are
// distinct 64-byte counters cleared with the pipeline on every invocation.
__aicore__ inline __gm__ int32_t* FusedTrain::XStripeLine(uint32_t e, uint32_t stripe) const
{
    return reinterpret_cast<__gm__ int32_t*>(FlagAddress(WGRAD_READY, e, 1U + stripe));
}

// DZ_DONE[0] remains the final dP/gradient fence. The other lines are
// independent Hp token-plane counters, in valid rows per 256 features.
__aicore__ inline __gm__ int32_t* FusedTrain::HpStripeLine(uint32_t e, uint32_t stripe) const
{
    return reinterpret_cast<__gm__ int32_t*>(FlagAddress(DZ_DONE, e, 1U + stripe));
}

// One release per producer and stage, including idle lanes. Consumers
// need the entire set, so they can wait on a single counter per stage.
__aicore__ inline bool UsesCompletionCount(uint32_t section)
{
    return section == DZ_DONE || section == D_WGRAD_READY || section == WGRAD_READY || section == SHARED_VECTOR;
}

__aicore__ inline void FusedTrain::PublishFlag(uint32_t section, uint32_t e, uint32_t worker, uint32_t value)
{
    if constexpr (g_coreType == AIC) {
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
    } else {
        SyncFunc<HardEvent::MTE3_S>();
    }
    DataSyncBarrier<MemDsbT::ALL>();
    if (UsesCompletionCount(section)) {
        // A fast dZ producer must not contribute to the activation count.
        const bool dz = section == SHARED_VECTOR && value == MegaMoeSharedBF16::kTokenDzReady;
        const uint32_t slot = dz ? MegaMoeSharedBF16::TokenDzSlot() : 0U;
        AscendC::AtomicAdd(reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, slot)), int32_t(1));
    } else if (section == DB_SEQUENCE) {
        // Monotonic per-worker dHp completion counter (recompute path matches saved path).
        AscendC::AtomicAdd(reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, worker)), int32_t(1));
    } else {
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, worker)), int32_t(value));
    }
    DataSyncBarrier<MemDsbT::ALL>();
}

__aicore__ inline void FusedTrain::WaitFlagValue(uint32_t section, uint32_t e, uint32_t worker, uint32_t value)
{
    auto ptr = reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, worker));
    while (ReadGmByPassDCache(ptr) < int32_t(value)) {
        const uint64_t begin = GetSystemCycle();
        while (GetSystemCycle() - begin < 64) {
        }
    }
    DataSyncBarrier<MemDsbT::ALL>();
}

__aicore__ inline void FusedTrain::WaitWorkers(uint32_t section, uint32_t e, uint32_t count, uint32_t value)
{
    if (UsesCompletionCount(section)) {
        WaitFlagValue(section, e, 0, count);
        return;
    }
    for (uint32_t worker = 0; worker < count; ++worker) {
        auto ptr = reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, worker));
        while (ReadGmByPassDCache(ptr) < int32_t(value)) {
            const uint64_t begin = GetSystemCycle();
            while (GetSystemCycle() - begin < 64) {
            }
        }
    }
    DataSyncBarrier<MemDsbT::ALL>();
}

// The dX lane also finishes dP for early owners. Any pages served by its
// sister have already retired before the pair's release/acquire. Publish
// phase 1 without waiting for unrelated owner SUM work.
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::FenceReturnedDxDp()
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::ALL>();
    PublishFlag(DX_DP_RETURNED, 0, worker, 1);
    WaitWorkers(DX_DP_RETURNED, 0, workers);
    if (a.ranksPerNode <= 1U || a.world <= a.ranksPerNode) {
        for (uint32_t rank = worker; rank < a.world; rank += workers) {
            auto* send = reinterpret_cast<__gm__ int32_t*>(Peer(rank, uint64_t(a.world + a.rank) * 64));
            WriteGmByPassDCache(send, int32_t(a.generation));
        }
        DataSyncBarrier<MemDsbT::ALL>();
        for (uint32_t rank = 0; rank < a.world; ++rank) {
            auto* received = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(a.world + rank) * 64));
            while (ReadGmByPassDCache(received) < int32_t(a.generation)) {}
        }
        DataSyncBarrier<MemDsbT::ALL>();
        return;
    }

    // Multi-node 3-phase two-level tree barrier reusing DX_DP_RETURNED's
    // uint64_t(a.world + sender) * 64 arrival slot band. Sender indices are
    // strictly disjoint across all three phases:
    //   Phase 1: non-leader siblings s -> nodeLeader[a.world + s]
    //   Phase 2: nodeLeader -> otherLeader[a.world + nodeLeader]
    //   Phase 3: nodeLeader -> sibling s[a.world + nodeLeader]
    const uint32_t rpn = a.ranksPerNode;
    const uint32_t node = a.rank / rpn;
    const uint32_t nodeBase = node * rpn;
    const uint32_t nodeEnd = nodeBase + rpn < a.world ? nodeBase + rpn : a.world;
    const uint32_t nodeLeader = nodeBase;
    const bool isLeader = (a.rank == nodeLeader);
    const uint64_t mySlotOff = uint64_t(a.world + a.rank) * 64;

    if (!isLeader) {
        // Phase 1: signal local node leader.
        if (worker == 0U) {
            auto* send = reinterpret_cast<__gm__ int32_t*>(Peer(nodeLeader, mySlotOff));
            WriteGmByPassDCache(send, int32_t(a.generation));
            DataSyncBarrier<MemDsbT::ALL>();
        }
        // Phase 3: wait for local node leader broadcast (1 local poll).
        auto* received = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(a.world + nodeLeader) * 64));
        while (ReadGmByPassDCache(received) < int32_t(a.generation)) {}
        DataSyncBarrier<MemDsbT::ALL>();
        return;
    }

    // Phase 1: node leader gathers all intra-node siblings.
    for (uint32_t s = nodeBase + 1U + worker; s < nodeEnd; s += workers) {
        auto* received = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(a.world + s) * 64));
        while (ReadGmByPassDCache(received) < int32_t(a.generation)) {}
    }
    if (worker == 0U) {
        // Populate our unused own slot as a 64B-aligned local symmetric source
        // for any unmapped inter-node UDMA SO put_nbi below.
        auto* selfSlot = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, mySlotOff));
        WriteGmByPassDCache(selfSlot, int32_t(a.generation));
    }
    PublishFlag(DX_DP_RETURNED, 0, worker, 2);
    WaitWorkers(DX_DP_RETURNED, 0, workers, 2);

    // Phase 2: node leader exchanges with all other node leaders only.
    const uint32_t numNodes = (a.world + rpn - 1U) / rpn;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    const uint32_t qp = BackwardUdmaQueue();
    GM_ADDR symSelfSlot = Peer(a.rank, mySlotOff);
    LocalTensor<uint8_t> wqe{TPosition::VECIN, 0, 1024};
    auto* const wqeBase = reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr());
    uint64_t udmaLo = 0ULL, udmaHi = 0ULL;
    uint32_t udmaOverflowCount = 0U;
    uint32_t udmaOverflow[4]{};
#endif
    for (uint32_t n = worker; n < numNodes; n += workers) {
        const uint32_t otherLeader = n * rpn;
        if (otherLeader == a.rank) continue;
        if (Peer(otherLeader, 0) != nullptr) {
            auto* send = reinterpret_cast<__gm__ int32_t*>(Peer(otherLeader, mySlotOff));
            WriteGmByPassDCache(send, int32_t(a.generation));
        }
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        else if (OwnsDxCombine()) {
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                symSelfSlot, symSelfSlot, wqeBase + (n & 15U) * 64U,
                uint32_t(sizeof(int32_t)), static_cast<int>(otherLeader), qp, EVENT_ID7);
            if (otherLeader < 64U) udmaLo |= (1ULL << otherLeader);
            else if (otherLeader < 128U) udmaHi |= (1ULL << (otherLeader - 64U));
            else if (udmaOverflowCount < 4U) udmaOverflow[udmaOverflowCount++] = otherLeader;
        }
#endif
    }
    DataSyncBarrier<MemDsbT::ALL>();
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    while (udmaLo != 0ULL) {
        const uint32_t p = static_cast<uint32_t>(__builtin_ctzll(udmaLo));
        aclshmemx_udma_qp_quiet(static_cast<int>(p), qp);
        udmaLo &= udmaLo - 1ULL;
    }
    while (udmaHi != 0ULL) {
        const uint32_t p = 64U + static_cast<uint32_t>(__builtin_ctzll(udmaHi));
        aclshmemx_udma_qp_quiet(static_cast<int>(p), qp);
        udmaHi &= udmaHi - 1ULL;
    }
    for (uint32_t i = 0U; i < udmaOverflowCount; ++i) {
        aclshmemx_udma_qp_quiet(static_cast<int>(udmaOverflow[i]), qp);
    }
#endif
    for (uint32_t n = worker; n < numNodes; n += workers) {
        const uint32_t otherLeader = n * rpn;
        if (otherLeader == a.rank) continue;
        auto* received = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(a.world + otherLeader) * 64));
        while (ReadGmByPassDCache(received) < int32_t(a.generation)) {}
    }
    DataSyncBarrier<MemDsbT::ALL>();
    PublishFlag(DX_DP_RETURNED, 0, worker, 3);
    WaitWorkers(DX_DP_RETURNED, 0, workers, 3);

    // Phase 3: node leader broadcasts to all intra-node siblings.
    for (uint32_t s = nodeBase + 1U + worker; s < nodeEnd; s += workers) {
        auto* send = reinterpret_cast<__gm__ int32_t*>(Peer(s, mySlotOff));
        WriteGmByPassDCache(send, int32_t(a.generation));
    }
    DataSyncBarrier<MemDsbT::ALL>();
}

__aicore__ inline bool FusedTrain::PeerwiseSourceReady() const
{
#ifdef DEEPEP_MEGAMOE_UDMA
    const uint32_t stages = MegaMoeTransport::BackwardDispatch | MegaMoeTransport::BackwardRedispatch;
    return (a.shared.f || HasRoutedFlexReplay()) && UsesWaveBackwardParams(a) && a.replaySourceX && !DispatchBf16() &&
           a.world <= 128 && (a.udmaStages & stages) == stages;
#else
    return false;
#endif
}

__aicore__ inline void FusedTrain::WaitReplaySource(uint32_t rank)
{
    if (rank == a.rank || !PeerwiseSourceReady()) return;
    auto& cached = sourceReady_[rank / 32];
    const uint32_t bit = 1U << (rank % 32);
    if (cached & bit) return;
    auto* signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(rank) * 64));
    while (ReadGmByPassDCache(signal) < int32_t(a.generation)) {
    }
    DataSyncBarrier<MemDsbT::ALL>();
    cached |= bit;
}

__aicore__ inline uint32_t ReplayRowsStrideFor(uint32_t rows, uint32_t vCores)
{
    const uint32_t slots = 2U * vCores;
    const uint32_t groups = (rows + 255U) / 256U;
    return (slots == 0U || groups <= slots) ? 1U : (groups + slots - 1U) / slots;
}

__aicore__ inline bool FusedTrain::UsesReplayRowReady(uint32_t expert) const
{
    (void)expert;
    return HasSavedGateUp(SaveMode()) && PeerwiseSourceReady() && VCores() > 0U;
}

__aicore__ inline uint64_t FusedTrain::ReplayRowsReadyAddress(uint32_t expert, uint32_t group) const
{
    // Both counter bands are idle in saved-Gate/Up backward.
    const uint32_t slot = group / ReplayRowsStrideFor(Rows(expert), VCores());
    return FlagAddress(slot < VCores() ? G1_SEQUENCE : ACTIVATION_DONE, expert, slot % VCores());
}

__aicore__ inline void FusedTrain::PublishReplayRows(uint32_t expert, uint32_t first, uint32_t count)
{
    if (!UsesReplayRowReady(expert)) return;
    while (count) {
        const uint32_t available = 256 - first % 256;
        const uint32_t rows = count < available ? count : available;
        DataSyncBarrier<MemDsbT::ALL>();
        auto* counter = reinterpret_cast<__gm__ int32_t*>(ReplayRowsReadyAddress(expert, first / 256));
        AscendC::AtomicAdd(counter, static_cast<int32_t>(rows));
        DataSyncBarrier<MemDsbT::ALL>();
        first += rows;
        count -= rows;
    }
}

__aicore__ inline void FusedTrain::WaitReplayRows(uint32_t expert, uint32_t group, uint32_t count)
{
    const uint32_t stride = ReplayRowsStrideFor(Rows(expert), VCores());
    uint32_t target = count;
    if (stride > 1U) {
        const uint32_t span = stride * 256U;
        const uint32_t slot = group / stride;
        const uint32_t rem = Rows(expert) - slot * span;
        target = rem < span ? rem : span;
    }
    auto* counter = reinterpret_cast<__gm__ int32_t*>(ReplayRowsReadyAddress(expert, group));
    while (ReadGmByPassDCache(counter) < static_cast<int32_t>(target)) {
        const uint64_t begin = GetSystemCycle();
        while (GetSystemCycle() - begin < 64) {
        }
    }
    DataSyncBarrier<MemDsbT::ALL>();
}

// All Vector lanes finish publishing source dY/X and send their usual notifications.
// Only AIV1 subsequently reads peer payloads. An AIV0 may start local activation
// immediately after notifying, without participating in the AIV1 completion check.
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::SourceFenceForSharedReplay()
{
    MegaMoeTrainTimerWaitScope wait(timer_, MegaMoeTrainTimer::AIV_SYNC_WAIT);
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::ALL>();
    SyncAll<true>();
    for (uint32_t rank = VCore(); rank < a.world; rank += VCores()) {
        auto signal = reinterpret_cast<__gm__ int32_t*>(Peer(rank, uint64_t(a.rank) * 64));
        WriteGmByPassDCache(signal, int32_t(a.generation));
    }
    DataSyncBarrier<MemDsbT::ALL>();
    if (VCore() % 2 == 0 || PeerwiseSourceReady()) return;
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    for (uint32_t rank = worker; rank < a.world; rank += workers) {
        auto signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(rank) * 64));
        while (ReadGmByPassDCache(signal) < int32_t(a.generation)) {
        }
    }
    PublishFlag(SOURCE_PEERS_READY, 0, worker, 1);
    WaitWorkers(SOURCE_PEERS_READY, 0, workers);
    DataSyncBarrier<MemDsbT::ALL>();
}

#include "stage/mega_moe_w8a8_dispatch_backward.hpp"

// In saved mode this cache line is free: the expert-complete flag is used only by recompute.
// A single aligned store publishes the peer-derived visit order to all three stages.
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::PrepareWavePlans()
{
    for (uint32_t e = VCore(); e < a.experts; e += VCores()) {
        const uint32_t m = Rows(e);
        if (!m) continue;
        const WavePlan geometry(m, a.ffn, GetBlockNum(), 0, 0);
        const uint32_t chunk = geometry.SelectChunkTiles(ExpertPeerEnds{*this, e}, a.world, 1, 0, a.ranksPerNode);
        const uint32_t selfBegin = SourceRow(e, a.rank);
        WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(FlagAddress(DISPATCH_EXPERT_DONE, e, 0)),
                            (uint64_t(selfBegin) << 32) | chunk);
    }
    DataSyncBarrier<MemDsbT::ALL>();
}

__aicore__ inline FusedTrain::WavePlan FusedTrain::LoadWavePlan(uint32_t e, uint32_t rows,
                                                                uint32_t precedingTiles) const
{
    auto slot = reinterpret_cast<__gm__ uint64_t*>(FlagAddress(DISPATCH_EXPERT_DONE, e, 0));
    uint64_t value;
    do {
        value = ReadGmByPassDCache(slot);
    } while (!value);
    return WavePlan(rows, a.ffn, GetBlockNum(), static_cast<uint32_t>(value >> 32), precedingTiles,
                    static_cast<uint32_t>(value));
}

template <bool Dy, class Visit>
__aicore__ inline void FusedTrain::ForEachExpertPeerRange(uint32_t expert, uint32_t worker, uint32_t workers,
                                                          const Visit& visit) const
{
    const uint32_t parts = (workers + a.world - 1U) / a.world;
    const uint32_t rows = Rows(expert);
    const bool saved = UsesWaveBackwardParams(a);
#ifdef DEEPEP_MEGAMOE_UDMA
    // Only complete teams can lend lanes. Keep self copies, custom QP plans and
    // the unsaved/recompute path on their original source ownership.
    const bool lend = saved && !a.dispatchQpPlan &&
                      MegaMoeTransport::UseW8A8UdmaSchedule(a.udmaStages) &&
                      (a.udmaStages & (Dy ? MegaMoeTransport::BackwardDispatch :
                                          MegaMoeTransport::BackwardRedispatch)) &&
                      a.ranksPerNode && !(a.ranksPerNode % 8U) && !(a.world % 8U) &&
                      a.world * parts == workers;
#else
    constexpr bool lend = false;
#endif
    const uint32_t base = Begin(expert);
    const auto span = [&](uint32_t peer) __aicore__ {
        return MegaMoeImpl::FindReplayPeerSpan(rows, peer, a.world, [&](uint32_t index) __aicore__ {
            return uint32_t(I32(a.maps, uint64_t(base + index) * a.mapStride));
        });
    };
    for (uint32_t task = worker; task < a.world * parts; task += workers) {
        const uint32_t home = task / parts, member = task % parts;
        const auto primary = span(home);
        const uint32_t begin = primary.begin, end = primary.end;
        const uint32_t n = end - begin, mate = home ^ 4U;
        uint32_t extraSource = mate;
        uint32_t keep = end, extraEnd = 0, extraCount = 0;
        // Both sides decide from immutable source boundaries. A near-average
        // owner cannot be donor or helper, so it never searches for the mate.
        if (lend && home != a.rank && mate != a.rank &&
            (uint64_t(n) * a.world >= 2ULL * rows || 2ULL * n * a.world <= rows)) {
            const auto partner = span(mate);
            const uint32_t otherFirst = partner.begin, otherEnd = partner.end;
            const uint32_t other = otherEnd - otherFirst;
            const uint32_t hi = n > other ? n : other, lo = n > other ? other : n;
            // A second pair is useful only if the source still spans several GET windows.
            // For two lanes per owner toggle the low source bit as well to spread QP planes.
            constexpr uint32_t pairBit = 4U;
            const uint32_t next = (parts & 3U) == 2U ? 3U : 2U;
            const uint32_t third = home ^ next, fourth = third ^ pairBit;
            const uint32_t unit = 128U * parts;
            bool fourWay = false;
            if (third != a.rank && fourth != a.rank && rows >= 4U * unit &&
                (uint64_t(other) * a.world >= 2ULL * rows || 2ULL * other * a.world <= rows)) {
                const auto p2 = span(third), p3 = span(fourth);
                const uint32_t n2 = p2.end - p2.begin, n3 = p3.end - p3.begin;
                const bool firstPair = hi >= n2 && hi >= n3;
                const uint32_t donor = firstPair ? (n >= other ? home : mate) : (n2 >= n3 ? third : fourth);
                const uint32_t length = firstPair ? hi : (n2 >= n3 ? n2 : n3);
                const uint32_t otherHi = firstPair ? (n2 >= n3 ? n2 : n3) : hi;
                const uint32_t light = firstPair ? lo : (n2 < n3 ? n2 : n3);
                const uint32_t limit = otherHi > light ? otherHi : light;
                if (length >= 4U * unit && uint64_t(length) * a.world >= 4ULL * rows &&
                    2ULL * limit * a.world <= rows) {
                    const uint32_t chunk = (length + 4U * unit - 1U) / (4U * unit) * unit;
                    const uint32_t keepPair = length - (length - light) / (2U * unit) * unit;
                    // No new owner when the predicted maximum cannot fall.
                    if (chunk + limit < keepPair && 3U * chunk < length) {
                        fourWay = true;
                        if (home == donor) {
                            keep = begin + chunk;
                        } else {
                            const uint32_t first = firstPair ? otherFirst : (n2 >= n3 ? p2.begin : p3.begin);
                            const uint32_t pos = ((home ^ donor) >> 1U) * chunk;
                            extraSource = donor;
                            extraCount = length - pos < chunk ? length - pos : chunk;
                            extraEnd = first + pos + extraCount;
                        }
                    }
                }
            }
            if (!fourWay && uint64_t(hi) * a.world >= 2ULL * rows && 2ULL * lo * a.world <= rows) {
                // Align each member's donation to a complete remote GET prefix.
                const uint32_t give = (hi - lo) / (256U * parts) * (128U * parts);
                if (n > other) {
                    keep -= give;
                } else {
                    extraEnd = otherEnd;
                    extraCount = give;
                }
            }
        }
        // Primary first, including a possibly empty primary. Preload and
        // continuation enumerate the same disjoint intervals on the same QP.
        for (uint32_t piece = 0; piece < (extraCount ? 2U : 1U); ++piece) {
            const uint32_t source = piece ? extraSource : home;
            const uint32_t from = piece ? extraEnd - extraCount : begin;
            const uint32_t to = piece ? extraEnd : keep;
            uint32_t first, last;
            // Unsaved dY uses the dispatch QPs but keeps the original dense row partition.
            if (Dy && saved) {
                const auto band = MegaMoeImpl::GetBalancedTokenRange(to - from, member, parts);
                first = from + band.start;
                last = first + band.count;
            } else {
                const uint32_t share = (to - from + parts - 1U) / parts;
                first = from + member * share;
                last = first + share < to ? first + share : to;
            }
            if (first < last) visit(source, first, last);
        }
    }
}

__aicore__ inline uint32_t FusedTrain::DispatchTiles(uint32_t firstVisit, uint32_t endVisit, uint32_t precedingTiles)
{
    const uint32_t worker = VCore() / 2;
    const uint32_t workers = GetBlockNum();
    const uint32_t firstTask =
        MegaMoeTransport::W8A8GetSourceWorker(a, worker, workers, MegaMoeTransport::BackwardDispatch);
    uint32_t ping = 0;
    SyncFunc<HardEvent::MTE3_MTE2>();
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
#ifdef DEEPEP_MEGAMOE_UDMA
    const auto qpPlan = a.dispatchQpPlan;
    const uint32_t lane = qpPlan ? uint32_t(I32(qpPlan, BackwardUdmaQueue())) : worker;
#endif
    for (uint32_t visit = firstVisit; visit < endVisit; ++visit) {
        const uint32_t e = BackwardExpert(visit);
        const uint32_t m = Rows(e);
        if (UsesWaveBackwardParams(a)) {
            if (!m) continue;
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const uint32_t base = Begin(e);
            const auto transfer = [&](uint32_t row, uint32_t first, uint32_t count, bool remote) __aicore__ {
                if (timer_) timer_->SetWave(plan.WaveId(row));
                MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, first, count);
                DispatchDy(e, first, count, ping, remote);
                DataSyncBarrier<MemDsbT::ALL>();
                AscendC::AtomicAdd(
                    reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, row / plan.tileM)),
                    static_cast<int32_t>(count));
                DataSyncBarrier<MemDsbT::ALL>();
            };
            const auto transferBand = [&](uint32_t row, uint32_t first, uint32_t count, uint32_t member,
                                          uint32_t owners) __aicore__ {
                const auto band = MegaMoeImpl::GetBalancedTokenRange(count, member, owners);
                if (!band.count) return;
                first += band.start;
                const uint32_t last = first + band.count - 1U;
                const bool remote = uint32_t(I32(a.maps, uint64_t(base + first) * a.mapStride)) != a.rank ||
                                    uint32_t(I32(a.maps, uint64_t(base + last) * a.mapStride)) != a.rank;
                transfer(row, first, band.count, remote);
            };
#ifdef DEEPEP_MEGAMOE_UDMA
            if (qpPlan) {
                const uint32_t nodeFirst = a.rank / a.ranksPerNode * a.ranksPerNode;
                const uint32_t localBegin = SourceRow(e, nodeFirst);
                const uint32_t localEnd = SourceRow(e, nodeFirst + a.ranksPerNode);
                plan.ForEach<true>(lane, [&](uint32_t row, uint32_t rows, uint32_t member, uint32_t owners) __aicore__ {
                    const uint32_t teamFirst = lane - member;
                    const uint32_t prefix = uint32_t(I32(qpPlan, workers + teamFirst));
                    const uint32_t before = uint32_t(I32(qpPlan, workers + lane)) - prefix;
                    const uint32_t after = uint32_t(I32(qpPlan, workers + lane + 1U)) - prefix;
                    const uint32_t total = uint32_t(I32(qpPlan, workers + teamFirst + owners)) - prefix;
                    const auto transferRemote = [&](uint32_t first, uint32_t count) __aicore__ {
                        const uint32_t from = count * before / total;
                        const uint32_t to = count * after / total;
                        if (to > from) transfer(row, first + from, to - from, true);
                    };
                    const uint32_t end = row + rows;
                    if (localBegin == localEnd || end <= localBegin || row >= localEnd) {
                        transferRemote(row, rows);
                        return;
                    }
                    const uint32_t localFirst = row > localBegin ? row : localBegin;
                    const uint32_t localLast = end < localEnd ? end : localEnd;
                    transferRemote(row, localFirst - row);
                    transferBand(row, localFirst, localLast - localFirst, member, owners);
                    transferRemote(localLast, end - localLast);
                });
            } else if (a.ranksPerNode && a.world > a.ranksPerNode && workers >= a.world &&
                       a.flexbalFastPath && a.balanceMap &&
                       !DispatchBf16() && (a.udmaStages & MegaMoeTransport::BackwardDispatch) &&
                       MegaMoeTransport::UseW8A8UdmaSchedule(a.udmaStages)) {
                // Keep the physical QP and ready counter. DispatchDy splits
                // mixed-source windows into peer runs before issuing GETs.
                plan.ForEachDyStripe(base, firstTask, workers, [&](uint32_t row, uint32_t first, uint32_t count) __aicore__ {
                    transferBand(row, first, count, 0U, 1U);
                });
            } else
#endif
            if (a.world <= workers) {
                ForEachExpertPeerRange<true>(e, firstTask, workers,
                    [&](uint32_t source, uint32_t first, uint32_t last) __aicore__ {
                    const uint32_t firstTile = first / plan.tileM, lastTile = (last - 1U) / plan.tileM;
                    // A single-tile span skips the plan walk but shares the same inlined dY transfer.
                    const bool single = firstTile == lastTile;
                    const uint32_t visits = single ? 1U : plan.tiles;
                    for (uint32_t visit = 0; visit < visits; ++visit) {
                        uint32_t tile = firstTile;
                        if (!single) {
                            tile = (plan.pivot + plan.TileOffset(visit)) % plan.tiles;
                            if (tile < firstTile || tile > lastTile) continue;
                        }
                        const uint32_t row = tile * plan.tileM;
                        const uint32_t from = row > first ? row : first;
                        const uint32_t to = last - row < plan.tileM ? last : row + plan.tileM;
                        transfer(row, from, to - from, source != a.rank);
                    }
                });
            } else {
                // At large EP a lane owns parts of several peers. Move the
                // whole logical lane, preserving team size and M256 counters.
                plan.ForEach(firstTask, [&](uint32_t row, uint32_t rows, uint32_t member, uint32_t owners) __aicore__ {
                    transferBand(row, row, rows, member, owners);
                });
            }
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else {
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, m);
            ForEachExpertPeerRange<true>(e, firstTask, workers,
                [&](uint32_t source, uint32_t first, uint32_t last) __aicore__ {
                    DispatchDy(e, first, last - first, ping, source != a.rank);
                });
            PublishFlag(DISPATCH_EXPERT_DONE, e, worker, 1);
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    return precedingTiles;
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::ReplayBeforeDispatch()
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    for (uint32_t e = 0; e < a.experts; ++e) {
        const uint32_t rows = Rows(e);
        if (rows) {
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, rows, UINT32_MAX, 256,
                                                256, 0, 0, 0x2000);
            ReplaySourceRows(worker, workers, e, true);
        }
        // Each producer advances through experts, including those with no rows.
        PublishFlag(REPLAY_READY, 0, worker, e + 1);
    }
    WaitWorkers(REPLAY_READY, 0, workers, a.experts);
}

template <class BLayout>
__aicore__ inline void FusedTrain::RecomputeGateUpExpert(KernelGemmFor<BLayout>& gemm, uint32_t e, uint32_t visit,
                                                         bool waitForReplay, uint32_t& recomputePhase)
{
    constexpr bool rowMajor = std::is_same_v<BLayout, Row>;
    const bool flexRecompute = FlexRecomputeParams(a);
    const uint32_t weightPitch = rowMajor ? 2U * a.ffn : a.ffn;
    const uint32_t dataPitch = a.replayRowBytes ? a.replayRowBytes : a.hidden;
    const uint32_t scalePitch = a.replayRowBytes ? a.replayRowBytes : a.hidden / 32U;
    const uint32_t start = Begin(e), m = Rows(e);
    if (!m) return;
    Scheduler scheduler(Catlass::GemmCoord{m, a.ffn, a.hidden}, Catlass::MatrixCoord{256U, 256U});
    const uint32_t jobs = scheduler.GetCoreLoops();
    const uint32_t firstJob =
        flexRecompute ? ((GetBlockIdx() + GetBlockNum() - recomputePhase) % GetBlockNum()) : GetBlockIdx();
    if (flexRecompute) recomputePhase = (recomputePhase + jobs) % GetBlockNum();
    if (firstJob < jobs) {
        if (waitForReplay) WaitWorkers(REPLAY_READY, 0, GetBlockNum(), visit + 1);
        const bool useHome = a.homeW1Fwd && e < a.experts / 2U;
        const uint64_t w1Base = useHome ? a.homeW1Fwd : a.w1;
        const uint64_t s1Base = useHome ? a.homeS1Fwd : a.s1;
        const uint32_t wSlot = useHome ? e : (e - a.fwdW1SlotBase);
        const uint64_t expertBase = uint64_t(wSlot) * 2U * a.ffn * a.hidden;
        const uint64_t side1Data = uint64_t(a.ffn) * (rowMajor ? 1U : a.hidden);
        const uint64_t side1Scale = uint64_t(a.ffn) * (rowMajor ? 2U : a.hidden / 32U);
        const auto p0 = MakeReceivedParams<BLayout>(
            Addr(a.xq + uint64_t(start) * dataPitch), Addr(w1Base + expertBase),
            Addr(a.sx + uint64_t(start) * scalePitch), Addr(s1Base + expertBase / 32U),
            Addr(a.gate + uint64_t(start) * a.ffn * 2), m, a.ffn, a.hidden, a.replayRowBytes, weightPitch);
        const auto p1 = MakeReceivedParams<BLayout>(
            Addr(a.xq + uint64_t(start) * dataPitch), Addr(w1Base + expertBase + side1Data),
            Addr(a.sx + uint64_t(start) * scalePitch), Addr(s1Base + expertBase / 32U + side1Scale),
            Addr(a.up + uint64_t(start) * a.ffn * 2), m, a.ffn, a.hidden, a.replayRowBytes, weightPitch);
        uint32_t sequence = 0;
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_RECOMPUTE, e, 0, m);
        if (flexRecompute) {
            const auto firstCoord = scheduler.GetBlockCoord(firstJob);
            gemm.PrefetchNext(p0, firstJob, firstCoord.m(), firstCoord.n(), false, true, true);
        }
        for (uint32_t job = firstJob; job < jobs; job += GetBlockNum()) {
            const auto coord = scheduler.GetBlockCoord(job);
            if (flexRecompute) {
                gemm.Run(p0, job, coord.m(), coord.n(), 0xffffffffU, false, false, true);
                gemm.PrefetchNext(p1, job, coord.m(), coord.n(), false, true, true);
                gemm.Run(p1, job, coord.m(), coord.n(), 0xffffffffU, false, false, true);
                const uint32_t nextJob = job + GetBlockNum();
                if (nextJob < jobs) {
                    const auto nc = scheduler.GetBlockCoord(nextJob);
                    gemm.PrefetchNext(p0, nextJob, nc.m(), nc.n(), false, true, true);
                }
            } else {
                gemm.Run(p0, job, coord.m(), coord.n());
                gemm.Run(p1, job, coord.m(), coord.n());
                PublishFlag(G1_SEQUENCE, e, GetBlockIdx(), ++sequence);
            }
        }
    }
    if (flexRecompute) {
        // Publish one expert-level completion per AIC so wave-ordered
        // ConsumeGradientTiles sees all recomputed Gate/Up tiles safely.
        if (firstJob < jobs) {
            SetFlag<HardEvent::FIX_S>(7);
            WaitFlag<HardEvent::FIX_S>(7);
            DataSyncBarrier<MemDsbT::ALL>();
        }
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(G1_SEQUENCE, e, GetBlockIdx())), 1);
        DataSyncBarrier<MemDsbT::ALL>();
    }
}

template <class BLayout>
__aicore__ inline void FusedTrain::RecomputeGateUp(KernelGemmFor<BLayout>& gemm, bool waitForReplay)
{
    constexpr bool rowMajor = std::is_same_v<BLayout, Row>;
    const bool flexRecompute = FlexRecomputeParams(a);
    uint32_t recomputePhase = 0U;
    for (uint32_t visit = 0; visit < a.experts; ++visit) {
        const uint32_t e = flexRecompute ? BackwardExpert(visit) : visit;
        RecomputeGateUpExpert<BLayout>(gemm, e, visit, waitForReplay, recomputePhase);
    }
    if (flexRecompute && rowMajor) PipeBarrier<PIPE_ALL>();
}

__aicore__ inline uint32_t FusedTrain::FirstWeightJob200B(uint32_t e, bool dw1) const
{
    const uint32_t cube = GetBlockIdx();
    if (e >= a.experts) return cube;
    const uint32_t k = (Rows(e) + 63U) / 64U;
    uint32_t order = 0;
    for (uint32_t i = 0; i < a.experts; ++i) {
        const uint32_t other = (Rows(i) + 63U) / 64U;
        if (other > k || (other == k && i < e)) ++order;
    }
    return WeightStartForShape((cube + 32U - guestWeightPhase_) % 32U, order, dw1, Dw2Jobs() % 32U);
}

__aicore__ inline uint32_t FusedTrain::FirstDxDw2Job(uint32_t expert, bool dx) const
{
    if (!a.balanceMap) return dx ? DxStart(expert) : Dw2Start(expert);
    if (rotateCubeJobs_)
        return dx ? DxStart(expert) : FirstWeightJob200B(expert, false);
    if (dx && UsesWholeDxRows() && !UsesUdmaDxHalves())
        return DxStart(expert);
    const uint32_t block = GetBlockIdx();
    const uint32_t dw2Rem = Dw2Jobs() % 32U;
    if (!a.flexbalFastPath || (MegaMoeTransport::W8A8StageMask(a.udmaStages) && !UsesReplicaSchedule()) ||
        GetBlockNum() != 32U || dw2Rem == 0U) {
        return block;
    }
    if (dw2Rem == 24U) {
        // For this H/F, dW2 has 24 leftover jobs per expert. Offset the dX
        // assignment and rotate both by expert slot to distribute the remainder.
        return (block + (expert % 4U) * 8U + (dx ? 8U : 0U)) % 32U;
    }
    return dx ? block : WeightStartForShape(block, expert, false, dw2Rem);
}

__aicore__ inline Gemm::Params FusedTrain::MakeOutputParams(bool backward, uint32_t e, uint32_t rows) const
{
    const uint32_t start = Begin(e), k = backward ? 2 * a.ffn : a.ffn;
    const uint64_t qa = (backward ? a.dzq : a.bq) + uint64_t(start) * k;
    const uint64_t sa = (backward ? a.sz : a.sb) + uint64_t(start) * (k / 32);
    const uint64_t stride = uint64_t(a.hidden) * k;
    const uint64_t qb = backward ? DgradExpert(e, 0, a.w1b, stride) : a.w2 + e * stride;
    const uint64_t sb = backward ? DgradExpert(e, 1, a.s1b, stride / 32) : a.s2 + e * (stride / 32);
    return MakeParams(Addr(qa), Addr(qb), Addr(sa), Addr(sb),
                      Addr(a.packedY + uint64_t(start) * a.hidden * 2), rows, a.hidden, k);
}

__aicore__ inline bool FusedTrain::UsesEarlyGuestDx(uint32_t e, uint32_t rows) const
{
    if (FlexPipeline(MegaMoeTransport::kFlexGrad) && (readyGrad_ || !UsesUdmaDxHalves()) && rows)
        return splitDy_.Contains(e) || e == hotExpert_ || EarlyDxAliasFree(rows, a.hidden, (rows - 1U) / kEarlyDxRow, a.dyRowBytes);
    return e == firstBackwardExpert_ && rows && a.balanceMap && replica_.IsReplicaSlot(e) && a.flexbalFastPath &&
           (a.shared.f == 0U || a.shared.mxDy.data) && UsesWaveBackwardParams(a) && a.replaySourceX && !DispatchBf16() &&
           UsesReplicaSchedule() && UsesWholeDxRows() && (readyGrad_ || !UsesUdmaDxHalves()) &&
           EarlyDxAliasFree(rows, a.hidden, (rows - 1) / kEarlyDxRow, a.dyRowBytes);
}

// Every lane publishes a monotonic W1.T prefix covering data AND scales.
// Sample at most once per scheduling probe, without blocking on a late lane.
__aicore__ inline uint32_t FusedTrain::W1ReadyPrefix(uint32_t e, uint32_t known) const
{
    return CommonW1Prefix(known, a.hidden / 256U, GetBlockNum(), [&](uint32_t w) __aicore__ {
        return ReadGmByPassDCache(replica_.Line(0, e, w));
    });
}

__aicore__ inline bool FusedTrain::TryRunEarlyGuestDx(uint32_t e, uint32_t rows, uint32_t& weightPrefix,
                                                     MegaMoeBalance::GradientPoll& poll, BorrowedFix* pending)
{
    const auto workers = GetBlockNum();
    Scheduler scheduler(Catlass::GemmCoord{rows, a.hidden, 2 * a.ffn}, Catlass::MatrixCoord{256U, 256U});
    const auto total = scheduler.GetCoreLoops();
    const bool rowFirst = e == hotExpert_ || OwnerDxOrder(e, rows);
    const auto position = [&](uint32_t job) __aicore__ {
        return rowFirst ? Catlass::GemmCoord{job / DxColumns(), job % DxColumns(), 0}
                        : scheduler.GetBlockCoord(job);
    };
    bool checkedWeights = false;
    const auto job = earlyDx_.Find(total, workers, readyGrad_ ? 8U : 1U,
        [&](uint32_t j) __aicore__ { return SafeEarlyDx(e, rows, position(j).m()); },
        [&](uint32_t j) __aicore__ {
            const auto tile = position(j);
            const auto required = EarlyDxDzRequired(scheduler.GetActualBlockShape(tile).m(), DzStripes());
            auto* line = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, tile.m()));
            if (ReadGmByPassDCache(line + kEarlyDxDzWord) < static_cast<int32_t>(required)) return false;
            if (!replica_.IsReplicaSlot(e)) return true;
            const uint32_t need = readyGrad_ ? tile.n() + 1U : a.hidden / 256U;
            if (weightPrefix < need && !checkedWeights) {
                weightPrefix = W1ReadyPrefix(e, weightPrefix);
                checkedWeights = true;
            }
            return weightPrefix >= need;
        });
    if (job == UINT32_MAX) return false;
    const auto coord = position(job);
    const auto shape = scheduler.GetActualBlockShape(coord);
    auto* ready = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, coord.m()));
    poll.Stop();
    DataSyncBarrier<MemDsbT::ALL>();
#ifdef DEEPEP_MEGAMOE_TIMER
    bool detail = false;
    // Keep FIRST and COUNT for existing trace readers. Also time subsequent
    // borrowed tiles, otherwise they look like idle Cube intervals.
    const bool traceAllDx = detail || (readyGrad_ && UsesAlignedFullDxReplay());
    MegaMoeTrainTimerPassiveScope timer(traceAllDx || earlyDxJobs_ == 0 ? timer_ : nullptr,
                                       MegaMoeTrainTimer::AIC_BW_DX, e,
                                       coord.m() * kEarlyDxRow, shape.m(), coord.n() * 256, kEarlyDxRow, 256,
                                       2 * a.ffn, shape.n(), (detail || earlyDxJobs_) ? 0x426a : 0x4235);
#endif
    cubeGemm->Run(MakeOutputParams(true, e, rows), job, coord.m(), coord.n(),
                  0xffffffffU, false, false, true);
    if (pending) {
        RetireBorrowedFix(*pending);
        SetFlag<HardEvent::FIX_S>(EVENT_ID5);
        pending->dx = ready + DxDoneWord(coord.n());
    } else {
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
        DataSyncBarrier<MemDsbT::ALL>();
        AscendC::AtomicAdd(ready + DxDoneWord(coord.n()), int32_t(1));
        DataSyncBarrier<MemDsbT::ALL>();
    }
    earlyDx_.Retire(job, workers);
    ++earlyDxJobs_;
    return true;
}

// Large shared homes return complete low row groups first. Unlike an early
// guest tile, this path starts only after all dY readers and dZ producers
// have retired. A boundary never carries a prefetch across projections.
__aicore__ inline void FusedTrain::ComputeOwnerDx(uint32_t e, uint32_t rows, bool dzChecked)
{
    if (!dzChecked) WaitWorkers(DZ_DONE, e, VCores());
    const auto params = MakeOutputParams(true, e, rows);
    const uint32_t jobs = ((rows + 255U) / 256U) * DxColumns();
    const uint32_t workers = GetBlockNum();
    const auto borrowed = [&](uint32_t job) __aicore__ {
        return earlyDxJobs_ && earlyDx_.Finished(job, SafeEarlyDx(e, rows, job / DxColumns()), workers);
    };
    for (uint32_t start = FirstDxDw2Job(e, true); start < jobs; start += workers * kOwnerDxBatch) {
        const uint32_t limit = start + workers * kOwnerDxBatch;
        const uint32_t end = limit < jobs ? limit : jobs;
        if (readyGrad_ && earlyDxJobs_) {
            uint32_t pending = start;
            while (pending < end && borrowed(pending)) pending += workers;
            if (pending >= end) continue;
        }
        {
            const uint32_t firstRow = start / DxColumns() * 256U;
            const uint32_t last = (start + (end - 1U - start) / workers * workers) / DxColumns();
            const uint32_t rowEnd = (last + 1U) * 256U;
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DX, e, firstRow,
                (rowEnd < rows ? rowEnd : rows) - firstRow, UINT32_MAX, 256, 256, 2 * a.ffn, a.hidden, 0x4238);
            for (uint32_t job = start; job < end; job += workers) {
                if (borrowed(job)) continue;
                cubeGemm->Run(params, job, job / DxColumns(), job % DxColumns(), 0xffffffffU, false, false, true);
                const uint32_t next = job + workers;
                if (next < end && !borrowed(next))
                    cubeGemm->PrefetchNext(params, next, next / DxColumns(), next % DxColumns(), false, true, true);
            }
            SetFlag<HardEvent::FIX_S>(7);
            WaitFlag<HardEvent::FIX_S>(7);
            DataSyncBarrier<MemDsbT::ALL>();
            for (uint32_t job = start; job < end; job += workers) {
                if (borrowed(job)) continue;
                auto* counters = reinterpret_cast<__gm__ int32_t*>(
                    FlagAddress(DISPATCH_ROW_READY, e, job / DxColumns()));
                AscendC::AtomicAdd(counters + DxDoneWord(job % DxColumns()), int32_t(1));
            }
            DataSyncBarrier<MemDsbT::ALL>();
        }
        // At most one ready priority tile per batch. Resume the same cursor
        // in the next input wait or final drain if this Cube ends first.
        if (priorityDw1_ && CanRunReadyDw1Tile(true) && priorityDw1_) RunReadyDw1Tile(false, readyGrad_);
    }
}

__aicore__ inline void FusedTrain::ComputeOutputExpert(uint32_t e, bool dzChecked)
{
    const uint32_t m = Rows(e);
    const auto params = MakeOutputParams(true, e, m);
    Scheduler scheduler(params.problemShape, Catlass::MatrixCoord{256U, 256U});
    const uint32_t totalJobs = scheduler.GetCoreLoops();
    const bool wholeRows = UsesWholeDxRows();
    const bool split = wholeRows && UsesUdmaDxHalves();
    const bool rowFirst = e == hotExpert_;
    bool pendingDy = rowFirst;
    const uint32_t marks = HotDyMarks(e, m);
    uint32_t safeGroups = freeDxTiles_;
    const uint32_t columns = (a.hidden + 255U) / 256U;
    const bool replicaWeights = replica_.IsReplicaSlot(e);
    const uint32_t firstDxJob = FirstDxDw2Job(e, true);
    const bool earlyDx = UsesEarlyGuestDx(e, m) &&
                         (earlyDxJobs_ || !FlexPipeline(MegaMoeTransport::kFlexGrad));
    const auto borrowed = [&](uint32_t job) __aicore__ {
        if (!earlyDx) return false;
        const uint32_t group = rowFirst ? job / columns : scheduler.GetBlockCoord(job).m();
        return earlyDx_.Finished(job, SafeEarlyDx(e, m, group), GetBlockNum());
    };
    if (!replicaWeights && firstDxJob < totalJobs && !borrowed(firstDxJob)) {
        cubeGemm->PrefetchNext(params, firstDxJob, rowFirst ? firstDxJob / columns : 0xffffffffU,
                               rowFirst ? firstDxJob % columns : 0U, false, true, false);
    }
    if (!dzChecked) WaitWorkers(DZ_DONE, e, VCores());
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DX, e, 0, m);
    // DZ_DONE retires all dHp reads. Only the row-first loop can advance
    // past the free prefix while the token dY transpose is still running.
    // Only split dY makes every job eligible. Otherwise earlyDx_.next may
    // have skipped live aliases, so keep the per-job drain below. A full
    // monotone W1 prefix + acquire replaces all per-tile replica waits.
    const bool guest = guestPipe_ && replicaWeights && m >= kLargeGuestRows && splitDy_.Contains(e) &&
                       !rowFirst && replica_.AllStripesReady(0, e, columns);
    if (guest) DataSyncBarrier<MemDsbT::ALL>();
    if (wholeRows && (!earlyDx || guest) && !rowFirst) {
        const bool allReady = guest || (replicaWeights && replica_.AllStripesReady(0, e, columns));
        if (allReady && !guest) DataSyncBarrier<MemDsbT::ALL>();
        // Half-row UDMA and replica weight waits need per-tile publication; 2-slot FIX_S ping-pong hides drain.
        const uint32_t dxBatch = (split || (replicaWeights && !allReady)) ? 1U : (Total() > 8192U ? 8U : 4U);
        cubeGemm->RunDxRange(
            params, earlyDx ? earlyDx_.next : firstDxJob, dxBatch, replicaWeights && !allReady,
            [&](uint32_t stripes) __aicore__ { replica_.Wait(0, e, stripes); },
            [&](Scheduler& sched, uint32_t job) __aicore__ {
                const auto coord = sched.GetBlockCoord(job);
                const uint32_t counter = 1 + (split && coord.n() >= kDxHalfTiles);
                auto* counters = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, coord.m()));
#ifdef DEEPEP_MEGAMOE_TIMER
                MegaMoeTrainTimerPassiveScope ready(split ? timer_ : nullptr, MegaMoeTrainTimer::AIC_BW_DX, e,
                                                    coord.m() * 256, sched.GetActualBlockShape(coord).m(),
                                                    coord.n() * 256, 256, 256, 0, 256, 0x4234);
#endif
                DataSyncBarrier<MemDsbT::ALL>();
                AscendC::AtomicAdd(counters + counter, int32_t(1));
                DataSyncBarrier<MemDsbT::ALL>();
            }, earlyDx ? earlyDx_.retired : 0U, allReady);
        return;
    }
    uint32_t sequence = 0;
    uint32_t pendingJobs[8];
    uint32_t pendCnt = 0;
    // Half-row UDMA and replica weight waits need per-tile publication.
    const uint32_t dxBatch = (split || replicaWeights) ? 1U : (Total() > 8192U ? 8U : 4U);
    const auto flushDx = [&]() __aicore__ {
        if (!pendCnt) return;
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
        DataSyncBarrier<MemDsbT::ALL>();
        for (uint32_t i = 0; i < pendCnt; ++i) {
            auto coord = scheduler.GetBlockCoord(pendingJobs[i]);
            if (rowFirst) {
                coord = Catlass::GemmCoord{pendingJobs[i] / columns, pendingJobs[i] % columns, 0};
            }
            const uint32_t counter = 1 + (split && coord.n() >= kDxHalfTiles);
            auto* counters = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, coord.m()));
#ifdef DEEPEP_MEGAMOE_TIMER
            MegaMoeTrainTimerPassiveScope ready(split ? timer_ : nullptr, MegaMoeTrainTimer::AIC_BW_DX, e,
                                                coord.m() * 256, scheduler.GetActualBlockShape(coord).m(),
                                                coord.n() * 256, 256, 256, 0, 256, 0x4234);
#endif
            AscendC::AtomicAdd(counters + counter, int32_t(1));
        }
        DataSyncBarrier<MemDsbT::ALL>();
        pendCnt = 0;
    };
    for (uint32_t job = firstDxJob; job < totalJobs; job += GetBlockNum()) {
        if (borrowed(job)) continue;
        if (replicaWeights) replica_.Wait(0, e, scheduler.GetBlockCoord(job).n() + 1);
        const uint32_t nextJob = job + GetBlockNum();
        const uint32_t tileM = rowFirst ? job / columns : 0xffffffffU;
        const uint32_t tileN = rowFirst ? job % columns : 0U;
        if (pendingDy && tileM >= safeGroups) {
            const uint32_t mark = HotDyReads::Required(tileM, freeDxTiles_);
            if (mark <= marks) {
                // The original full release always suffices, even if a
                // producer took a fallback without publishing any marks.
                const int32_t readers = static_cast<int32_t>(GetBlockNum());
                auto* all = reinterpret_cast<__gm__ int32_t*>(FlagAddress(D_WGRAD_READY, e, 0));
                auto* prefix = DyStripeLine(e, mark - 1U);
                while (ReadGmByPassDCache(prefix) < readers) {
                    if (ReadGmByPassDCache(all) >= readers) {
                        pendingDy = false;
                        break;
                    }
                    const uint64_t begin = GetSystemCycle();
                    while (GetSystemCycle() - begin < 64) {}
                }
                DataSyncBarrier<MemDsbT::ALL>();
                safeGroups = freeDxTiles_ + mark * HotDyReads::groupsPerMark;
            } else {
                // Includes the ragged suffix. dW2 still requires every store.
                WaitWorkers(D_WGRAD_READY, e, GetBlockNum());
                pendingDy = false;
            }
        }
        cubeGemm->Run(params, job, tileM, tileN, 0xffffffffU, false, false, true);
        if (!replicaWeights && nextJob < totalJobs && !borrowed(nextJob)) {
            cubeGemm->PrefetchNext(params, nextJob, rowFirst ? nextJob / columns : 0xffffffffU,
                                   rowFirst ? nextJob % columns : 0U, false, true, true);
        }
        if (wholeRows) {
            pendingJobs[pendCnt++] = job;
            if (pendCnt >= dxBatch) flushDx();
            continue;
        }
        // AIV senders still consume the original job stream and read its retirement flag.
        PublishFlag(DX_SEQUENCE, e, firstDxJob, ++sequence);
    }
    flushDx();
    if (pendingDy) WaitWorkers(D_WGRAD_READY, e, GetBlockNum());
}

__aicore__ inline bool FusedTrain::SendNextDxTile(uint32_t& visit, uint32_t& sequence, bool wait)
{
    const uint32_t worker = VCore() / 2;
    while (visit < a.experts) {
        const uint32_t expert = BackwardExpert(visit);
        Scheduler scheduler(Catlass::GemmCoord{Rows(expert), a.hidden, 2 * a.ffn}, Catlass::MatrixCoord{256U, 256U});
        const uint32_t job = worker + sequence * GetBlockNum();
        if (job >= scheduler.GetCoreLoops()) {
            ++visit;
            sequence = 0;
            continue;
        }
        if (wait) {
            WaitFlagValue(DX_SEQUENCE, expert, worker, sequence + 1);
        } else if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(DX_SEQUENCE, expert, worker))) <=
                   static_cast<int32_t>(sequence)) {
            return false;
        } else {
            DataSyncBarrier<MemDsbT::ALL>();
        }
        const auto coord = scheduler.GetBlockCoord(job);
        const auto shape = scheduler.GetActualBlockShape(coord);
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE, expert, coord.m() * 256,
                                            shape.m(), coord.n() * 256);
        SendTile(expert, coord.m() * 256, coord.n() * 256, shape.m(), shape.n());
        ++sequence;
        return true;
    }
    return false;
}

// Only whole BF16 dX groups use this path. A skipped head remains the
// lowest unsent sequence. Probe a bounded number of *other* ready groups
// before blocking, including in the final drain. Each sender owns its band.
__aicore__ inline bool FusedTrain::SendFlexDxGroup(uint32_t expert, uint32_t rows, uint32_t& head, bool wait)
{
    const uint32_t groups = (rows + 255U) / 256U;
    const uint32_t worker = VCore() / 2U;
    const int32_t columns = a.hidden / 256U;
    const auto bandFor = [&](uint32_t tile, uint32_t extent) __aicore__ {
        // Only full groups alternate. A partial group keeps all 32 workers
        // and does not consume a turn in the next expert's rotation.
        if (UsesDxTeam16() && extent == 256U) {
            constexpr uint32_t size = FlexDxWindow::pairTeamSize;
            return MegaMoeImpl::GetBalancedTokenRange(extent, flexDx_.TeamWorker<size>(tile, worker), size);
        }
        if (extent == 256U && UsesDxTeams())
            return MegaMoeImpl::GetBalancedTokenRange(extent, flexDx_.TeamWorker(tile, worker),
                                                      FlexDxWindow::teamSize);
        return MegaMoeImpl::GetBalancedTokenRange(extent, worker, GetBlockNum());
    };
    for (uint32_t delta = 0; delta < FlexDxWindow::depth && head + delta < groups; ++delta) {
        if (flexDx_.Done(delta)) continue;
        const uint32_t tile = FlexDxWindow::Tile(head + delta, groups, a.rank, expert == hotExpert_);
        const uint32_t row = tile * 256U, extent = rows - row < 256U ? rows - row : 256U;
        const auto band = bandFor(tile, extent);
        if (band.count) {
            auto* done = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, expert, tile)) + 1;
            if (ReadGmByPassDCache(done) < columns) continue;
            DataSyncBarrier<MemDsbT::ALL>();
            SendDxRows(expert, row + band.start, band.count, 0, a.hidden, wait);
        }
        flexDx_.Retire(head, delta);
        return true;
    }
    if (!wait) return false;
    // The head cannot be empty or already retired here.
    const uint32_t tile = FlexDxWindow::Tile(head, groups, a.rank, expert == hotExpert_);
    const uint32_t row = tile * 256U, extent = rows - row < 256U ? rows - row : 256U;
    auto* done = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, expert, tile)) + 1;
    {
        while (ReadGmByPassDCache(done) < columns) {}
    }
    DataSyncBarrier<MemDsbT::ALL>();
    const auto band = bandFor(tile, extent);
    SendDxRows(expert, row + band.start, band.count, 0, a.hidden, true);
    flexDx_.Retire(head, 0);
    return true;
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline bool FusedTrain::SendNextDxRowGroup(uint32_t& visit, uint32_t& sequence, bool wait, DpDuringDxDrain* dp)
{
    const uint32_t worker = VCore() / 2;
    while (visit < a.experts) {
        const uint32_t expert = BackwardExpert(visit);
        const uint32_t m = Rows(expert);
        if (sequence * 256U >= m) {
            if (UsesDxTeams()) flexDx_.FinishExpert(m);
            ++visit;
            sequence = 0;
            continue;
        }
        if (!dp && FlexPipeline(MegaMoeTransport::kFlexDx) && !UsesUdmaDxHalves())
            return SendFlexDxGroup(expert, m, sequence, wait);
        uint32_t tile = sequence;
#ifdef DEEPEP_MEGAMOE_UDMA
        // Each source peer owns a sorted interval of expert rows. Stagger the
        // first tile across ranks and interleave opposite halves of that list.
        // The hot-expert prefix must still drain in its original ready order.
        if ((a.udmaStages & MegaMoeTransport::BackwardCombine) && expert != hotExpert_ && m > 256U) {
            const uint32_t tiles = (m + 255U) / 256U;
            const uint32_t offset = sequence / 2U + (sequence & 1U) * ((tiles + 1U) / 2U);
            tile = offset + a.rank % tiles;
            if (tile >= tiles) tile -= tiles;
        }
#endif
        const uint32_t row = tile * 256U;
        const uint32_t rows = m - row < 256 ? m - row : 256;
        const auto band = MegaMoeImpl::GetBalancedTokenRange(rows, worker, GetBlockNum());
        if (band.count) {
            auto* counters = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, expert, tile));
            // Both ready halves, a single ready half and the ordinary full row
            // share one sender. Publish progress only after issuing that same band.
            uint32_t col = 0, width = a.hidden, nextHalf = 0;
            const bool split = UsesUdmaDxHalves();
            if (split) {
                while (true) {
                    const bool lower = ReadGmByPassDCache(counters + 1) >= int32_t(kDxHalfTiles);
                    const bool upper = ReadGmByPassDCache(counters + 2) >= int32_t(kDxHalfTiles);
                    if (lower && upper) {
                        col = dxSentHalf_ == 1 ? kDxHalfColumns : 0;
                        if (dxSentHalf_) width = kDxHalfColumns;
                        break;
                    }
                    if (!dxSentHalf_ && (lower || upper)) {
                        col = lower ? 0 : kDxHalfColumns;
                        width = kDxHalfColumns;
                        nextHalf = lower ? 1U : 2U;
                        break;
                    }
                    if (!wait) return false;
                }
            } else {
                const int32_t columns = (a.hidden + 255) / 256;
                while (ReadGmByPassDCache(counters + 1) < columns) {
                    if (!wait) return false;
                    if constexpr (MegaMoeFlexTrain::kOnly) continue;  // FlexBal uses its own dP pages.
                    if (!dp || expert != dp->lastExpert || sequence != 0U || dp->nextRow >= dp->rows) continue;
                    // DZ_DONE for the final expert proves all dP products are available.
                    if (dp->readyProducers != VCores() &&
                           ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                               FlagAddress(DZ_DONE, a.experts - 1U, 0))) >= static_cast<int32_t>(VCores())) {
                        DataSyncBarrier<MemDsbT::ALL>();
                        dp->readyProducers = VCores();
                    }
                    if (dp->readyProducers != VCores()) continue;
                    if (ReadGmByPassDCache(counters + 1) >= columns) break;
    #ifdef DEEPEP_MEGAMOE_UDMA
                    RetireDxPut();
    #endif
                    PipeBarrier<PIPE_ALL>();
                    {
                        // Check the original dX ready flag between unchanged dP batches.
                        MegaMoeTrainTimerPassiveScope assist(timer_, MegaMoeTrainTimer::AIV_BW_DP_SEND,
                                                             expert, dp->nextRow, 1U, UINT32_MAX,
                                                             1U, 1U, 0U, 0U, 0x4401);
                        ComputeDp(worker, GetBlockNum(), &dp->nextRow, dp->rows, UINT32_MAX,
                                  counters + 1, columns);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
            DataSyncBarrier<MemDsbT::ALL>();
            SendDxRows(expert, row + band.start, band.count, col, width, wait);
            if (split) {
                dxSentHalf_ = nextHalf;
                if (nextHalf) return true;
            }
        }
        ++sequence;
        return true;
    }
    return false;
}

__aicore__ inline Gemm::Params FusedTrain::MakeDw2Params(uint32_t e, uint32_t k) const
{
    const uint32_t before = PadBegin(e);
    return MakeParams(Addr(a.dt + uint64_t(before) * a.hidden), Addr(a.bt + uint64_t(before) * a.ffn),
                      Addr(a.sdt + uint64_t(before / 32) * a.hidden), Addr(a.sbt + uint64_t(before / 32) * a.ffn),
                      GradientOutput(e, 1), a.hidden, a.ffn, k, TokenPitch(e));
}

__aicore__ inline uint32_t SharedHomeCount(const MegaMoeBalance::GradientTiles& gt)
{
    uint32_t count = 0U;
    for (uint32_t i = 0U; i < MegaMoeBalance::kTrainingHomeCapacity / 32U; ++i) {
        uint32_t w = gt.sharedHomes.bits[i];
        while (w != 0U) {
            w &= (w - 1U);
            ++count;
        }
    }
    return count;
}

__aicore__ inline uint32_t EarlyDw2NonSharedTail(
    const TrainParams& a, const MegaMoeBalance::GradientTiles& gt,
    uint32_t e, uint32_t hotExpert, uint32_t rows, uint32_t jobs, uint32_t workers)
{
    if (a.balanceMap && (e >= a.experts / 2U || gt.SharedHome(e))) return 0U;
    if (!a.balanceMap && e + 1U == a.experts && hotExpert == UINT32_MAX) return 0U;
    if (e == hotExpert || rows < 4096U || jobs <= workers || !MegaMoeFlexTrain::Fp32WeightGrad(a) ||
        ((a.hidden | a.ffn) & 255U) != 0U) {
        return 0U;
    }
    return MegaMoeTrainW8A8::StandaloneDw1SplitTail(jobs, workers);
}

__aicore__ inline bool FusedTrain::CanBorrowDw2(uint32_t visit)
{
    // The token-axis dY and Hp planes are immutable after every producer publishes.
    // This Cube owns the same output tiles when it resumes dW2 in the normal phase.
    const uint32_t jobs = ((a.hidden + 255) / 256) * ((a.ffn + 255) / 256);
    const uint32_t workers = GetBlockNum();
    while (dw2DonorVisit_ < visit) {
        const uint32_t donor = BackwardExpert(dw2DonorVisit_);
        const uint32_t splitStart =
            jobs - EarlyDw2NonSharedTail(a, gradientTiles_, donor, hotExpert_, Rows(donor), jobs, workers);
        if (dw2Job_ < splitStart) {
            const auto dz = Dw2DzInputs(donor);
            const uint32_t dependencies = workers + dz.count;
            while (dw2Producers_ < dependencies) {
                const bool needDz = dw2Producers_ >= workers;
                auto ready = reinterpret_cast<__gm__ int32_t*>(
                    FlagAddress(needDz ? DZ_DONE : D_WGRAD_READY, donor, 0));
                if (ReadGmByPassDCache(ready) < static_cast<int32_t>(needDz ? VCores() : workers)) return false;
                dw2Producers_ = needDz ? dependencies : workers;
            }
            if (Rows(donor)) return true;
        }
        ++dw2DonorVisit_;
        dw2Job_ = FirstDxDw2Job(BackwardExpert(dw2DonorVisit_), false);
        dw2Producers_ = 0;
    }
    return false;
}

__aicore__ inline bool FusedTrain::CanBorrowSharedGradient()
{
    if (!borrowShared_ ||
        (a.shared.m >= 16384U && hotExpert_ == UINT32_MAX && !gradientTiles_.sharedHomes.Any()) ||
        sharedGradientJob_ == MegaMoeSharedBF16::kSharedMxGradientJobs) {
        return false;
    }
    // Job 0 reads only token dY and activation. Both dW1 planes need all dZ producers.
    if (sharedGradientJob_ > 1U) return true;  // The first dW1 already acquired both dZ planes.
    const bool dz = sharedGradientJob_ != 0U;
    const uint32_t slot = dz ? MegaMoeSharedBF16::TokenDzSlot() : 0U;
    const uint32_t target = dz ? MegaMoeSharedBF16::TokenDzTarget() : GetBlockNum();
    auto* flag = reinterpret_cast<__gm__ int32_t*>(FlagAddress(SHARED_VECTOR, 0, slot));
    return ReadGmByPassDCache(flag) >= static_cast<int32_t>(target);
}

__aicore__ inline void FusedTrain::RunSharedGradient(bool borrowed)
{
    // Shared and routed tiles use the same L1 and event credits. Retire the
    // preceding routed tile before the full shared projection resets MMAD.
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::ALL>();
    const uint32_t job = sharedGradientJob_;
    // After each dW1, skip its paired dX projection if the row stream did it.
    if (a.shared.transposeWeightGrad && job == 1U) {
        sharedGradientJob_ = MegaMoeSharedBF16::kSharedMxGradientJobs;
    } else {
        sharedGradientJob_ += job % 2 ? 2 : 1;
    }
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_MX_GRAD, 0, job, 1,
                                        UINT32_MAX, 256, 256, 0, 0, borrowed ? 0x426b : 0U);
    MegaMoeSharedBF16::BackwardMxProjection(a.shared, *cubeGemm, job);
    if (sharedGradientJob_ == MegaMoeSharedBF16::kSharedMxGradientJobs)
        PublishFlag(SHARED_CUBE, 0, GetBlockIdx(), kSharedComplete);
}

__aicore__ inline void FusedTrain::WaitDhpInput(uint32_t visit, uint32_t row, uint32_t rows)
{
    const uint32_t e = BackwardExpert(visit);
    auto ready = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, row / WavePlan::tileM));
    for (;;) {
        bool runShared = false, runDw1 = false;
        const bool flex = FlexPipeline(MegaMoeTransport::kFlexGrad);
        {
            MegaMoeTrainTimerPassiveScope wait(timer_, MegaMoeTrainTimer::AIC_BW_DHP_WAIT, e, row, rows);
            for (;;) {
                // Recheck only when a potential donor was found, before starting its work.
                if (ReadGmByPassDCache(ready) >= static_cast<int32_t>(rows)) {
                    DataSyncBarrier<MemDsbT::ALL>();
                    return;
                }
                if (CanBorrowDw2(visit)) break;
                runShared = CanBorrowSharedGradient();
                if (runShared) break;
                if (flex && CanRunReadyDw1Tile()) {
                    runDw1 = true;
                    break;
                }
                const uint64_t start = GetSystemCycle();
                while (GetSystemCycle() - start < 64) {
                }
            }
        }
        if (ReadGmByPassDCache(ready) >= static_cast<int32_t>(rows)) {
            DataSyncBarrier<MemDsbT::ALL>();
            return;
        }
        if (runShared) {
            RunSharedGradient(flex);
            continue;
        }
        if (runDw1) {
            RunReadyDw1Tile(false, true);
            continue;
        }
        const uint32_t donor = BackwardExpert(dw2DonorVisit_);
        const uint32_t k = (Rows(donor) + 63) / 64 * 64;
        const auto params = MakeDw2Params(donor, k);
        Scheduler scheduler(params.problemShape, Catlass::MatrixCoord{256U, 256U});
        const auto coord = WeightBlockCoord(params.problemShape, dw2Job_), shape = scheduler.GetActualBlockShape(coord);
        MegaMoeTrainTimerPassiveScope tile(timer_, MegaMoeTrainTimer::AIC_BW_DW2, donor, coord.m() * 256, shape.m(),
                                           coord.n() * 256, 256, 256, k, shape.n(), flex ? 0x4269 : 0U);
        DataSyncBarrier<MemDsbT::ALL>();
        RunGradientJob(params, dw2Job_, donor, 1);
        if (a.balanceMap) {
            SetFlag<HardEvent::FIX_S>(7);
            WaitFlag<HardEvent::FIX_S>(7);
        }
        dw2Job_ += GetBlockNum();
    }
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::ComputeDBTiles()
{
    const uint32_t workers = GetBlockNum();
    const bool streamRecompute = FlexRecomputeParams(a) && !a.rowMajorRecomputeWeight;
    const bool replayBeforeDispatch =
        SaveMode() == kSaveNone && a.replaySourceX && (!a.balanceMap || FlexRecomputeParams(a));
    uint32_t recomputePhase = 0U;
    dw2Job_ = FirstDxDw2Job(BackwardExpert(0), false);
    uint32_t precedingTiles = 0;
    // 2-slot FIX_S ping-pong overlaps DB_SEQUENCE flag publication with the next dHp tile's MMAD.
    bool hasPendingDb = false;
    uint32_t pendingDbExpert = 0U;
    uint32_t dbFixSlot = 0U;
    auto retirePendingDb = [&]() __aicore__ {
        if (!hasPendingDb) return;
        WaitFlag<HardEvent::FIX_S>(dbFixSlot ? EVENT_ID7 : EVENT_ID6);
        DataSyncBarrier<MemDsbT::ALL>();
        AscendC::AtomicAdd(
            reinterpret_cast<__gm__ int32_t*>(FlagAddress(DB_SEQUENCE, pendingDbExpert, GetBlockIdx())),
            int32_t(1));
        DataSyncBarrier<MemDsbT::ALL>();
        hasPendingDb = false;
    };
    for (uint32_t visit = 0; visit < a.experts; ++visit) {
        const uint32_t e = BackwardExpert(visit);
        const uint32_t m = Rows(e);
        if (!m) continue;
        // Publish completed guest and shared-home dW2/dW1 before starting regular
        // non-shared home work so both guest ranks and owner ranks publish their
        // distributed gradient tiles 2-4.5 ms earlier and overlap FP32 Owner SUM
        // across the entire regular-home Recompute/dHp/dX span.
        if (a.balanceMap && (gradientTiles_.sharedHomes.Any() || Begin(a.experts / 2U) < Total()) &&
            e < a.experts / 2U && !gradientTiles_.SharedHome(e) && visit > 0U &&
            UsesWaveBackwardParams(a)) {
            retirePendingDb();
            const uint32_t dw2Jobs = Dw2Jobs();
            while (CanBorrowDw2(visit)) {
                const uint32_t donor = BackwardExpert(dw2DonorVisit_);
                if (donor == hotExpert_ || (donor < a.experts / 2U && !gradientTiles_.SharedHome(donor))) break;
                const uint32_t k = (Rows(donor) + 63U) / 64U * 64U;
                const auto dw2Params = MakeDw2Params(donor, k);
                MegaMoeTrainTimerPassiveScope tile(timer_, MegaMoeTrainTimer::AIC_BW_DW2, donor, 0U, a.hidden,
                                                   static_cast<uint32_t>(-1), 256U, 256U, k, a.ffn, 0x426cU);
                DataSyncBarrier<MemDsbT::ALL>();
                auto* flags = gradientTiles_.Flags(a.rank, donor, 1);
                const bool packed = gradientTiles_.packedPartials && donor >= a.experts / 2U;
                cubeGemm->RunWeightPublishRange(
                    dw2Params, dw2Job_, a.transposeWeightGrad, MegaMoeFlexTrain::Fp32WeightGrad(a), packed,
                    [&](uint32_t row, uint32_t col) __aicore__ {
#ifdef DEEPEP_MEGAMOE_TIMER
                        GradientPublishTimer publish(timer_, true, donor, row, col, k, gradientTiles_.OutputCols(1));
#endif
                        MegaMoeBalance::WriteGradientTilePairFlags(flags, a.balanceEpoch, row, col,
                                                                   gradientTiles_.OutputCols(1));
                        RecordReplicaRelease(donor, 1, row, col);
                    });
                dw2Job_ = dw2Jobs;
            }
            // Publish guest/shared-home dW1 before regular home dHp in recompute
            // mode (where recompute hides the dX latency) and in saved mode when
            // per-expert dW2/dW1 tile count fits within 512/1024 tiles (32 tiles/Cube
            // on 32 Cubes, matching uint32_t OwnedTileMask / readyDw1_.retired[e]),
            // while skipping low-fan-in multi-hotspot corr Owners so cold dHp/dX
            // does not stall behind multiple hot dW1 passes.
            const uint32_t sharedCount = SharedHomeCount(gradientTiles_);
            const bool lowFanInCorr =
                sharedCount >= 2U && gradientTiles_.indexedGuests != UINT32_MAX &&
                gradientTiles_.indexedGuests <= 4U * sharedCount;
            const bool earlyDw1Eligible =
                streamRecompute ||
                (!lowFanInCorr &&
                 ((Dw2Jobs() <= 256U || hotExpert_ != UINT32_MAX || sharedCount <= 1U) &&
                  Dw2Jobs() <= 512U));
            if (readyGrad_ && earlyDw1Eligible) {
                for (uint32_t g = 0U; g < a.experts; ++g) {
                    if ((g >= a.experts / 2U || gradientTiles_.SharedHome(g)) && Rows(g) &&
                        !(earlyDw1Done_ & (1U << g))) {
                        RunExpertDw1(g);
                    }
                }
            }
        }
        if (streamRecompute) {
            retirePendingDb();
            RecomputeGateUpExpert<Col>(*cubeGemm, e, visit, replayBeforeDispatch, recomputePhase);
        }
        const uint64_t stride = uint64_t(a.ffn) * a.hidden;
        const auto params = MakeReceivedParams(Addr(DqData(e)), Addr(DgradExpert(e, 2, a.w2b, stride)), Addr(DqScale(e)),
                                       Addr(DgradExpert(e, 3, a.s2b, stride / 32)),
                                       Addr(a.db + uint64_t(Begin(e)) * a.ffn * 2), m, a.ffn, a.hidden, a.dyRowBytes);
        if (UsesWaveBackwardParams(a)) {
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const uint32_t cols = (a.ffn + 255) / 256;
            const uint32_t start = uint64_t(precedingTiles) * cols % workers;
            const bool replicaWeights = replica_.IsReplicaSlot(e);
            plan.ForEachDhpRowWithNext(
                GetBlockIdx(), cols, start,
                [&](uint32_t row, uint32_t rows, uint32_t firstCol, uint32_t, bool hasNext, uint32_t nextRow,
                    uint32_t nextCol) __aicore__ {
                    if (timer_) timer_->SetWave(plan.WaveId(row));
                    if (!replicaWeights && !readyGrad_)
                        cubeGemm->PrefetchNext(params, 0, row / plan.tileM, firstCol, false, true);
                    const bool dyReady =
                        ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                            FlagAddress(DISPATCH_ROW_READY, e, row / WavePlan::tileM))) >= static_cast<int32_t>(rows);
                    if (dyReady) {
                        DataSyncBarrier<MemDsbT::ALL>();
                    } else {
                        if (hasPendingDb) retirePendingDb();
                        WaitDhpInput(visit, row, rows);
                    }
                    if (!replicaWeights && readyGrad_)
                        cubeGemm->PrefetchNext(params, 0, row / plan.tileM, firstCol, false, true);
                    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DHP, e, row, rows,
                                                        firstCol * 256);
                    for (uint32_t n = firstCol; n < cols; n += workers) {
                        if (replicaWeights) {
                            replica_.Wait(1, e, n + 1);
                        }
                        cubeGemm->Run(params, 0, row / plan.tileM, n, 0xffffffffU, false, false, true);
                        if (!replicaWeights && n + workers < cols) {
                            cubeGemm->PrefetchNext(params, 0, row / plan.tileM, n + workers, false, true, true);
                        } else if (!replicaWeights && hasNext) {
                            const uint32_t nextRows = m - nextRow < plan.tileM ? m - nextRow : plan.tileM;
                            const bool nextReady =
                                ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                                    FlagAddress(DISPATCH_ROW_READY, e, nextRow / WavePlan::tileM))) >=
                                static_cast<int32_t>(nextRows);
                            if (nextReady) DataSyncBarrier<MemDsbT::ALL>();
                            // A missing row can cause WaitDhpInput to switch
                            // projections. Leave no speculative B slot live.
                            if (nextReady || !readyGrad_)
                                cubeGemm->PrefetchNext(params, 0, nextRow / plan.tileM, nextCol, false, true, nextReady);
                        }
                        retirePendingDb();
                        dbFixSlot ^= 1U;
                        SetFlag<HardEvent::FIX_S>(dbFixSlot ? EVENT_ID7 : EVENT_ID6);
                        pendingDbExpert = e;
                        hasPendingDb = true;
                    }
                });
            // Retire any pending DB_SEQUENCE before crossing an expert boundary so
            // no prior-expert publication can remain deferred across LoadWavePlan
            // or zero-tile experts.
            retirePendingDb();
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else {
            retirePendingDb();
            uint32_t sequence = 0;
            {
                MegaMoeTrainTimerPassiveScope wait(timer_, MegaMoeTrainTimer::AIC_BW_DHP_WAIT, e, 0, m);
                WaitWorkers(DISPATCH_EXPERT_DONE, e, workers);
            }
            Scheduler scheduler(params.problemShape, Catlass::MatrixCoord{256U, 256U});
            const uint32_t jobs = scheduler.GetCoreLoops();
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DHP, e, 0,
                                                GetBlockIdx() < jobs ? m : 0);
            for (uint32_t job = GetBlockIdx(); job < jobs; job += workers) {
                if (a.balanceMap) replica_.Wait(1, e, scheduler.GetBlockCoord(job).n() + 1);
                cubeGemm->Run(params, job);
                PublishFlag(DB_SEQUENCE, e, GetBlockIdx(), ++sequence);
            }
        }
    }
    retirePendingDb();
}

__aicore__ inline void FusedTrain::PublishDzFeature(uint32_t e, uint32_t row, uint32_t rows, uint32_t col)
{
    // Word 3 counts valid rows across all dGate+dUp feature pairs.
    // Words 0..2 still belong to incoming dY and outgoing dX.
    auto* ready = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, row / kEarlyDxRow));
    DataSyncBarrier<MemDsbT::ALL>();
    AscendC::AtomicAdd(ready + kEarlyDxDzWord, static_cast<int32_t>(rows));
    DataSyncBarrier<MemDsbT::ALL>();
}

__aicore__ inline void FusedTrain::ConsumeGradientTile(uint32_t e, uint32_t row, uint32_t rows, uint32_t col,
                                                       uint32_t columns, bool publishEarlyDx)
{
    if (!rows) return;
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_SWIGLU_GRAD, e, row, rows, col, 128);
    GradientTile(e, row, col, rows, columns, publishEarlyDx);
    // Both token planes (and any padded K tail) must be in GM for dW1.
    SyncFunc<HardEvent::MTE3_S>();
    if (DzStripes()) {
        DataSyncBarrier<MemDsbT::ALL>();
        AscendC::AtomicAdd(DzStripeReady(e, col / 256), static_cast<int32_t>(rows));
        DataSyncBarrier<MemDsbT::ALL>();
    }
    if (publishEarlyDx && !readyGrad_) PublishDzFeature(e, row, rows, col);
}

// AIV0 only. Match MxReplica::Pull's byte partition and cache-line protocol.
// The remote address is translated once for this slot. No UB state is live
// across a call: the next GradientTile may immediately reuse UB[0,32768).
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::PullW1Chunk(uint32_t e, uint32_t stripes)
{
    if (w1Row_ >= a.hidden) return;
    const uint32_t depth = 2U * a.ffn;
    const uint64_t plane = uint64_t(a.hidden) * depth;
    const uint32_t worker = VCore() / 2U;
    if (!w1Row_) {
        const int32_t expert = I32(a.balanceMap, uint64_t(a.rank) * a.experts + e);
        if (expert < 0) {
            w1Row_ = a.hidden;
            return;
        }
        w1Source_ = replica_.WeightSource(0, uint32_t(expert), plane, uint32_t(expert) / (a.experts / 2U));
    }
    const uint64_t dest = uint64_t(replica_.WeightSlot(e)) * plane;
    PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < stripes && w1Row_ < a.hidden; ++i, w1Row_ += 256U) {
        MegaMoeTrainTimerPassiveScope copy(timer_, MegaMoeTrainTimer::AIV_REPLICA_W1, e, w1Row_, 256,
                                          0, 256, 256, depth, depth, 0x4278);
        const uint64_t off = uint64_t(w1Row_) * depth;
        if (UsesAlignedFullDxReplay() && depth % 256U == 0U && GetBlockNum() == 32U) {
            replica_.MoveMxStripe(Addr(a.w1b + dest + off), Addr(a.s1b + (dest + off) / 32U),
                                  w1Source_.data + off, w1Source_.scale + off / 32U, worker, depth);
        } else {
            replica_.Move(Addr(a.w1b + dest + off), w1Source_.data + off,
                          256U * depth, 0, worker, GetBlockNum(), false, 16384U);
            replica_.Move(Addr(a.s1b + (dest + off) / 32U), w1Source_.scale + off / 32U,
                          8U * depth, 0, worker, GetBlockNum(), false, 16384U);
        }
        SyncFunc<HardEvent::MTE3_S>();
        DataSyncBarrier<MemDsbT::ALL>();
        WriteGmByPassDCache(replica_.Line(0, e, worker), int32_t(w1Row_ / 256U + 1U));
        DataSyncBarrier<MemDsbT::ALL>();
    }
}

static constexpr uint32_t kTwoLevelMaxSibs = 8U;
static constexpr uint32_t kTwoLevelMaxCap = 8U;

struct TwoLevelWeightGroup {
    uint32_t repRank = 0U;
    uint32_t repSlot = 0U;
    uint32_t myIdx = 0U;
    uint32_t sibCount = 0U;
};

__aicore__ inline uint64_t TwoLevelW2StageBytes(const TrainParams& a)
{
    const uint64_t planeW2 = uint64_t(a.ffn) * a.hidden;
    return (planeW2 + planeW2 / 32ULL + 255ULL) & ~255ULL;
}

__aicore__ inline __gm__ uint64_t* TwoLevelFlagBase(
    const MegaMoeBalance::GradientTiles& gt, uint32_t repRank, uint32_t repSlot)
{
    const auto layout = MegaMoeBalance::WindowLayout::W8A8(
        gt.world, gt.hidden, gt.ffn, gt.home, gt.slots - gt.home);
    const uint64_t slotOff = uint64_t(repSlot - gt.home) * 2ULL * MegaMoeBalance::kMaxVectorCores * 64ULL;
    return reinterpret_cast<__gm__ uint64_t*>(gt.regions[repRank] + layout.inboxReadyOffset + slotOff);
}

__aicore__ inline __gm__ uint64_t* TwoLevelW2ReadyFlag(const MegaMoeBalance::GradientTiles& gt,
                                                       uint32_t repRank, uint32_t repSlot, uint32_t w)
{
    return TwoLevelFlagBase(gt, repRank, repSlot) + (16U + w) * MegaMoeBalance::kEpochLineWords;
}

__aicore__ inline __gm__ uint64_t* TwoLevelW1ReadyFlag(const MegaMoeBalance::GradientTiles& gt,
                                                       uint32_t repRank, uint32_t repSlot, uint32_t w)
{
    return TwoLevelFlagBase(gt, repRank, repSlot) + (32U + w) * MegaMoeBalance::kEpochLineWords;
}

__aicore__ inline __gm__ uint64_t* TwoLevelSibDoneFlag(const MegaMoeBalance::GradientTiles& gt,
                                                       uint32_t repRank, uint32_t repSlot, uint32_t sibIdx)
{
    return TwoLevelFlagBase(gt, repRank, repSlot) + sibIdx * MegaMoeBalance::kEpochLineWords;
}

__aicore__ inline __gm__ uint64_t* TwoLevelActiveFlag(const MegaMoeBalance::GradientTiles& gt,
                                                      uint32_t repRank, uint32_t repSlot)
{
    return TwoLevelFlagBase(gt, repRank, repSlot) + 48U * MegaMoeBalance::kEpochLineWords;
}

__aicore__ inline bool TwoLevelWeightsGlobalEligible(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    const MegaMoeBalance::GradientTiles& gt, bool splitReplicaWeights, bool replayByExpert,
    bool readyGrad)
{
#if defined(DEEPEP_MEGAMOE_UDMA)
    if (!readyGrad || !FitsReadyQueue(GetBlockNum(), a.experts, a.hidden, a.ffn)) {
        return false;
    }
    if (!(a.ranksPerNode > 1U && a.world > a.ranksPerNode && gt.fp32 && gt.packedPartials &&
          gt.tileCount[0] >= 64U && a.balanceMap && gt.regions[a.rank] != nullptr &&
          replica.desc && !replica.OwnerPush() && replica.desc[MegaMoeBalance::kStagedUdmaPull])) {
        return false;
    }
    if (!splitReplicaWeights || !(MegaMoeFlexTrain::kOnly || a.shared.f != 0U || replayByExpert) ||
        !(a.udmaStages & MegaMoeTransport::BackwardDispatch) ||
        !(a.backwardTransportFlags & kOwnerDwGet) ||
        (a.backwardTransportFlags & kReplicaW1Mte) ||
        a.world > 128U || (a.hidden % 256U) != 0U || (a.ffn % 256U) != 0U ||
        a.hidden < 256U || a.ffn < 256U) {
        return false;
    }
    const uint32_t homeS = static_cast<uint32_t>(replica.desc[MegaMoeBalance::kHomeExperts]);
    const uint32_t physS = static_cast<uint32_t>(replica.desc[MegaMoeBalance::kPhysicalExperts]);
    if (physS <= homeS || physS - homeS > 32U) return false;
    const uint32_t maxRowsS = a.hidden > a.ffn ? a.hidden : a.ffn;
    const uint32_t wqesPerSlotS = 2U * ((maxRowsS + 255U) / 256U);
    return 2ULL * uint64_t(physS - homeS) * wqesPerSlotS < shm::UDMA_SQ_BASKBLK_CNT / 4U;
#else
    (void)a;
    (void)replica;
    (void)gt;
    (void)splitReplicaWeights;
    (void)replayByExpert;
    (void)readyGrad;
    return false;
#endif
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline bool FindTwoLevelWeightGroup(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    const MegaMoeBalance::GradientTiles& gt, uint32_t slot, TwoLevelWeightGroup& out)
{
    using namespace MegaMoeBalance;
    if (!(a.ranksPerNode > 1U && a.world > a.ranksPerNode && gt.fp32 && gt.packedPartials &&
          gt.tileCount[0] >= 64U && a.balanceMap && gt.regions[a.rank] != nullptr &&
          replica.desc && !replica.OwnerPush() && replica.desc[kStagedUdmaPull])) {
        return false;
    }
    const uint32_t home = static_cast<uint32_t>(replica.desc[kHomeExperts]);
    const uint32_t slots = static_cast<uint32_t>(replica.desc[kPhysicalExperts]);
    if (slot < home || slot >= slots) return false;
    const int32_t expert = ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(a.balanceMap) +
                                              uint64_t(a.rank) * slots + slot);
    if (expert < 0) return false;
    const uint32_t owner = static_cast<uint32_t>(expert) / home;
    const uint32_t selfNode = a.rank / a.ranksPerNode;
    if (owner / a.ranksPerNode == selfNode) return false;
    const uint32_t nodeBegin = selfNode * a.ranksPerNode;
    const uint32_t nodeEnd = nodeBegin + a.ranksPerNode < a.world ? nodeBegin + a.ranksPerNode : a.world;
    uint32_t count = 0U;
    uint32_t repRank = 0U, repSlot = 0U, myIdx = 0U;
    for (uint32_t p = nodeBegin; p < nodeEnd; ++p) {
        for (uint32_t ps = home; ps < slots; ++ps) {
            if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(a.balanceMap) +
                                   uint64_t(p) * slots + ps) != expert) {
                continue;
            }
            if (count == 0U) {
                repRank = p;
                repSlot = ps;
            }
            if (p == a.rank && ps == slot) myIdx = count;
            ++count;
            if (count > kTwoLevelMaxSibs) return false;
        }
    }
    if (count < 4U) return false;
    out = {repRank, repSlot, myIdx, count};
    return true;
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline bool TwoLevelWeightSibsReady(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    const MegaMoeBalance::GradientTiles& gt, uint32_t slot)
{
    if (ReadGmByPassDCache(TwoLevelActiveFlag(gt, a.rank, slot)) != a.balanceEpoch) return true;
    TwoLevelWeightGroup grp{};
    if (!FindTwoLevelWeightGroup(a, replica, gt, slot, grp) || grp.myIdx != 0U) return true;
    for (uint32_t s = 0U; s < grp.sibCount; ++s) {
        if (ReadGmByPassDCache(TwoLevelSibDoneFlag(gt, a.rank, slot, s)) != a.balanceEpoch) return false;
    }
    return true;
}

__aicore__ inline void WaitTwoLevelWeightSibs(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    const MegaMoeBalance::GradientTiles& gt, uint32_t slot)
{
    if (ReadGmByPassDCache(TwoLevelActiveFlag(gt, a.rank, slot)) != a.balanceEpoch) return;
    TwoLevelWeightGroup grp{};
    if (!FindTwoLevelWeightGroup(a, replica, gt, slot, grp) || grp.myIdx != 0U) return;
    for (uint32_t s = 0U; s < grp.sibCount; ++s) {
        while (ReadGmByPassDCache(TwoLevelSibDoneFlag(gt, a.rank, slot, s)) != a.balanceEpoch) {
            const uint64_t t0 = GetSystemCycle();
            while (GetSystemCycle() - t0 < 64ULL) {}
        }
    }
    DataSyncBarrier<MemDsbT::ALL>();
}

#if defined(__DAV_C310_VEC__)
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void CopyTwoLevelWeightSlice(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    const MegaMoeBalance::GradientTiles& gt, uint32_t matrix, uint32_t slot,
    const TwoLevelWeightGroup& grp, uint32_t worker, uint32_t workers)
{
    const uint32_t depth = matrix ? a.hidden : 2U * a.ffn;
    const uint32_t rows = matrix ? a.ffn : a.hidden;
    const uint64_t plane = uint64_t(rows) * depth;
    const uint64_t stageOff = matrix ? 0ULL : TwoLevelW2StageBytes(a);
    GM_ADDR srcBase = gt.Partial(grp.repRank, grp.repSlot, 0U) + stageOff;
    GM_ADDR dstBaseData = reinterpret_cast<GM_ADDR>(matrix ? a.w2b : a.w1b);
    GM_ADDR dstBaseScale = reinterpret_cast<GM_ADDR>(matrix ? a.s2b : a.s1b);
    const uint64_t dstOffset = uint64_t(slot - replica.weightSlotBase) * plane;
    constexpr bool localSource = false;  // UDMA GET into gt.Partial bypasses L2 cache.
    const int32_t readyStripes = static_cast<int32_t>(rows / 256U);
    constexpr uint32_t kScratch = 64U * 1024U;
    replica.Move(dstBaseData + dstOffset, srcBase, static_cast<uint32_t>(plane), 1024U,
                 worker, workers, localSource, kScratch);
    replica.Move(dstBaseScale + dstOffset / 32U, srcBase + plane, static_cast<uint32_t>(plane / 32U), 1024U,
                 worker, workers, localSource, kScratch);
    SyncFunc<HardEvent::MTE3_S>();
    DataSyncBarrier<MemDsbT::ALL>();
    for (uint32_t line = worker; line < GetBlockNum(); line += workers) {
        WriteGmByPassDCache(replica.Line(matrix, slot, line), readyStripes);
    }
    DataSyncBarrier<MemDsbT::ALL>();
}
#endif

#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void RetireTwoLevelWeightGet(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    const MegaMoeBalance::GradientTiles& gt, MegaMoeTrainTimerDevice* timer,
    uint32_t matrix, uint32_t repMask, uint32_t weightWorkers, uint32_t cap);

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FinishTwoLevelWeightCopy(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    const MegaMoeBalance::GradientTiles& gt, uint32_t matrix, uint32_t allMask,
    uint32_t cap, uint32_t worker, uint32_t workers);

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void RetireBackwardReplicaGetImpl(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    MegaMoeTrainTimerDevice* timer, uint32_t w1MteSlots,
    uint32_t matrix, uint32_t weightWorkers,
    uint64_t& peerMaskLo, uint64_t& peerMaskHi,
    bool chainW1, uint64_t& chainedW1Lo, uint64_t& chainedW1Hi,
    uint64_t& w1PeersLo, uint64_t& w1PeersHi,
    uint32_t skipSlotsMask);
#endif

__aicore__ inline uint32_t Aiv0OverlapReplayWorkers(
    const TrainParams& a, const MegaMoeBalance::GradientTiles& gt,
    bool replayByExpert, bool savedGateUp, bool peerReady, bool waveParams,
    bool replicaSched, bool dispatchBf16, bool usesUdma, uint32_t workers)
{
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    if (!replayByExpert || !savedGateUp || !peerReady || !waveParams || dispatchBf16 ||
        !usesUdma || !a.replaySourceX || a.experts == 0U || workers == 0U) {
        return 0U;
    }
    if (replicaSched &&
        (!(a.backwardTransportFlags & kReplicaW1Mte) || (a.backwardTransportFlags & kOwnerDwGet))) {
        return 0U;
    }
    if (a.balanceMap && gt.sharedHomes.Any()) return 0U;
    if (!(a.udmaStages & MegaMoeTransport::BackwardRedispatch)) return 0U;
    const uint32_t totalQps = aclshmemi_udma_qp_info_fetch()->qp_num;
    if (totalQps <= workers) return 0U;
    const uint32_t avail = totalQps - workers;
    return avail < workers ? avail : workers;
#else
    (void)a;
    (void)gt;
    (void)replayByExpert;
    (void)savedGateUp;
    (void)peerReady;
    (void)waveParams;
    (void)replicaSched;
    (void)dispatchBf16;
    (void)usesUdma;
    (void)workers;
    return 0U;
#endif
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::ConsumeGradientTiles(uint32_t& combineExpert, uint32_t& combineSequence,
                                                        bool replayPerExpert, MegaMoeBalance::GradientTiles::OwnerDrain* earlyDrain,
                                                        bool ownerDp, MegaMoeBalance::PreReducePlan* preReduce,
                                                        MegaMoeBalance::TsRsgPlan* tsRsg)
{
    static_assert(WavePlan::tileM == kEarlyDxRow);
    const bool prepareDyOnReplayLane = UsesReplicaSchedule() && (!UsesWholeDxRows() || UsesBackwardUdma());
    const bool retireEmptyWithoutWait = replayPerExpert && prepareDyOnReplayLane && a.balanceMap && a.flexbalFastPath &&
                                        (a.shared.f == 0U || a.shared.mxDy.data) && !DispatchBf16();
    const uint32_t worker = VCore() / 2, sub = VCore() % 2, workers = GetBlockNum();
    uint32_t precedingTiles = 0;
    ReplayWindow prefetched;
    const bool flexGrad = FlexPipeline(MegaMoeTransport::kFlexGrad) && replayPerExpert;
    const bool protectGet = flexGrad || FlexPipeline(MegaMoeTransport::kFlexDx);
    // Select from immutable rank metadata only. Both subblocks must agree
    // before any AIV0 can defer X or AIV1 can publish its WGRAD_READY.
    const uint32_t candidate = (a.backwardTransportFlags & kTailX) && readyGrad_ && flexGrad &&
                               prepareDyOnReplayLane && !a.tokenXProvided && hasCachedOffsets_
                                   ? OwnerGradTail::TailX(a.experts / 2U, cachedOffsets_, Total(), gradientTiles_.sharedHomes.bits[0])
                                   : UINT32_MAX;
    const uint32_t tailX = candidate != UINT32_MAX && UsesReplayRowReady(candidate) ? candidate : UINT32_MAX;
    // One deferred X expert on AIV0. Its replay counters and canonical
    // input rows remain valid until the rank fence. Never borrow an X
    // quantizer with missing groups in the middle of a dHp wait.
    uint32_t deferredX = UINT32_MAX;
    const auto xReady = [&](uint32_t expert) __aicore__ {
        const uint32_t rows = Rows(expert);
        const uint32_t step = 256U * ReplayRowsStrideFor(rows, VCores());
        for (uint32_t row = 0; row < rows; row += step) {
            auto* count = reinterpret_cast<__gm__ int32_t*>(ReplayRowsReadyAddress(expert, row / 256U));
            if (ReadGmByPassDCache(count) < int32_t(rows - row < step ? rows - row : step)) return false;
        }
        DataSyncBarrier<MemDsbT::ALL>();
        return true;
    };
    const bool aiv0OverlapReplay = Aiv0OverlapReplayWorkers(
        a, gradientTiles_, replayPerExpert, HasSavedGateUp(SaveMode()), PeerwiseSourceReady(),
        UsesWaveBackwardParams(a), UsesReplicaSchedule(), DispatchBf16(), UsesBackwardUdma(), workers) > 0U;
    const bool replayInConsume = replayPerExpert && HasSavedGateUp(SaveMode());
#ifdef DEEPEP_MEGAMOE_UDMA
    const bool primeExpert =
        sub && replayInConsume && !DispatchBf16() && (a.udmaStages & MegaMoeTransport::BackwardRedispatch);
#endif
    // In ownerDp mode only AIV0 may consume pages before the handoff.
    // Without it, the lane doing the terminal reduction also takes the pages.
    const uint32_t homes = a.experts / 2U;
    const bool pageDp = FlexPipeline(MegaMoeTransport::kFlexDp) &&
        replayPerExpert &&
        workers == FlexDpPages::workers && FitsDpPage(a.ffn, a.mapStride) &&
        !DispatchBf16() && AggregatesDzDone() &&
        (gradientTiles_.sharedHomes.Any() && !ownerDp ? OwnsDxCombine() : !OwnsDxCombine());
    if (pageDp) flexDpPages_.Init(Begin(a.experts / 2U));
    const bool handoffDp = ownerDp && (a.backwardTransportFlags & kDpHandoff);
    const uint32_t freeze = handoffDp && earlyDrain && hasCachedOffsets_
                                ? OwnerGradTail::Handoff(homes, cachedOffsets_) : UINT32_MAX;
    bool released = false;
    const auto releasePages = [&]() __aicore__ {
        // Every committed page retired both stores. Publish exactly once on
        // AIV0, without waiting for the sender or an outstanding owner SUM.
        PipeBarrier<PIPE_ALL>();
        DataSyncBarrier<MemDsbT::ALL>();
        PublishFlag(G2_SEQUENCE, 3, workers + worker, flexDpPages_.Release());
        released = true;
    };
    uint32_t gradFirstBegin = homes;
    uint64_t earlyDrainReadyMask_[2] = {0ULL, 0ULL};
    const auto tryStartEarlyDrain = [&]() __aicore__ {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (!earlyDrain || bwdW1Pending_ || twoLevelRepW1Pending_ || twoLevelSibW1Pending_ || earlyDrain->started) return;
        auto& live = *earlyDrain;
        bool published = gradientTiles_.Epoch() == a.balanceEpoch;
        if (published) {
            // Every peer writes epochOffset and Active() before MegaMoeSharedBF16::Fence()
            // and SourceFenceForSharedReplay()/RankFence(0) send signal[p] = a.generation.
            // Observing signal[p] == a.generation strictly proves publication without
            // issuing remote cross-node reads of regions[p] + epochOffset.
            for (uint32_t p = 0; p < a.world; ++p) {
                if (p == a.rank) continue;
                if (p < 128U && (earlyDrainReadyMask_[p >> 6U] & (1ULL << (p & 63U)))) continue;
                auto* signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(p) * 64));
                if (ReadGmByPassDCache(signal) != int32_t(a.generation)) {
                    published = false;
                    break;
                }
                if (p < 128U) earlyDrainReadyMask_[p >> 6U] |= (1ULL << (p & 63U));
            }
        }
        if (!published) return;
        DataSyncBarrier<MemDsbT::ALL>();
        gradientTiles_.StartDrain(live, worker, workers, Addr(a.dw1), Addr(a.dw2), true);
        if (a.backwardTransportFlags & kOwnerGetMask) {
            gradientTiles_.BindUdma(Addr(a.ownerDwScratch), worker, workers,
                                    MegaMoeBalance::GradientTiles::kOwnerWeightLanes, false,
                                    MegaMoeBalance::GradientTiles::kOwnerScratchTotalTiles);
        }
        if (ownerDp && (a.backwardTransportFlags & kGradFirst) && hasCachedOffsets_) {
            gradFirstBegin = OwnerGradTail::First(homes, cachedOffsets_, gradientTiles_.sharedHomes.bits[0],
                live.table.offsets[homes], (a.ffn + 255U) / 256U);
        }
#endif
    };
    const auto tryDpPage = [&](uint32_t current) __aicore__ {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (bwdW1Pending_ || twoLevelRepW1Pending_ || twoLevelSibW1Pending_) return;
#endif
        const uint32_t first = flexDpPages_.Candidate(Begin(a.experts / 2U), Total());
        if (first == UINT32_MAX) return;
        const uint32_t end = first + FlexDpPages::rows;
        const bool guestPage = first >= flexDpPages_.guestFirst;
        const bool tail = current == a.experts;
        if (!tail && !guestPage && current >= homes) return;
        const uint32_t stop = tail ? (guestPage ? a.experts : homes)
                                   : (guestPage && current < homes ? a.experts : current);
        if (end > Begin(stop)) return;
        // Check every intersected slot. Never wait for a producer here.
        // DZ_DONE follows all stores of the two FP32 product halves.
        for (uint32_t slot = guestPage ? homes : 0U; slot < stop && Begin(slot) < end; ++slot) {
            if (Begin(slot + 1U) <= first || !Rows(slot)) continue;
            auto* ready = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DZ_DONE, slot, 0));
            if (ReadGmByPassDCache(ready) < static_cast<int32_t>(VCores())) return;
        }
        if (timer_) timer_->SetWave(-1);
        // A ready SUM has priority. Only probe from a retired tile with
        // no live replay buffers. Limit the detour to one SUM or one page.
        if (ownerDp && !tail && earlyDrain && earlyDrain->pending) {
            PipeBarrier<PIPE_ALL>();
            if (gradientTiles_.DrainReady<true>(*earlyDrain, workers, false, timer_, nullptr, 1U)) return;
        }
        if (released) return;  // AIV0 can still drain SUM, but cannot append to the frozen prefix.
#ifdef DEEPEP_MEGAMOE_UDMA
        // A complete page may reuse both WQE scratch and event 3. Leave no
        // live PUT on this lane when switching from dX to the dP product banks.
        if (OwnsDxCombine()) RetireDxPut(DpPage);
#endif
        PipeBarrier<PIPE_ALL>();
        DataSyncBarrier<MemDsbT::ALL>();
        {
            MegaMoeTrainTimerPassiveScope dpPageTimer(timer_, MegaMoeTrainTimer::AIV_BW_DP_SEND,
                tail ? BackwardExpert(a.experts - 1U) : current,
                first + worker * DpUb::batch, FlexDpPages::rows / workers, UINT32_MAX,
                1U, 1U, 0U, 0U, 0x4403);
            ComputeFlexDp(worker, workers, nullptr, nullptr, first);
        }
        // ComputeFlexDp waits for both MTE3_S credits before returning.
        PipeBarrier<PIPE_ALL>();
        flexDpPages_.Commit(first);
    };
    const auto retireTwoLevelW1Get = [&]() __aicore__ {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (sub == 0U && twoLevelRepW1Pending_) {
            RetireTwoLevelWeightGet(a, replica_, gradientTiles_, timer_, 0U,
                                    twoLevelWeightRepMask_, bwdReplicaWeightWorkers_, twoLevelWeightCap_);
            twoLevelRepW1Pending_ = false;
        }
#endif
    };
    uint32_t twoLevelSibW1Mask = (twoLevelWeightsActive_ && twoLevelSibW1Pending_) ? twoLevelWeightAllMask_ : 0U;
    const auto finishTwoLevelW1Slot = [&](uint32_t slotBit) __aicore__ {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (sub != 0U) return;
        retireTwoLevelW1Get();
        if (!twoLevelWeightsActive_ || !twoLevelSibW1Pending_) return;
        const uint32_t todo = twoLevelSibW1Mask & slotBit;
        if (!todo) return;
        PipeBarrier<PIPE_ALL>();
        FinishTwoLevelWeightCopy(a, replica_, gradientTiles_, 0U,
                                 todo, twoLevelWeightCap_, worker, workers);
        twoLevelSibW1Mask &= ~todo;
        if (!twoLevelSibW1Mask) twoLevelSibW1Pending_ = false;
        PipeBarrier<PIPE_ALL>();
#else
        (void)slotBit;
#endif
    };
    const auto finishTwoLevelW1 = [&]() __aicore__ {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (sub != 0U) return;
        retireTwoLevelW1Get();
        if (twoLevelWeightsActive_ && twoLevelSibW1Pending_) {
            if (twoLevelSibW1Mask) {
                PipeBarrier<PIPE_ALL>();
                FinishTwoLevelWeightCopy(a, replica_, gradientTiles_, 0U,
                                         twoLevelSibW1Mask, twoLevelWeightCap_, worker, workers);
                twoLevelSibW1Mask = 0U;
                PipeBarrier<PIPE_ALL>();
            }
            twoLevelSibW1Pending_ = false;
        }
#endif
    };
    const auto retireBwdW1 = [&]() __aicore__ {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (sub == 0U && bwdW1Pending_) {
            RetireBackwardReplicaGetImpl(a, replica_, timer_, w1MteSlots_,
                                         0U, bwdReplicaWeightWorkers_, bwdW1PeersLo_, bwdW1PeersHi_,
                                         false, bwdW1PeersLo_, bwdW1PeersHi_, bwdW1PeersLo_, bwdW1PeersHi_,
                                         twoLevelWeightAllMask_);
            bwdW1Pending_ = false;
        }
#endif
    };
    const auto tryPreReduce = [&](uint32_t maxTiles) __aicore__ {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (!preReduce || sub != 0U) return;
        const bool w1Live = bwdW1Pending_ || twoLevelRepW1Pending_ || twoLevelSibW1Pending_;
        if (w1Live && preReduce->collected && preReduce->nextMatrix == 0U) return;
        if (!preReduce->collected) {
            const uint32_t rpn = gradientTiles_.preReduceNodeRanks;
            const uint32_t nodeBegin = (a.rank / rpn) * rpn;
            const uint32_t nodeEnd = nodeBegin + rpn < a.world ? nodeBegin + rpn : a.world;
            bool ready = gradientTiles_.Epoch() == a.balanceEpoch;
            for (uint32_t p = nodeBegin; ready && p < nodeEnd; ++p) {
                if (p == a.rank) continue;
                if (p < 128U && (earlyDrainReadyMask_[p >> 6U] & (1ULL << (p & 63U)))) continue;
                auto* signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(p) * 64));
                if (ReadGmByPassDCache(signal) != int32_t(a.generation)) ready = false;
                else if (p < 128U) earlyDrainReadyMask_[p >> 6U] |= (1ULL << (p & 63U));
            }
            if (!ready) return;
            DataSyncBarrier<MemDsbT::ALL>();
            gradientTiles_.CollectPreReduce(*preReduce);
        }
        if (preReduce->pending) {
            PipeBarrier<PIPE_ALL>();
            gradientTiles_.DrainPreReduce(*preReduce, worker, workers, /*wait=*/false, maxTiles,
                                          /*dw2Only=*/w1Live);
            PipeBarrier<PIPE_ALL>();
        }
#else
        (void)maxTiles;
#endif
    };
    const auto tryTsRsg = [&](uint32_t maxTiles) __aicore__ {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (!tsRsg || sub != 0U || bwdW1Pending_ || twoLevelRepW1Pending_ || twoLevelSibW1Pending_) return;
        if (earlyDrain && earlyDrain->issuedMask) return;
        if (!tsRsg->collected) {
            bool ready = gradientTiles_.Epoch() == a.balanceEpoch;
            for (uint32_t p = 0U; ready && p < a.world; ++p) {
                if (p == a.rank) continue;
                if (p < 128U && (earlyDrainReadyMask_[p >> 6U] & (1ULL << (p & 63U)))) continue;
                auto* signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(p) * 64));
                if (ReadGmByPassDCache(signal) != int32_t(a.generation)) ready = false;
                else if (p < 128U) earlyDrainReadyMask_[p >> 6U] |= (1ULL << (p & 63U));
            }
            if (!ready) return;
            DataSyncBarrier<MemDsbT::ALL>();
            gradientTiles_.CollectTsRsg(*tsRsg);
            if (!tsRsg->pending) gradientTiles_.CompleteTsRsgHandoff(*tsRsg);
        }
        if (tsRsg->pending) {
            if (a.backwardTransportFlags & kOwnerGetMask) {
                gradientTiles_.BindUdma(Addr(a.ownerDwScratch), worker, workers,
                                        MegaMoeBalance::GradientTiles::kOwnerWeightLanes, true,
                                        MegaMoeBalance::GradientTiles::kOwnerScratchTotalTiles);
            }
            PipeBarrier<PIPE_ALL>();
            gradientTiles_.DrainTsRsg(*tsRsg, worker, workers, /*wait=*/false, maxTiles);
            PipeBarrier<PIPE_ALL>();
        }
#else
        (void)maxTiles;
#endif
    };
    // If this rank has no non-empty replica slots (firstBackwardExpert_ == 0),
    // retire and copy W1_T immediately before processing home experts so siblings
    // on the same node never stall behind home-expert SwiGLU loops.
    if (sub == 0U && a.balanceMap && firstBackwardExpert_ < homes) {
        retireBwdW1();
        finishTwoLevelW1();
    }
    const bool hasReplicaPhase = (a.balanceMap && firstBackwardExpert_ >= homes && a.experts > homes);
    for (uint32_t visit = 0; visit < a.experts; ++visit) {
        const uint32_t e = BackwardExpert(visit);
        const uint32_t m = Rows(e);
        if (e == freeze) releasePages();
        if (retireEmptyWithoutWait && m == 0) {
            if (sub == 0U && visit == 0U) retireTwoLevelW1Get();
            {
                MegaMoeTrainTimerPassiveScope retire(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, 1,
                                                     UINT32_MAX, 0, 0, 0, 0, 0x2065);
                // An empty slot has no replay or gradient payload. Still
                // advance this lane's flags, including the terminal dP fence.
                PublishFlag(DZ_DONE, e, VCore(), 1);
                if (sub == 0) {
                    PublishFlag(WGRAD_READY, e, worker, 1);
                } else {
                    if (replayInConsume) PublishFlag(REPLAY_READY, 0, worker, visit + 1);
                    PublishFlag(D_WGRAD_READY, e, worker, 1);
                }
            }
            if (sub == 0U && replica_.IsReplicaSlot(e)) finishTwoLevelW1Slot(1U << (e - homes));
            if (sub == 0U && hasReplicaPhase && visit + 1U == a.experts - homes) {
                retireBwdW1();
                finishTwoLevelW1();
            }
            if (OwnsDxCombine() && !(protectGet && prefetched.pending))
                SendNextDx(combineExpert, combineSequence, false);
            continue;
        }
        uint32_t sequence = 0;
        const bool earlyDx = UsesEarlyGuestDx(e, m);
        const bool pullW1 = w1MteSlots_ && m && replica_.IsReplicaSlot(e) && (w1MteSlots_ & (1U << (e - homes)));
        if (pullW1) {
            w1Row_ = 0;
            PullW1Chunk(e, 2U);
        }
        bool preparedD = false;
        ReplayWindow window = prefetched;
        prefetched = {};
        const bool replayThisVisit = replayInConsume && !(aiv0OverlapReplay && visit == 0U);
#ifdef DEEPEP_MEGAMOE_UDMA
        const bool early = primeExpert && replayThisVisit && m;
#else
        constexpr bool early = false;
#endif
        const auto publishReplay = [&](uint32_t replayVisit, uint32_t expert, uint32_t rows) __aicore__ {
            // Row counters may be published immediately. REPLAY_READY is
            // monotone by visit, even across intervening empty guest slots.
            if (flexGrad && replayVisit != visit) return;
            MegaMoeTrainTimerPassiveScope ready(early ? timer_ : nullptr, MegaMoeTrainTimer::AIV_BW_DISPATCH, expert, 0, rows,
                                                UINT32_MAX, 256, 256, 0, 0, 0x2052);
            PublishFlag(REPLAY_READY, 0, worker, replayVisit + 1);
        };
#ifdef DEEPEP_MEGAMOE_UDMA
        const auto finishReplay = [&](uint32_t replayVisit, uint32_t expert, ReplayWindow& read) __aicore__ {
            {
                MegaMoeTrainTimerPassiveScope retire(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, expert, read.first,
                                                      read.end - read.first, UINT32_MAX, 256, 256, 0, 0, 0x2051,
                                                      read.source);
                aclshmemx_udma_qp_quiet(read.source, BackwardUdmaQueue());
            }
            read.pending = false;
            PublishReplayRows(expert, read.first, read.end - read.first);
            if (!read.more) publishReplay(replayVisit, expert, Rows(expert));
        };
        const auto finishWindow = [&]() __aicore__ {
            finishReplay(visit, e, window);
            // Preserve sends normally checked after each replay batch, once its GET no longer owns the QP.
            for (uint32_t i = 0; i < window.deferredDxChecks && combineExpert < visit; ++i) {
                if (!SendNextDx(combineExpert, combineSequence, false)) break;
            }
        };
        if (early && !window.started) {
            ReplaySourceRows<true>(worker, workers, e, true, visit, &combineExpert, &combineSequence, &window);
            if (!window.pending && !window.more) publishReplay(visit, e, m);
        } else if (flexGrad && window.started && !window.pending && !window.more) {
            publishReplay(visit, e, m);
        }
        uint32_t nextVisit = visit + 1U;
        if (flexGrad && (early || (aiv0OverlapReplay && primeExpert && visit == 0U))) {
            while (nextVisit < a.experts && !Rows(BackwardExpert(nextVisit))) ++nextVisit;
        }
#endif
        const auto consume = [&](uint32_t row, uint32_t extent, uint32_t col, uint32_t columns) __aicore__ {
#ifdef DEEPEP_MEGAMOE_UDMA
            const bool overlapNext = prefetched.pending;
            if (window.pending && ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                                      FlagAddress(DB_SEQUENCE, e, worker))) < static_cast<int32_t>(sequence + 1))
                finishWindow();
#endif
            // Only enter from a retired vector tile. AIV1 can transpose
            // immutable dY before the final dZ when the Cube has a separate
            // DZ_DONE dependency. AIV0 may use the same gap for a ready X.
            auto* db = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DB_SEQUENCE, e, worker));
            ++sequence;
            // dHp depends on W2.T only. While waiting for the next FIX,
            // advance W1.T without holding any gradient or replay UB credits.
            while (pullW1 && w1Row_ < a.hidden && ReadGmByPassDCache(db) < static_cast<int32_t>(sequence))
                PullW1Chunk(e, 1U);
            if (flexGrad && !window.pending && !prefetched.pending &&
                ReadGmByPassDCache(db) < static_cast<int32_t>(sequence)) {
                if (!sub && twoLevelRepW1Pending_ && visit == 0U && replica_.IsReplicaSlot(e)) {
                    retireTwoLevelW1Get();
                }
                if (!sub && deferredX != UINT32_MAX && xReady(deferredX)) {
                    PipeBarrier<PIPE_ALL>();
                    PrepareXExpert(deferredX, false);
                    deferredX = UINT32_MAX;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                } else if (!sub && preReduce &&
                           (!preReduce->collected ||
                            (preReduce->pending &&
                             (preReduce->nextMatrix == 1U ||
                              (!bwdW1Pending_ && !twoLevelRepW1Pending_ && !twoLevelSibW1Pending_))))) {
                    tryPreReduce(2U);
                    if (!bwdW1Pending_ && !twoLevelRepW1Pending_ && !twoLevelSibW1Pending_ && e < homes) {
                        if (tsRsg && (!tsRsg->collected || tsRsg->pending)) tryTsRsg(2U);
                        if (earlyDrain && !gradientTiles_.SharedHome(e) &&
                            !OwnerGradTail::Protect(homes, e, gradFirstBegin)) {
                            tryStartEarlyDrain();
                            if (earlyDrain->started && earlyDrain->pending) {
                                while (earlyDrain->pending && ReadGmByPassDCache(db) < static_cast<int32_t>(sequence)) {
                                    PipeBarrier<PIPE_ALL>();
                                    if (!gradientTiles_.DrainReady<true>(*earlyDrain, workers, false, timer_, nullptr,
                                                                         2U))
                                        break;
                                }
                                PipeBarrier<PIPE_ALL>();
                            }
                        }
                    }
                } else if (!sub && ((tsRsg && (!tsRsg->collected || tsRsg->pending)) || earlyDrain) &&
                           !bwdW1Pending_ && !twoLevelRepW1Pending_ && !twoLevelSibW1Pending_ && e < homes) {
                    if (tsRsg && (!tsRsg->collected || tsRsg->pending)) tryTsRsg(2U);
                    if (earlyDrain && !gradientTiles_.SharedHome(e) &&
                        !OwnerGradTail::Protect(homes, e, gradFirstBegin)) {
                        tryStartEarlyDrain();
                        if (earlyDrain->started && earlyDrain->pending) {
                            while (earlyDrain->pending && ReadGmByPassDCache(db) < static_cast<int32_t>(sequence)) {
                                PipeBarrier<PIPE_ALL>();
                                if (!gradientTiles_.DrainReady<true>(*earlyDrain, workers, false, timer_, nullptr, 2U))
                                    break;
                            }
                            PipeBarrier<PIPE_ALL>();
                        }
                    }
#endif
                } else if (sub && !preparedD && prepareDyOnReplayLane && Dw2DzInputs(e).count) {
                    bool dyReady = true;
                    for (uint32_t r = 0; r < m; r += 256U) {
                        auto* ready = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, r / 256U));
                        if (ReadGmByPassDCache(ready) < int32_t(m - r < 256U ? m - r : 256U)) {
                            dyReady = false;
                            break;
                        }
                    }
                    if (dyReady) {
                        PipeBarrier<PIPE_ALL>();
                        // rowsReady skips the per-group waits, so acquire the observed dY rows here.
                        DataSyncBarrier<MemDsbT::ALL>();
                        PrepareDExpert(e, true);
                        preparedD = true;
                    }
                }
            }
            {
                WaitFlagValue(DB_SEQUENCE, e, worker, sequence);
                SyncFunc<HardEvent::S_MTE2>();
            }
            const uint32_t remaining = extent > sub * 128 ? extent - sub * 128 : 0;
            ConsumeGradientTile(e, row + sub * 128, remaining < 128 ? remaining : 128, col, columns,
                                earlyDx && SafeEarlyDx(e, m, row / kEarlyDxRow));
            if (pullW1 && w1Row_ < a.hidden) PullW1Chunk(e, 2U);
#ifdef DEEPEP_MEGAMOE_UDMA
            if (window.pending) finishWindow();
            // Follow the visit order while addressing each expert's canonical GM rows.
            if (nextVisit < a.experts) {
                const uint32_t nextExpert = BackwardExpert(nextVisit);
                if (overlapNext) finishReplay(nextVisit, nextExpert, prefetched);
                if ((early || (aiv0OverlapReplay && primeExpert && visit == 0U)) &&
                    !window.more && !prefetched.started && PeerwiseSourceReady() && Rows(nextExpert)) {
                    prefetched.started = true;
                    ReplaySourceRows<true>(worker, workers, nextExpert, true, nextVisit, nullptr, nullptr, &prefetched);
                    if (!prefetched.pending && !prefetched.more) publishReplay(nextVisit, nextExpert, Rows(nextExpert));
                }
            }
#endif
        };
        if (UsesWaveBackwardParams(a) && m) {
            if (FlexRecomputeParams(a)) {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                if (!sub && earlyDrain && !bwdW1Pending_ && !twoLevelRepW1Pending_ && !twoLevelSibW1Pending_ && e < homes && !gradientTiles_.SharedHome(e)) {
                    tryStartEarlyDrain();
                    for (;;) {
                        bool g1Ready = true;
                        for (uint32_t w = 0; w < workers; ++w) {
                            if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(G1_SEQUENCE, e, w))) <
                                1) {
                                g1Ready = false;
                                break;
                            }
                        }
                        if (g1Ready) break;
                        if (preReduce && (!preReduce->collected || preReduce->pending) &&
                            !bwdW1Pending_ && !twoLevelRepW1Pending_ && !twoLevelSibW1Pending_) {
                            tryPreReduce(2U);
                        }
                        if (tsRsg && (!tsRsg->collected || tsRsg->pending) &&
                            !bwdW1Pending_ && !twoLevelRepW1Pending_ && !twoLevelSibW1Pending_) {
                            tryTsRsg(2U);
                        }
                        if (earlyDrain->started && earlyDrain->pending) {
                            PipeBarrier<PIPE_ALL>();
                            if (gradientTiles_.DrainReady<true>(*earlyDrain, workers, false, timer_, nullptr, 4U))
                                continue;
                        }
                        const uint64_t begin = GetSystemCycle();
                        while (GetSystemCycle() - begin < 64) {}
                    }
                    PipeBarrier<PIPE_ALL>();
                    DataSyncBarrier<MemDsbT::ALL>();
                } else
#endif
                {
                    WaitWorkers(G1_SEQUENCE, e, workers, 1);
                }
            }
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const uint32_t cols = (a.ffn + 255) / 256;
            plan.ForEachDhpRow(worker, cols, uint64_t(precedingTiles) * cols % workers,
                               [&](uint32_t row, uint32_t extent, uint32_t firstCol, uint32_t) __aicore__ {
                                   if (timer_) timer_->SetWave(plan.WaveId(row));
                                   for (uint32_t n = firstCol; n < cols; n += workers) {
                                       const uint32_t width = a.ffn - n * 256;
                                       consume(row, extent, n * 256, width < 256 ? width : 256);
                                   }
                                   bool issuedDx = false;
                                   if (sub && combineExpert < visit && OwnsDxCombine() &&
                                       !(protectGet && prefetched.pending)) {
                                       if (timer_) timer_->SetWave(-1);
                                       issuedDx = SendNextDxRowGroup(combineExpert, combineSequence, false);
                                   }
                                   // Only switch after GradientTile and its replay bookkeeping
                                   // have returned. Never interpose inside a quantizer or a GET.
                                   if (pageDp && !issuedDx && !window.pending && !prefetched.pending &&
                                       !OwnerGradTail::Protect(homes, e, gradFirstBegin))
                                       tryDpPage(e);
                               });
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else if (m) {
            Scheduler scheduler(Catlass::GemmCoord{m, a.ffn, a.hidden}, Catlass::MatrixCoord{256U, 256U});
            for (uint32_t job = worker; job < scheduler.GetCoreLoops(); job += workers) {
                const auto c = scheduler.GetBlockCoord(job), shape = scheduler.GetActualBlockShape(c);
                consume(c.m() * 256, shape.m(), c.n() * 256, shape.n());
            }
        }
        // Also runs on workers with no gradient tile, including short tails.
        // Never make the last W1 stripe depend on a later slot's dX.
        if (pullW1 && w1Row_ < a.hidden) PullW1Chunk(e, a.hidden / 256U);
        PublishFlag(DZ_DONE, e, VCore(), 1);
        // SwiGLUGrad reads the saved activation and p. Only token-axis X
        // quantization needs the incoming BF16 rows from every replay producer.
        if (sub && replayThisVisit) {
#ifdef DEEPEP_MEGAMOE_UDMA
            if (window.pending) finishWindow();  // No gradient tile on this lane.
#endif
            if (m && (!early || window.more)) {
                MegaMoeTrainTimerPassiveScope replay(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, m,
                                                     UINT32_MAX, 256, 256, 0, 0, 0x2000);
                ReplaySourceRows(worker, workers, e, true, visit, &combineExpert, &combineSequence,
                                 early ? &window : nullptr);
            }
            if (!early || window.more) publishReplay(visit, e, m);
        } else if (sub && replayInConsume && !replayThisVisit) {
            publishReplay(visit, e, m);
        }
        // The replay lane may have prepared dY during a dHp wait. Otherwise
        // only the designated lane publishes D_WGRAD_READY for this worker.
        const bool dyOnSender = !replayPerExpert || prepareDyOnReplayLane;
        if ((sub != 0) == dyOnSender && !preparedD) PrepareDExpert(e);
        if (sub == 0) {
            if (replayPerExpert && !UsesReplayRowReady(e)) WaitWorkers(REPLAY_READY, 0, workers, visit + 1);
            if (deferredX != UINT32_MAX) {
                PrepareXExpert(deferredX, false);
                deferredX = UINT32_MAX;
            }
            if (e != tailX) {
                if (flexGrad && m && !a.tokenXProvided && UsesReplayRowReady(e) && !xReady(e))
                    deferredX = e;
                else
                    PrepareXExpert(e, false);
            }
            // Retire W1_T GET / copy ONLY after DZ_DONE and WGRAD_READY are published
            // so sibling dW2/dW1 never stalls behind another rank's SwiGLU/DB work.
            if (visit == 0U) retireTwoLevelW1Get();
            if (replica_.IsReplicaSlot(e)) retireBwdW1();
            if (replica_.IsReplicaSlot(e)) finishTwoLevelW1Slot(1U << (e - homes));
            if (hasReplicaPhase && visit + 1U == a.experts - homes) {
                retireBwdW1();
                finishTwoLevelW1();
            }
        }
        // Gradient and quantizer UB lifetimes have ended. An unstarted
        // deferred X still has no WGRAD_READY, so its local dW cannot be read.
        // AIV1 retains the replay GET and dX QP. Never enter from inside a
        // requantization ping-pong, a weight pull, or a shared UB lifetime.
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (!sub && preReduce &&
            (!preReduce->collected ||
             (preReduce->pending &&
              (preReduce->nextMatrix == 1U ||
               (!bwdW1Pending_ && !twoLevelRepW1Pending_ && !twoLevelSibW1Pending_))))) {
            tryPreReduce(2U);
        }
        if (!sub && tsRsg && (!tsRsg->collected || tsRsg->pending) &&
            !bwdW1Pending_ && !twoLevelRepW1Pending_ && !twoLevelSibW1Pending_ && e < homes) {
            tryTsRsg(2U);
        }
        if (earlyDrain && !bwdW1Pending_ && !twoLevelRepW1Pending_ && !twoLevelSibW1Pending_ && m && e < a.experts / 2 &&
            (ownerDp || Begin(e + 1) < Begin(a.experts / 2))) {
            auto& live = *earlyDrain;
            tryStartEarlyDrain();
            if (live.pending && !OwnerGradTail::Protect(homes, e, gradFirstBegin)) {
                uint32_t budget = !gradientTiles_.SharedHome(e) ? 4U : (live.pending > 1U ? 2U : 1U);
                if (released && e == freeze && (a.backwardTransportFlags & kGradFirst)) {
                    // The dP cursor is frozen. At most one occupied home follows
                    // this boundary, even when the physical tail has holes.
                    const uint32_t shared = gradientTiles_.sharedHomes.bits[0];
                    const uint32_t rows = cachedOffsets_[homes] - cachedOffsets_[e + 1U];
                    if (OwnerGradTail::ProtectLast(shared, rows, (a.ffn + 255U) / 256U, workers)) {
                        // One nonblocking SUM here. Publish the last dZ and X
                        // before resuming the same queues in the regular drain.
                        budget = 1U;
                        gradFirstBegin = e + 1U;
                    }
                }
                PipeBarrier<PIPE_ALL>();
                gradientTiles_.DrainReady<true>(live, workers, false, timer_, nullptr, budget);
                PipeBarrier<PIPE_ALL>();
            }
        }
#endif
        // Try one ready unit between experts; the blocking tail resumes at the same cursor.
        if (OwnsDxCombine() && !(protectGet && prefetched.pending))
            SendNextDx(combineExpert, combineSequence, false);
    }
    if (deferredX != UINT32_MAX) PrepareXExpert(deferredX, false);
    if (tailX != UINT32_MAX && sub == 1U) {
        // Every local GET has retired and this lane has published all replay,
        // dY and dZ producers. Other lanes can finish without X: dW1 probes
        // are nonblocking until all DB_SEQUENCE publications have retired.
        // Quiet every live PUT before the quantizer reuses WQE scratch.
#ifdef DEEPEP_MEGAMOE_UDMA
        RetireDxPut();
#endif
        PipeBarrier<PIPE_ALL>();
        DataSyncBarrier<MemDsbT::ALL>();
        // Keep the same worker, replay group waits, token pitch and MTE3
        // release. X has private GM planes, separate from packedY and dP.
        PrepareXExpert(tailX, false);
        PipeBarrier<PIPE_ALL>();
    }
    if (ownerDp && earlyDrain && !released) {
        // AIV0 already published all its producer flags. Even when a heavy
        // tail deferred both detours, the SUM cursor and dP page prefix
        // still describe exactly the retired work. AIV0 may service
        // ready SUM tiles and whole dP pages until its partner needs the
        // remaining rows. A blocked SUM never stalls the return fence.
        auto* request = reinterpret_cast<__gm__ int32_t*>(FlagAddress(G2_SEQUENCE, 2, workers + worker));
        while (!handoffDp && earlyDrain->started && flexDpPages_.Candidate(Begin(a.experts / 2U), Total()) != UINT32_MAX &&
               !ReadGmByPassDCache(request)) {
            if (earlyDrain->pending &&
                gradientTiles_.DrainReady<true>(*earlyDrain, workers, false, timer_, nullptr, 1U, false)) continue;
            tryDpPage(a.experts);
        }
        releasePages();  // Also releases an all-empty home range without a request.
    }
    if (handoffDp && OwnsDxCombine()) {
        // This AIV1 has already delivered all replay, dY and gradient flags.
        // AIV0 publishes unconditionally, so it never waits for this acquire.
        while (SendNextDxRowGroup(combineExpert, combineSequence, false)) {}
        const uint32_t line = workers + worker;
        WaitFlagValue(G2_SEQUENCE, 3, line, 1U);
        auto* prefix = reinterpret_cast<__gm__ int32_t*>(FlagAddress(G2_SEQUENCE, 3, line));
        flexDpPages_.Resume(Begin(a.experts / 2U), Total(), uint32_t(ReadGmByPassDCache(prefix)));
        DataSyncBarrier<MemDsbT::ALL>();
        auto* finalDz = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DZ_DONE, BackwardExpert(a.experts - 1U), 0));
        uint32_t retries = 512U;
        while (ReadGmByPassDCache(finalDz) < static_cast<int32_t>(VCores())) {
            if (SendNextDxRowGroup(combineExpert, combineSequence, false)) continue;
            const uint32_t before = flexDpPages_.Release();
            // The normal page probe checks every intersected expert's DZ_DONE,
            // retires all PUTs and advances only a fully stored 1024-row page.
            tryDpPage(a.experts);
            if (before == flexDpPages_.Release()) {
                // A penultimate expert may become ready before the full fence.
                // A miss takes no dP credits or QP slots. Back off, then give
                // dX first refusal again. Bound retries across the whole tail.
                if (!retries || flexDpPages_.Candidate(Begin(a.experts / 2U), Total()) == UINT32_MAX) break;
                --retries;
                const uint64_t start = GetSystemCycle();
                while (GetSystemCycle() - start < 512U) {}
            }
        }
        if (gradientTiles_.balanceOwner) {
            // Slot 2 is free in this mode. Seal the extended prefix BEFORE
            // slot 5 can delegate a suffix, including any guest page skips.
            DataSyncBarrier<MemDsbT::ALL>();
            PublishFlag(G2_SEQUENCE, OwnerDpTail::PrefixSlot(true), line, flexDpPages_.Release());
        }
    }
}

__aicore__ inline void FusedTrain::PrepareDPrefix()
{
    // AIV0 checks its paired Cube after each short batch. Stop at the first dHp tile.
    // Never block on a dY row or steal cycles from a lane without E0 work.
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    if (!a.experts || worker >= ((Rows(0) + 255U) / 256U) * ((a.ffn + 255U) / 256U)) return;
    auto* dhp = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DB_SEQUENCE, 0, worker));
    constexpr uint32_t batch = 4U;
    const uint32_t bands = (a.hidden + 127U) / 128U;
    for (uint32_t e = 0; e < kPrefixExperts && e < a.experts; ++e) {
        if (e == hotExpert_) return;
        const uint32_t m = Rows(e);
        const uint32_t tasks = ((m + 127U) / 128U) * bands;
        uint32_t group = UINT32_MAX;
        uint32_t next = worker;
        while (next < tasks) {
            if (ReadGmByPassDCache(dhp) >= 1) return;
            // Validate every group touched by a bounded batch, including
            // the next MTE2 prefetch. A partial batch is still useful.
            uint32_t count = 0;
            while (count < batch && next < tasks) {
                const uint32_t g = next / (2U * bands);
                if (g != group) {
                    auto* flag = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, g));
                    const uint32_t left = m - g * 256U;
                    if (ReadGmByPassDCache(flag) < int32_t(left < 256U ? left : 256U)) break;
                    group = g;
                }
                ++count;
                next += workers;
            }
            if (!count) return;
            DataSyncBarrier<MemDsbT::ALL>();
            RequantizeToken(0, 0, a.dt, a.sdt, a.hidden, worker, workers, e, true, false, dPrefix_[e], next);
            // RequantizeToken retires both load and store slots. No live UB
            // state is carried into GradientTile. Publish only in PrepareDExpert.
            dPrefix_[e] += count;
            if (count < batch && next < tasks) return;
        }
    }
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::PrepareDExpert(uint32_t e, bool rowsReady)
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum(), m = Rows(e);
    if (!UsesWaveBackwardParams(a)) {
        WaitWorkers(DISPATCH_EXPERT_DONE, e, workers);
    } else if (!rowsReady) {
        for (uint32_t row = 0; row < m; row += 256) {
            const uint32_t rows = m - row < 256 ? m - row : 256;
            WaitFlagValue(DISPATCH_ROW_READY, e, row / 256, rows);
        }
    }
    {
        if (DispatchBf16())
            TokenQuantRange(a.deff, a.dt, a.sdt, a.hidden, worker, workers, e);
        else {
            const uint32_t skip = !a.balanceMap && e < kPrefixExperts ? dPrefix_[e] : 0U;
            RequantizeToken(0, 0, a.dt, a.sdt, a.hidden, worker, workers, e, true, false, skip);
        }
    }
    // Each replay lane has retired its own dY stores at publication. When
    // Cube checks Hp/dZ independently, other lanes can still be producing it.
    if (!Dw2DzInputs(e).count) WaitWorkers(DZ_DONE, e, VCores());
    PublishFlag(D_WGRAD_READY, e, worker, 1);
}

// Prioritize the partial dW1s that unblock an owner. The same cursor is used
// for borrowed Cube tiles and the final drain, so no tile runs twice.
__aicore__ inline void FusedTrain::SelectDw1Expert()
{
    if (!a.balanceMap) return;
    for (;;) {
        if (dw1Expert_ == a.experts) {
            if (!priorityDw1_) return;
            priorityDw1_ = false;
            dw1Expert_ = localDw1_.expert;
        }
        const bool shared = dw1Expert_ >= a.experts / 2 || gradientTiles_.SharedHome(dw1Expert_);
        if (shared == priorityDw1_) return;
        ++dw1Expert_;
    }
}

__aicore__ inline uint32_t FusedTrain::FirstDw1Job() const
{
    if (!a.balanceMap) return Dw1Start(dw1Expert_);
    if (dw1Expert_ >= a.experts) return GetBlockIdx();
    const uint32_t first = Dw1FirstForSlot(dw1Expert_);
    return rotateCubeJobs_ && !priorityDw1_ ? localDw1_.Resume(dw1Expert_, first) : first;
}

__aicore__ inline uint32_t FusedTrain::Dw1FirstForSlot(uint32_t slot) const
{
    if (rotateCubeJobs_) return FirstWeightJob200B(slot, true);
    const uint32_t block = GetBlockIdx();
    const uint32_t tiles = 2U * Dw2Jobs();
    if (!a.flexbalFastPath || slot >= a.experts / 2 || gradientTiles_.SharedHome(slot) ||
        GetBlockNum() != 32 || tiles % 32 != 16) {
        return block;
    }
    // For this tile remainder, half the Cubes receive one extra job per
    // expert. Assign it to the half with the smaller preceding K workload.
    uint32_t extraK[2]{};
    for (uint32_t e = 0; e < slot; ++e) {
        if (!gradientTiles_.SharedHome(e)) {
            extraK[extraK[0] > extraK[1]] += (Rows(e) + 63U) / 64U;
        }
    }
    return extraK[0] > extraK[1] ? (block ^ 16U) : block;
}

// Probe at most two live slots per poll. A blocked owner must not hide a
// guest's ready dW1 or a ready token stripe in the same slot. Selection is
// speculative: WaitDhpInput can see its own input become ready on return.
__aicore__ inline bool FusedTrain::FindReadyDw1(bool priorityOnly)
{
    auto& queue = readyDw1_;
    if (queue.exhausted == LowBits(a.experts)) return false;
    uint32_t budget = 2U;
    for (uint32_t i = 0; i < a.experts && budget; ++i) {
        const uint32_t e = BackwardExpert(queue.probe);
        if (++queue.probe == a.experts) queue.probe = 0;
        const uint32_t bit = 1U << e;
        if (queue.exhausted & bit) continue;
        if (priorityOnly && e < a.experts / 2U && !gradientTiles_.SharedHome(e)) continue;
        if (e >= a.experts / 2U && (twoLevelWeightRepMask_ & (1U << (e - a.experts / 2U))) &&
            !(twoLevelWeightReleasedMask_ & (1U << (e - a.experts / 2U)))) {
            if (!TwoLevelWeightSibsReady(a, replica_, gradientTiles_, e)) continue;
            DataSyncBarrier<MemDsbT::ALL>();
            twoLevelWeightReleasedMask_ |= (1U << (e - a.experts / 2U));
        }
        --budget;
        if (!(queue.xReady & bit)) {
            auto* x = reinterpret_cast<__gm__ int32_t*>(FlagAddress(WGRAD_READY, e, 0));
            if (ReadGmByPassDCache(x) >= static_cast<int32_t>(GetBlockNum())) {
                queue.xReady |= bit;
            } else if (!(queue.xStriped & bit)) {
#ifdef DEEPEP_MEGAMOE_TIMER
                ++dw1BlockedX_;
#endif
                continue;
            }
        }
        const uint32_t rows = Rows(e), k = (rows + 63U) / 64U * 64U;
        const uint32_t totalTiles = 2U * Dw2Jobs();
        const uint32_t firstSplit = totalTiles - NonSharedDw1Tail(e, totalTiles, k);
        const Dw1StripeInputs inputs{rows};
#ifdef DEEPEP_MEGAMOE_TIMER
        bool sawX = false;
#endif
        const uint32_t first = queue.first[e];
        for (uint32_t job = first; job < firstSplit; job += 32U) {
            if (queue.retired[e] & (1U << (job / 32U))) continue;
            const auto c = WeightBlockCoord(Catlass::GemmCoord{2U * a.ffn, a.hidden, k}, job);
            // A full-K tile is immutable once both of its own operands
            // have retired. RunReadyDw1Tile performs the acquire barrier.
            if (!(queue.xReady & bit) && !inputs.XReady(ReadGmByPassDCache(XStripeLine(e, c.n()))))
                continue;
#ifdef DEEPEP_MEGAMOE_TIMER
            sawX = true;
#endif
            auto* stripe = DzStripeReady(e, c.m() % DzStripes());
            if (!inputs.DzReady(ReadGmByPassDCache(stripe))) {
#ifdef DEEPEP_MEGAMOE_TIMER
                ++dw1BlockedDz_;
#endif
                continue;
            }
            queue.expert = e;
            queue.job = job;
            queue.owned = OwnedTileMask(first, firstSplit);
            return true;
        }
#ifdef DEEPEP_MEGAMOE_TIMER
        if (!sawX) ++dw1BlockedX_;
#endif
    }
    return false;
}

// Cursor state is private to each Cube. Ready flags are immutable until the
// invocation drains; remember validated producers rather than rescanning them.
__aicore__ inline bool FusedTrain::CanRunReadyDw1Tile(bool priorityOnly)
{
    if (readyGrad_) return FindReadyDw1(priorityOnly);
    while (dw1Expert_ < a.experts) {
        const uint32_t rows = Rows(dw1Expert_);
        if (rows) {
            const uint32_t k = (rows + 63U) / 64U * 64U;
            Scheduler scheduler(Catlass::GemmCoord{2 * a.ffn, a.hidden, k},
                                Catlass::MatrixCoord{256U, 256U});
            const uint32_t totalTiles = scheduler.GetCoreLoops();
            const uint32_t tail = NonSharedDw1Tail(dw1Expert_, totalTiles, k);
            const uint32_t firstSplit = totalTiles - tail;
            if (dw1Job_ < firstSplit) {
                if (DzStripes()) {
                    const uint32_t stripe =
                        WeightBlockCoord(Catlass::GemmCoord{2 * a.ffn, a.hidden, k}, dw1Job_).m() %
                        DzStripes();
                    if (ReadGmByPassDCache(DzStripeReady(dw1Expert_, stripe)) < static_cast<int32_t>(rows))
                        return false;
                } else {
                    if (!dw1GradReady_) {
                        if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                                FlagAddress(DZ_DONE, dw1Expert_, 0))) < static_cast<int32_t>(VCores())) return false;
                        dw1GradReady_ = VCores();
                    }
                }
                if (!dw1XReady_) {
                    if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                            FlagAddress(WGRAD_READY, dw1Expert_, 0))) < static_cast<int32_t>(GetBlockNum())) return false;
                    dw1XReady_ = GetBlockNum();
                }
                if (dw1Expert_ >= a.experts / 2U &&
                    (twoLevelWeightRepMask_ & (1U << (dw1Expert_ - a.experts / 2U))) &&
                    !(twoLevelWeightReleasedMask_ & (1U << (dw1Expert_ - a.experts / 2U)))) {
                    if (!TwoLevelWeightSibsReady(a, replica_, gradientTiles_, dw1Expert_)) return false;
                    DataSyncBarrier<MemDsbT::ALL>();
                    twoLevelWeightReleasedMask_ |= (1U << (dw1Expert_ - a.experts / 2U));
                }
                return true;
            }
            if (tail != 0U) return false;
        }
        ++dw1Expert_;
        SelectDw1Expert();
        dw1Job_ = FirstDw1Job();
        dw1GradReady_ = 0;
        dw1XReady_ = 0;
    }
    return false;
}

__aicore__ inline Gemm::Params FusedTrain::MakeDw1Params(uint32_t expert, uint32_t k) const
{
    if (a.balanceMap && expert >= a.experts / 2U &&
        (twoLevelWeightRepMask_ & (1U << (expert - a.experts / 2U))) &&
        !(twoLevelWeightReleasedMask_ & (1U << (expert - a.experts / 2U)))) {
        WaitTwoLevelWeightSibs(a, replica_, gradientTiles_, expert);
        twoLevelWeightReleasedMask_ |= (1U << (expert - a.experts / 2U));
    }
    const uint32_t before = PadBegin(expert);
    return MakeParams(Addr(a.zt + uint64_t(before) * 2 * a.ffn), Addr(a.xt + uint64_t(before) * a.hidden),
                      Addr(a.szt + uint64_t(before / 32) * 2 * a.ffn), Addr(a.sxt + uint64_t(before / 32) * a.hidden),
                      GradientOutput(expert, 0), 2 * a.ffn, a.hidden, k, TokenPitch(expert));
}

// Borrow exactly one local tile while the priority queue is blocked. X and
// token dZ are immutable once their producers publish. No owner reads this
// output, so its FIX retirement can use the final DW_DONE fence.
__aicore__ inline bool FusedTrain::TryRunLocalDw1(MegaMoeBalance::GradientPoll& poll)
{
    auto& local = localDw1_;
    while (local.expert < a.experts / 2) {
        const uint32_t e = local.expert, rows = Rows(e);
        if (!rows || gradientTiles_.SharedHome(e)) {
            local.NextExpert();
            continue;
        }
        const uint32_t totalTiles = 2U * Dw2Jobs();
        const uint32_t k = (rows + 63U) / 64U * 64U;
        const uint32_t tail = NonSharedDw1Tail(e, totalTiles, k);
        const uint32_t firstSplit = totalTiles - tail;
        if (local.job == UINT32_MAX) local.job = FirstWeightJob200B(e, true);
        if (local.job >= firstSplit) {
            if (tail != 0U) return false;
            local.NextExpert();
            continue;
        }
        const auto coord = WeightBlockCoord(Catlass::GemmCoord{2 * a.ffn, a.hidden, k}, local.job);
        if (ReadGmByPassDCache(DzStripeReady(e, coord.m() % DzStripes())) < static_cast<int32_t>(rows))
            return false;
        while (local.xReady < GetBlockNum()) {
            auto* flag = reinterpret_cast<__gm__ int32_t*>(FlagAddress(WGRAD_READY, e, 0));
            if (ReadGmByPassDCache(flag) < static_cast<int32_t>(GetBlockNum())) return false;
            local.xReady = GetBlockNum();
        }
        poll.Stop();
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW1, e, coord.m() * 256, 256,
                                            coord.n() * 256, 256, 256, k, 256, 0x4237);
        DataSyncBarrier<MemDsbT::ALL>();
        RunGradientJob(MakeDw1Params(e, k), local.job, e, 0);
        local.RetireTile(tail != 0U ? UINT32_MAX : totalTiles);
        return true;
    }
    return false;
}

__aicore__ inline void FusedTrain::RunReadyDw1Tile(bool prefetch, bool borrowed, BorrowedFix* pending)
{
    const uint32_t e = readyGrad_ ? readyDw1_.expert : dw1Expert_;
    const uint32_t job = readyGrad_ ? readyDw1_.job : dw1Job_;
    const uint32_t k = (Rows(e) + 63) / 64 * 64;
    uint32_t row = 0, column = 0, rows = 0, columns = 0;
    if (timer_ != nullptr) {
        Scheduler scheduler(Catlass::GemmCoord{2 * a.ffn, a.hidden, k}, Catlass::MatrixCoord{256U, 256U});
        const auto coord = WeightBlockCoord(Catlass::GemmCoord{2 * a.ffn, a.hidden, k}, job);
        const auto shape = scheduler.GetActualBlockShape(coord);
        row = coord.m() * 256;
        column = coord.n() * 256;
        rows = shape.m();
        columns = shape.n();
    }
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW1, e, row, rows, column, 256, 256, k,
                                        columns, borrowed ? 0x4268 : 0U);

    const auto dw1Params = MakeDw1Params(e, k);
    DataSyncBarrier<MemDsbT::ALL>();
    RunGradientJob(dw1Params, job, e, 0, pending);
    if (readyGrad_) {
#ifdef DEEPEP_MEGAMOE_TIMER
        if (!(readyDw1_.xReady & (1U << e))) ++dw1BeforeAggregate_;
#endif
        readyDw1_.Retire();
        return;  // Never prefetch across a hole or an expert boundary.
    }
    const uint32_t nextDw1Job = dw1Job_ + GetBlockNum();
    const uint32_t dw1TotalJobs = ((2U * a.ffn + 255U) / 256U) * ((a.hidden + 255U) / 256U);
    if (prefetch && nextDw1Job < dw1TotalJobs) {
        bool nextReady = true;
        if (DzStripes()) {
            const uint32_t nextStripe = WeightBlockCoord(
                Catlass::GemmCoord{2U * a.ffn, a.hidden, k}, nextDw1Job).m() % DzStripes();
            nextReady = ReadGmByPassDCache(DzStripeReady(e, nextStripe)) >= static_cast<int32_t>(Rows(e));
            if (nextReady) DataSyncBarrier<MemDsbT::ALL>();
        }
        if (nextReady) {
            if (a.transposeWeightGrad) {
                const auto coord = WeightBlockCoord(dw1Params.problemShape, nextDw1Job);
                const auto pitch = tla::get<0>(dw1Params.layoutA.stride());
                const auto physical = MakeParams(
                    reinterpret_cast<GM_ADDR>(dw1Params.ptrB), reinterpret_cast<GM_ADDR>(dw1Params.ptrA),
                    reinterpret_cast<GM_ADDR>(dw1Params.ptrMxScaleB), reinterpret_cast<GM_ADDR>(dw1Params.ptrMxScaleA),
                    reinterpret_cast<GM_ADDR>(dw1Params.ptrC), a.hidden, 2U * a.ffn, k, pitch);
                cubeGemm->PrefetchNext(physical, nextDw1Job, coord.n(), coord.m(), false, true, true);
            } else {
                cubeGemm->PrefetchNext(dw1Params, nextDw1Job, 0xffffffffU, 0, true, true, true);
            }
        }
    }

    dw1Job_ = nextDw1Job;
}

// One bit per assigned full-K dW2 job. A tile needs full K
// in exactly one dY stripe (M) and one Hp stripe (N), not token dZ.
__aicore__ inline bool FusedTrain::TryStripedDw2(uint32_t e, uint32_t rows, uint32_t first,
                                                MegaMoeBalance::GradientPoll& poll, BorrowedFix* pending)
{
    auto* hp = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DZ_DONE, e, 0));
    if (!readyGrad_ && ReadGmByPassDCache(hp) < static_cast<int32_t>(VCores())) return false;
    const uint32_t k = (rows + 63U) / 64U * 64U;
    const Dw2StripeInputs inputs{rows};
    const Catlass::GemmCoord shape{a.hidden, a.ffn, k};
    const uint32_t splitStart =
        Dw2Jobs() - EarlyDw2NonSharedTail(a, gradientTiles_, e, hotExpert_, rows, Dw2Jobs(), GetBlockNum());
    uint32_t bit = 1U;
    for (uint32_t job = first; job < splitStart; job += 32U, bit <<= 1U) {
        if (stripedDw2Done_ & bit) continue;
        const auto coord = WeightBlockCoord(shape, job);
        if (!inputs.DyReady(ReadGmByPassDCache(DyStripeLine(e, coord.m())))) continue;
        if (readyGrad_ && !inputs.HpReady(ReadGmByPassDCache(HpStripeLine(e, coord.n())))) continue;
        poll.Stop();
        DataSyncBarrier<MemDsbT::ALL>();
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW2, e, coord.m() * 256U,
                                            256, coord.n() * 256U, 256, 256, k, 256, 0x4275);
        // Single job, no next-job prefetch into an unpublished stripe.
        RunGradientJob(MakeDw2Params(e, k), job, e, 1, pending);
        stripedDw2Done_ |= bit;
        return true;
    }
    return false;
}

// Only a completed aggregate dZ wait can be reused by this Cube on this visit.
__aicore__ inline bool FusedTrain::WaitDw2InputsWithDw1(uint32_t e)
{
    const auto rows = Rows(e);
    bool borrowDx = UsesEarlyGuestDx(e, rows);
    uint32_t weightPrefix = 0;
    earlyDxJobs_ = 0;
    stripedDw2Done_ = 0;
    // dHp donors require both aggregates. Their cursor is relative to
    // dw2Job_, whereas the sparse bitmap is relative to the first job.
    const uint32_t visit = BackwardVisit(e);
    const uint32_t first = FirstDxDw2Job(e, false);
    const bool striped = UsesDyStripes(e, rows) &&
                         (visit > dw2DonorVisit_ || (visit == dw2DonorVisit_ && dw2Job_ == first));
    const uint32_t owned = striped ? OwnedTileMask(first, Dw2Jobs()) : 0U;
    const bool flex = FlexPipeline(MegaMoeTransport::kFlexGrad);
    if (borrowDx) earlyDx_ = EarlyDxCursor{FirstDxDw2Job(e, true)};
    const uint32_t dxTotal = ((rows + 255U) / 256U) * DxColumns();
    const uint32_t dxOwned = borrowDx && earlyDx_.next < dxTotal ? (dxTotal - earlyDx_.next + 31U) / 32U : 0U;
    BorrowedFix credit{};
    const bool overlapFix = readyGrad_ && UsesFlexTrainingProfile() && !DispatchBf16();
    auto* pending = overlapFix ? &credit : nullptr;
    const auto waitProducers = [&](uint32_t flag, ProducerReadyLines lines) __aicore__ {
        for (uint32_t line = 0; line < lines.count; ++line) {
            auto ptr = reinterpret_cast<__gm__ int32_t*>(FlagAddress(flag, e, line));
            MegaMoeBalance::GradientPoll poll;
            while (!lines.Reached(ReadGmByPassDCache(ptr))) {
                if (flex) poll.Start(timer_, MegaMoeTrainTimer::AIC_BW_DW2_WAIT, e, 0, rows,
                                     flag == DZ_DONE ? 0x4266 : 0x4267);
                if (striped && (readyGrad_ || flag == D_WGRAD_READY) && stripedDw2Done_ != owned &&
                    TryStripedDw2(e, rows, first, poll, pending)) continue;
                // A Cube that has finished both projections may move on. The
                // dP and dW1 consumers still require the terminal releases.
                if (readyGrad_ && striped &&
                    CanDeferGradFence(splitDy_.Contains(e), stripedDw2Done_, owned, earlyDxJobs_, dxOwned)) {
                    poll.Stop();
                    RetireBorrowedFix(credit);
                    lateGradFence_ |= 1U << e;
                    return false;
                }
                if (readyGrad_ && borrowDx && TryRunEarlyGuestDx(e, rows, weightPrefix, poll, pending)) continue;
                if (CanRunReadyDw1Tile()) {
                    poll.Stop();
                    // A borrowed tile cannot leave a prefetch claim on a
                    // different projection when dX resumes after this wait.
                    if (!flex) borrowDx = false;
                    RunReadyDw1Tile(!flex, flex, pending);
                } else if (readyGrad_ || !borrowDx || !TryRunEarlyGuestDx(e, rows, weightPrefix, poll)) {
                    if (!readyGrad_ && rotateCubeJobs_ && priorityDw1_ &&
                        !lines.Reached(ReadGmByPassDCache(ptr)) && TryRunLocalDw1(poll))
                        continue;
                    RetireBorrowedFix(credit);
                    const uint64_t begin = GetSystemCycle();
                    while (GetSystemCycle() - begin < 64) {
                    }
                }
            }
            poll.Stop();
            RetireBorrowedFix(credit);
        }
        if (lines.count) DataSyncBarrier<MemDsbT::ALL>();
        return lines.count == 1U && lines.required == static_cast<int32_t>(VCores());
    };
    if (e == hotExpert_) {
        // dX needs all dZ. Its prefix cannot alias the still-live dY.
        return waitProducers(DZ_DONE, DzDoneLines(true, VCores()));
    }
    waitProducers(D_WGRAD_READY, ProducerReadyLines{1U, static_cast<int32_t>(GetBlockNum())});
    const bool dzChecked = (!readyGrad_ || !(lateGradFence_ & (1U << e))) &&
                           waitProducers(DZ_DONE, Dw2DzInputs(e));
#ifdef DEEPEP_MEGAMOE_TIMER
    if (earlyDxJobs_ && UsesEarlyGuestDx(e, rows)) {
        MegaMoeTrainTimerPassiveScope done(timer_, MegaMoeTrainTimer::AIC_BW_DX, e, 0, earlyDxJobs_, UINT32_MAX,
                                           0, 0, 0, 0, 0x4236);
    }
#endif
    return dzChecked;
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::ComputeEarlyDw2()
{
    // All dZ producers retire dB reads. For a majority expert only the
    // overlapping suffix of dX must also wait for the token-axis dY copy.
    // dW2 reads separate dt/sdt: no extra all-Cube retirement fence is needed
    // when this expert's dq/sd band becomes BF16 packedY. Other bands persist.
    // Keep donor cursors in visit order, including the guest-first rotation.
    const uint32_t hotVisit = hotExpert_ < a.experts
        ? BackwardVisit(hotExpert_) : UINT32_MAX;
    const uint32_t visits = a.experts + uint32_t(hotVisit < a.experts);
    for (uint32_t step = 0; step < visits; ++step) {
        const uint32_t visit = step - uint32_t(step > hotVisit);
        const uint32_t e = BackwardExpert(visit);
        const uint32_t rows = Rows(e);
        // An empty slot has no dX tiles. Avoid waiting in ComputeOutputExpert
        // behind an unrelated owner SUM. AIV still publishes DZ_DONE for
        // the dP fence and handles empty-home gradients. Keep visit IDs intact.
        if (!rows && UsesFlexTrainingProfile()) continue;
        const bool finishDw2 = e == hotExpert_ && step != hotVisit;
        const bool dzChecked = rows && !finishDw2 && WaitDw2InputsWithDw1(e);
        if (rows && step != hotVisit) {
            const uint32_t k = (rows + 63) / 64 * 64;
            const uint32_t firstJob = FirstDxDw2Job(e, false);
            const bool partial = visit == dw2DonorVisit_ && dw2Job_ != firstJob;
            const uint32_t workers = GetBlockNum();
            const uint32_t jobs = ((a.hidden + 255) / 256) * ((a.ffn + 255) / 256);
            const uint32_t nonSharedTail =
                EarlyDw2NonSharedTail(a, gradientTiles_, e, hotExpert_, rows, jobs, workers);
            const uint32_t firstSplit = jobs - nonSharedTail;
            const uint32_t end = jobs + nonSharedTail;
            const uint32_t tailFirst =
                firstJob < firstSplit
                    ? firstJob + ((firstSplit - firstJob + workers - 1U) / workers) * workers
                    : firstJob;
            const bool completed = (nonSharedTail == 0U) && readyGrad_ && stripedDw2Done_ &&
                                   stripedDw2Done_ == OwnedTileMask(firstJob, jobs);
            const bool hasTailFromBorrowed = (visit < dw2DonorVisit_) && (nonSharedTail != 0U) && (tailFirst < end);
            const bool hasWork = (visit >= dw2DonorVisit_) && (!partial || dw2Job_ < end);
            if (!completed && (hasWork || hasTailFromBorrowed)) {
                const auto params = MakeDw2Params(e, k);
                MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW2, e, 0, a.hidden,
                                                    static_cast<uint32_t>(-1), 256, 256, k, a.ffn);
                uint32_t first = hasTailFromBorrowed ? tailFirst : (partial ? dw2Job_ : firstJob);
                // On large replicas keep holes in one full-K persistent drain.
                // A partial donor's cursor is not relative to firstJob.
                const uint32_t sparse = guestPipe_ && !partial && e >= a.experts / 2 && rows >= kLargeGuestRows
                                            ? stripedDw2Done_ : 0U;
                uint32_t done = sparse ? 0U : stripedDw2Done_;
                while (done && first < firstSplit) {
                    if (!(done & 1U)) RunGradientJob(params, first, e, 1);
                    done >>= 1U;
                    first += GetBlockNum();
                }
                const bool needsPublish = a.balanceMap && (e >= a.experts / 2 || gradientTiles_.SharedHome(e));
                // Only the native rotation distributes the tail by active expert count.
                // Its last expert cannot be borrowed (donor < visit). Include idle lanes
                // before the first >= jobs check: they may own a new N128 half.
                if (e + 1U == a.experts && !a.balanceMap && hotExpert_ == UINT32_MAX &&
                    MegaMoeFlexTrain::Fp32WeightGrad(a) && ((a.hidden | a.ffn) & 255U) == 0U) {
                    const uint32_t tail = Dw2SplitTail(jobs, GetBlockNum(), ActiveExpertsBefore(e) + 1U, k, e,
                                                       [&](uint32_t i) __aicore__ { return Rows(i); });
                    cubeGemm->RunWeight(params, a.transposeWeightGrad, true, first,
                                        jobs + tail, jobs - tail);
                } else if (first >= end) {
                    // All assigned tiles were published by the stripe consumer.
                } else if (!needsPublish) {
                    if (nonSharedTail != 0U) {
                        cubeGemm->RunWeight(params, a.transposeWeightGrad, true, first, end, firstSplit);
                    } else {
                        cubeGemm->RunWeightRange(params, first, a.transposeWeightGrad,
                                                 MegaMoeFlexTrain::Fp32WeightGrad(a));
                    }
                } else {
                    auto* flags = gradientTiles_.Flags(a.rank, e, 1);
                    const bool packed = gradientTiles_.packedPartials && e >= a.experts / 2;
                    cubeGemm->RunWeightPublishRange(
                        params, first, a.transposeWeightGrad, MegaMoeFlexTrain::Fp32WeightGrad(a), packed,
                        [&](uint32_t row, uint32_t col) __aicore__ {
#ifdef DEEPEP_MEGAMOE_TIMER
                            GradientPublishTimer publish(timer_, true, e, row, col, k, gradientTiles_.OutputCols(1));
#endif
                            MegaMoeBalance::WriteGradientTilePairFlags(flags, a.balanceEpoch, row, col,
                                                                      gradientTiles_.OutputCols(1));
                            RecordReplicaRelease(e, 1, row, col);
                        }, sparse);
                }
            }
        }
        const bool earlyPublishDw1 = a.balanceMap && UsesWaveBackwardParams(a) && a.replaySourceX &&
                                     readyGrad_ && rows && (e >= a.experts / 2U || gradientTiles_.SharedHome(e));
        if (finishDw2 || (readyGrad_ && (lateGradFence_ & (1U << e)))) {
            if (earlyPublishDw1) RunExpertDw1(e);
            continue;
        }
        if (readyGrad_ && rows && splitDy_.Contains(e) && earlyDxJobs_ &&
            earlyDx_.next >= ((rows + 255U) / 256U) * DxColumns()) {
            if (earlyPublishDw1) RunExpertDw1(e);
            continue;
        }
        if (e == hotExpert_) {
            ComputeOutputExpert(e, dzChecked);
            continue;
        }
        if (OwnerDxOrder(e, rows)) {
            ComputeOwnerDx(e, rows, dzChecked);
            if (earlyPublishDw1) RunExpertDw1(e);
            continue;
        }
        // Publishing dW2 alone leaves the owner waiting for dW1 behind every
        // local dX. When readyGrad_ is disabled, borrow priority dW1 tiles
        // before dX; when readyGrad_ is enabled, publish this guest/shared-home's
        // full dW1 immediately after its dX so owners overlap FP32 SUM with AIC.
        if (!readyGrad_ && a.balanceMap && UsesWaveBackwardParams(a) && a.replaySourceX &&
            rows && (e >= a.experts / 2 || gradientTiles_.SharedHome(e))) {
            while (priorityDw1_) {
                if (!CanRunReadyDw1Tile(true) || !priorityDw1_) break;
                RunReadyDw1Tile(true, false);
            }
        }
        ComputeOutputExpert(e, dzChecked);
        if (earlyPublishDw1) RunExpertDw1(e);
    }
}

__aicore__ inline void FusedTrain::RunExpertDw1(uint32_t e)
{
    if (!a.balanceMap || !readyGrad_ || (earlyDw1Done_ & (1U << e))) return;
    const uint32_t rows = Rows(e);
    if (!rows) return;
    // Non-blocking readiness check: never stall the next expert's dX or dHp if
    // X/dZ for this slot has not published yet; ComputeWgrad will drain it later.
    if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(WGRAD_READY, e, 0))) <
            static_cast<int32_t>(GetBlockNum()) ||
        ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(DZ_DONE, e, 0))) <
            static_cast<int32_t>(VCores())) {
        return;
    }
    if (lateGradFence_ & (1U << e)) {
        if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(D_WGRAD_READY, e, 0))) <
                static_cast<int32_t>(GetBlockNum())) {
            return;
        }
    }
    DataSyncBarrier<MemDsbT::ALL>();
    const uint32_t total = 2U * Dw2Jobs();
    uint32_t job = readyDw1_.first[e];
    if (job >= total) {
        earlyDw1Done_ |= 1U << e;
        readyDw1_.exhausted |= 1U << e;
        return;
    }
    const uint32_t fullMask = OwnedTileMask(job, total);
    uint32_t done = readyDw1_.retired[e];
    if (done == fullMask) {
        earlyDw1Done_ |= 1U << e;
        readyDw1_.exhausted |= 1U << e;
        return;
    }
    if (e >= a.experts / 2U && (twoLevelWeightRepMask_ & (1U << (e - a.experts / 2U))) &&
        !(twoLevelWeightReleasedMask_ & (1U << (e - a.experts / 2U)))) {
        if (!TwoLevelWeightSibsReady(a, replica_, gradientTiles_, e)) return;
        DataSyncBarrier<MemDsbT::ALL>();
        twoLevelWeightReleasedMask_ |= (1U << (e - a.experts / 2U));
    }
    const uint32_t k = (rows + 63U) / 64U * 64U;
    const auto params = MakeDw1Params(e, k);
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW1, e, 0U, 2U * a.ffn);
    if (job < total) {
        auto* flags = gradientTiles_.Flags(a.rank, e, 0);
        const bool packed = gradientTiles_.packedPartials && e >= a.experts / 2U;
        cubeGemm->RunWeightPublishRange(
            params, job, a.transposeWeightGrad, MegaMoeFlexTrain::Fp32WeightGrad(a), packed,
            [&](uint32_t row, uint32_t col) __aicore__ {
#ifdef DEEPEP_MEGAMOE_TIMER
                GradientPublishTimer publish(timer_, false, e, row, col, k, gradientTiles_.OutputCols(0));
#endif
                MegaMoeBalance::WriteGradientTilePairFlags(flags, a.balanceEpoch, row, col,
                                                          gradientTiles_.OutputCols(0));
                RecordReplicaRelease(e, 0, row, col);
            }, done);
    }
    earlyDw1Done_ |= 1U << e;
    readyDw1_.retired[e] = fullMask;
    readyDw1_.exhausted |= 1U << e;
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::PrepareXExpert(uint32_t e, bool forward)
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    if (forward) {
        WaitWorkers(DISPATCH_EXPERT_DONE, e, workers);
    }

    if (a.replayRows && DispatchBf16()) {
        TokenQuantRange(a.replayRows, a.xt, a.sxt, a.hidden, worker, workers, e);
    } else if (!a.tokenXProvided) {
#ifdef DEEPEP_MEGAMOE_TIMER
        const bool traceX = readyGrad_ && UsesAlignedFullDxReplay();
        MegaMoeTrainTimerPassiveScope quantize(!forward && traceX ? timer_ : nullptr,
            MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, Rows(e), UINT32_MAX, 128, 128, 0, a.hidden, 0x4262);
#endif
        // Original three-tensor callback supplies only H-axis X.
        RequantizeToken(a.xq, a.sx, a.xt, a.sxt, a.hidden, worker, workers, e, false,
                        !forward && UsesReplayRowReady(e));
    }
    // Includes MTE3 completion, including empty/idle workers. Existing flag
    // space is per expert; backward entry clears forward's control state.
#ifdef DEEPEP_MEGAMOE_TIMER
    MegaMoeTrainTimerPassiveScope release(!forward && readyGrad_ && UsesAlignedFullDxReplay() ? timer_ : nullptr,
        MegaMoeTrainTimer::AIV_BW_DISPATCH, e, worker, 1, UINT32_MAX, 0, 0, 0, 0, 0x4280);
#endif
    PublishFlag(WGRAD_READY, e, worker, 1);
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::ComputeWgrad(uint32_t tailMask)
{
#ifdef DEEPEP_MEGAMOE_TIMER
    if (readyGrad_ && UsesAlignedFullDxReplay()) {
        MegaMoeTrainTimerPassiveScope counters(timer_, MegaMoeTrainTimer::AIC_BW_DW1,
            0, dw1BlockedX_, 1, UINT32_MAX, 0, 0, dw1BlockedDz_, dw1BeforeAggregate_, 0x4281);
    }
#endif
    // Ready-first 2-pass worklist (zero stack arrays): Pass 1 dispatches every
    // expert (< 64) whose WGRAD_READY/DZ/sibling weights are already ready so an
    // earlier slow AIV_BW_DISPATCH or sibling weight copy never stalls ready Cubes.
    // Pass 2 drains all remaining experts in deterministic order.
    const uint32_t savedExpert = dw1Expert_;
    const uint32_t savedJob = dw1Job_;
    const bool savedPriority = priorityDw1_;
    uint64_t pass1Done = 0ULL;
    for (uint32_t pass = 0U; pass < 2U; ++pass) {
        if (pass == 1U) {
            dw1Expert_ = savedExpert;
            dw1Job_ = savedJob;
            priorityDw1_ = savedPriority;
        }
        for (; dw1Expert_ < a.experts; ++dw1Expert_, SelectDw1Expert(), dw1Job_ = FirstDw1Job()) {
            if (pass == 0U && dw1Expert_ >= 64U) continue;
            if (pass == 1U && dw1Expert_ < 64U && (pass1Done & (1ULL << dw1Expert_))) continue;
            if (readyGrad_ && (earlyDw1Done_ & (1U << dw1Expert_))) {
                if (pass == 0U) pass1Done |= (1ULL << dw1Expert_);
                continue;
            }
            const uint32_t rows = Rows(dw1Expert_);
            if (!rows) {
                if (pass == 0U) pass1Done |= (1ULL << dw1Expert_);
                continue;
            }
            const uint32_t k = (rows + 63U) / 64U * 64U;
            Scheduler scheduler(Catlass::GemmCoord{2U * a.ffn, a.hidden, k}, Catlass::MatrixCoord{256U, 256U});
            const uint32_t totalTiles = scheduler.GetCoreLoops();
            const uint32_t tail = NonSharedDw1Tail(dw1Expert_, totalTiles, k);
            const uint32_t firstSplit = totalTiles - tail;
            if (dw1Job_ >= totalTiles + tail) {
                if (pass == 0U) pass1Done |= (1ULL << dw1Expert_);
                continue;
            }
            if (pass == 0U) {
                if (readyGrad_ && (lateGradFence_ & (1U << dw1Expert_))) {
                    if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                            FlagAddress(DZ_DONE, dw1Expert_, 0))) < static_cast<int32_t>(VCores()) ||
                        ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                            FlagAddress(D_WGRAD_READY, dw1Expert_, 0))) < static_cast<int32_t>(GetBlockNum())) {
                        continue;
                    }
                }
                if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                        FlagAddress(WGRAD_READY, dw1Expert_, 0))) < static_cast<int32_t>(GetBlockNum())) {
                    continue;
                }
                if (a.balanceMap && dw1Expert_ >= a.experts / 2U &&
                    (twoLevelWeightRepMask_ & (1U << (dw1Expert_ - a.experts / 2U))) &&
                    !(twoLevelWeightReleasedMask_ & (1U << (dw1Expert_ - a.experts / 2U)))) {
                    if (!TwoLevelWeightSibsReady(a, replica_, gradientTiles_, dw1Expert_)) continue;
                    twoLevelWeightReleasedMask_ |= (1U << (dw1Expert_ - a.experts / 2U));
                }
                DataSyncBarrier<MemDsbT::ALL>();
                pass1Done |= (1ULL << dw1Expert_);
            } else {
                if (readyGrad_ && (lateGradFence_ & (1U << dw1Expert_))) {
                    WaitWorkers(DZ_DONE, dw1Expert_, VCores());
                    WaitWorkers(D_WGRAD_READY, dw1Expert_, GetBlockNum());
                }
                WaitWorkers(WGRAD_READY, dw1Expert_, GetBlockNum());
            }
            const auto params = MakeDw1Params(dw1Expert_, k);
            uint32_t done = readyGrad_ ? readyDw1_.retired[dw1Expert_] : 0U;
            if (tail == 0U && done && done == OwnedTileMask(dw1Job_, 2U * Dw2Jobs())) continue;
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW1, dw1Expert_, 0U, 2U * a.ffn);
            if (dw1Job_ >= totalTiles + tail) continue;
            const bool needsPublish =
                a.balanceMap && (dw1Expert_ >= a.experts / 2 || gradientTiles_.SharedHome(dw1Expert_));
            if (!needsPublish) {
                // Non-shared home experts (both BF16 and FP32 dW) need only the end-of-Wgrad FIX fence.
                if (done != 0U) {
                    cubeGemm->RunWeight(params, a.transposeWeightGrad, MegaMoeFlexTrain::Fp32WeightGrad(a), dw1Job_,
                                        tail != 0U ? totalTiles + tail : totalTiles,
                                        tail != 0U ? firstSplit : 0xffffffffU, done);
                } else if (tail != 0U) {
                    cubeGemm->RunWeight(params, a.transposeWeightGrad, true, dw1Job_, totalTiles + tail, firstSplit);
                } else {
                    cubeGemm->RunWeightRange(params, dw1Job_, a.transposeWeightGrad, MegaMoeFlexTrain::Fp32WeightGrad(a));
                }
                dw1Job_ = totalTiles + tail;
            } else {
                auto* flags = gradientTiles_.Flags(a.rank, dw1Expert_, 0);
                const bool packed = gradientTiles_.packedPartials && dw1Expert_ >= a.experts / 2;
                cubeGemm->RunWeightPublishRange(
                    params, dw1Job_, a.transposeWeightGrad, MegaMoeFlexTrain::Fp32WeightGrad(a), packed,
                    [&](uint32_t row, uint32_t col) __aicore__ {
#ifdef DEEPEP_MEGAMOE_TIMER
                        GradientPublishTimer publish(timer_, false, dw1Expert_, row, col, k,
                                                     gradientTiles_.OutputCols(0));
#endif
                        MegaMoeBalance::WriteGradientTilePairFlags(flags, a.balanceEpoch, row, col,
                                                                   gradientTiles_.OutputCols(0));
                        RecordReplicaRelease(dw1Expert_, 0, row, col);
                    },
                    done);
                dw1Job_ = scheduler.GetCoreLoops();
            }
        }
    }
    // Only local homes without contributors, already acquired above.
    // Finish disjoint output tiles with intact K before the original FIX fence.
    if (tailMask && GetBlockIdx() < 2U * (kFlexWorkers - kOwnerGetLanes)) {
        for (uint32_t slot = a.experts / 2U; slot && tailMask;) {
            const uint32_t e = --slot;
            if (!(tailMask & (1U << e))) continue;
            tailMask &= ~(1U << e);
            const auto part = Dw1Share(GetBlockIdx(), readyDw1_.first[e], 2U * Dw2Jobs(),
                                       kFlexWorkers, kOwnerGetLanes);
            if (part.begin < part.end) {
                MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW1, e, 0U, 2U * a.ffn);
                const uint32_t k = (Rows(e) + 63U) / 64U * 64U;
                cubeGemm->RunWeight(MakeDw1Params(e, k), a.transposeWeightGrad, true, part.begin, part.end);
            }
        }
    }
    SetFlag<HardEvent::FIX_S>(7);
    WaitFlag<HardEvent::FIX_S>(7);
    PublishFlag(DW_DONE, 0, GetBlockIdx(), 1);
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::ComputeSharedDhp()
{
    auto& s = a.shared;
    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS);
    if (s.recompute) {
        uint32_t xRowBytes = 0;
        if (s.quantizeBackwardTokens) {
            // The host omits the local pair only when X aliases the FP8 replay source.
            MegaMoeImpl::WaitUntilGmFlagAtLeast(SharedXReady(), VCores());
            if (!s.mxX.data) {
                const auto data = reinterpret_cast<uint64_t>(Peer(a.rank, peer.replayX));
                xRowBytes = a.replayRowBytes;
                s.mxX = {data, data + (xRowBytes ? a.hidden : uint64_t(a.maxTokens) * a.hidden)};
            }
        }
        MegaMoeSharedBF16::Projections<true>(s, *cubeResource_, xRowBytes);
    }
    auto* ready = reinterpret_cast<__gm__ int32_t*>(s.waveFlags);
    if (!s.mxDy.data) {
        MegaMoeSharedBF16::Matmul<Row, Row, true, true>(*cubeResource_, s.dy, s.w2, s.dh, s.m, s.f, s.h, ready);
        return;
    }

    const bool streamDy = StreamsSharedDy();
    if (s.quantizeBackwardTokens && !streamDy)
        MegaMoeImpl::WaitUntilGmFlagAtLeast(SharedDyReady(0), VCores());
    KernelGemm gemm(*cubeResource_);
    const auto params = MakeReceivedParams(Addr(s.mxDy.data), Addr(s.mxW2T.data), Addr(s.mxDy.scale),
                                   Addr(s.mxW2T.scale), Addr(s.dh), s.m, s.f, s.h,
                                   s.useRoutedQuantizedInput ? a.dyRowBytes : 0U);
    const uint32_t cols = (s.f + 255) / 256;
    const uint32_t total = ((s.m + 255) / 256) * cols;
    uint32_t readyGroup = UINT32_MAX;
    for (uint32_t job = GetBlockIdx(); job < total; job += GetBlockNum()) {
        const uint32_t row = job / cols;
        const uint32_t left = s.m - row * 256, rows = left < 256 ? left : 256;
        if (streamDy && row != readyGroup) {
            const uint32_t dyGroups = s.m / MegaMoeImpl::kMxSharedBackwardRows;
            const uint32_t first = row * VCores() / dyGroups;
            const uint32_t last = ((row + 1U) * VCores() - 1U) / dyGroups;
            MegaMoeImpl::WaitUntilGmFlagAtLeast(SharedDyReady(row), last - first + 1);
            readyGroup = row;
        }
        MegaMoeTrainTimerPassiveScope actual(timer_, MegaMoeTrainTimer::AIC_BW_DHP, 0, row * 256,
                                            rows, job % cols, 256, 256, 0, 0, 0x4120);
        gemm.Run(params, job, row, job % cols, 0xffffffffU, false, false, true);
        const uint32_t next = job + GetBlockNum();
        if (next < total) {
            gemm.PrefetchNext(params, next, next / cols, next % cols, false, true,
                              !streamDy || next / cols == readyGroup);
        }
        SyncFunc<HardEvent::FIX_S>();
        DataSyncBarrier<MemDsbT::ALL>();
        AscendC::AtomicAdd(ready + row * MegaMoeImpl::INT_CACHELINE, 1);
        DataSyncBarrier<MemDsbT::ALL>();
    }
    PipeBarrier<PIPE_ALL>();
}

template <class QuantFn>
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void PrepareSharedDyInputImpl(const MegaMoeSharedBF16::SharedBF16Args& s,
                                                MegaMoeTrainTimerDevice* timer_,
                                                uint32_t worker, uint32_t workers,
                                                const QuantFn& TokenQuantRows);

template <class QuantFn, class PublishFn>
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void PrepareSharedRestInputsImpl(const MegaMoeSharedBF16::SharedBF16Args& s,
                                                   MegaMoeTrainTimerDevice* timer_,
                                                   uint32_t worker, uint32_t workers,
                                                   const QuantFn& TokenQuantRows,
                                                   const PublishFn& publishSharedVector);

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::PrepareSharedGradientInputs()
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    const auto quantSharedRows = [&](uint64_t source, uint64_t q, uint64_t scale, uint32_t width,
                                     uint32_t w, uint32_t ws, uint32_t rows, uint32_t firstRow,
                                     uint32_t paddedBefore, uint32_t pitch) __aicore__ {
        TokenQuantRows(source, q, scale, width, w, ws, rows, firstRow, paddedBefore, pitch);
    };
    const auto publishSharedVector = [&](uint32_t value) __aicore__ {
        PublishFlag(SHARED_VECTOR, 0, worker, value);
    };
    PrepareSharedDyInputImpl(a.shared, timer_, worker, workers, quantSharedRows);
    PrepareSharedRestInputsImpl(a.shared, timer_, worker, workers, quantSharedRows, publishSharedVector);
}

template <class QuantFn>
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void PrepareSharedDyInputImpl(const MegaMoeSharedBF16::SharedBF16Args& s,
                                                MegaMoeTrainTimerDevice* timer_,
                                                uint32_t worker, uint32_t workers,
                                                const QuantFn& TokenQuantRows)
{
    if (s.quantizeBackwardTokens) {
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_SHARED_TOKEN_QUANT, 0, 0, s.m);
        // The shared dHp uses H-axis dY, so this work can run while the
        // Cubes compute dHp. The final SHARED_VECTOR value publishes the token operands.
        const uint32_t dyPad = (s.m + 63) / 64 * 64;
        const uint32_t dyPitch = MegaMoeTrainW8A8::SharedTokenPitch(dyPad, s.quantizeBackwardTokens);
        TokenQuantRows(s.dy, s.mxDyToken.data, s.mxDyToken.scale, s.h, worker, workers, s.m, 0, 0, dyPitch);
        PipeBarrier<PIPE_ALL>();
    }
}

template <class QuantFn, class PublishFn>
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void PrepareSharedRestInputsImpl(const MegaMoeSharedBF16::SharedBF16Args& s,
                                                   MegaMoeTrainTimerDevice* timer_,
                                                   uint32_t worker, uint32_t workers,
                                                   const QuantFn& TokenQuantRows,
                                                   const PublishFn& publishSharedVector)
{
    const bool sharedMx = MegaMoeFlexTrain::kOnly || s.mxDy.data;
    const uint32_t groupRows = sharedMx ? MegaMoeImpl::kMxSharedBackwardRows : MegaMoeImpl::kBf16SharedDownRows;
    const uint32_t groups = (s.m + groupRows - 1) / groupRows, columns = (s.f + 255) / 256;
    auto* dhp = reinterpret_cast<__gm__ int32_t*>(s.waveFlags);
    auto* dz = dhp + groups * MegaMoeImpl::INT_CACHELINE;
    const uint64_t size = uint64_t(s.m) * s.f;
    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_SHARED_SWIGLU);
    for (uint32_t group = 0; group < groups; ++group) {
        MegaMoeImpl::WaitUntilGmFlagAtLeast(dhp + group * MegaMoeImpl::INT_CACHELINE, columns);
        const uint64_t begin = uint64_t(group) * groupRows * s.f;
        const uint64_t end = begin + uint64_t(groupRows) * s.f;
        const uint64_t groupEnd = end < size ? end : size;
        const uint32_t blocks = (groupEnd - begin + 1023) / 1024;
        const uint64_t ownBegin = begin + uint64_t(blocks * worker / workers) * 1024;
        const uint64_t roundedEnd = begin + uint64_t(blocks * (worker + 1) / workers) * 1024;
        const uint64_t ownEnd = roundedEnd < groupEnd ? roundedEnd : groupEnd;
        if (ownBegin < ownEnd) {
            const uint32_t rows = (groupEnd - begin) / s.f;
            MegaMoeTrainTimerPassiveScope activation(timer_, MegaMoeTrainTimer::AIV_BW_SWIGLU_GRAD, 0,
                                                    group * groupRows, rows, UINT32_MAX, groupRows, 256, 0, 0, 0x4100);
            if (sharedMx) {
                if (MegaMoeFlexTrain::kOnly || ((ownEnd - ownBegin) % 256U == 0U && s.f % 32U == 0U)) {
                    MegaMoeSharedBF16::ActivationBackwardAndQuantize(s, ownBegin, ownEnd);
                } else {
                    MegaMoeSharedBF16::Activation<true, true>(s, 0, 1, ownEnd, ownBegin);
                }
            } else {
                MegaMoeSharedBF16::Activation<true>(s, ownBegin / 1024, 1, ownEnd);
            }
        }
        SyncFunc<HardEvent::MTE3_S>();
        DataSyncBarrier<MemDsbT::ALL>();
        AscendC::AtomicAdd(dz + group * MegaMoeImpl::INT_CACHELINE, 1);
        DataSyncBarrier<MemDsbT::ALL>();
    }
    if (sharedMx) {
        // Token-axis scales can span producers. Feature-axis dX can already consume ready rows.
        MegaMoeImpl::WaitUntilGmFlagAtLeast(dz + (groups - 1) * MegaMoeImpl::INT_CACHELINE, workers);
        const uint32_t pad = (s.m + 63) / 64 * 64;
        const uint32_t pitch = MegaMoeTrainW8A8::SharedTokenPitch(pad, s.quantizeBackwardTokens);
        if (s.savedGateUp) {
            TokenQuantRows(s.activation, s.mxActivationToken.data, s.mxActivationToken.scale, s.f, worker, workers,
                           s.m, 0, 0, pitch);
        } else {
            MegaMoeSharedBF16::SharedTokenQuantActivationFp32(s, worker, workers);
        }
        // Release shared dW2 before converting dZ. Idle lanes also publish both stages.
        publishSharedVector(1U);
        // dW2 only consumes dY and activation. X is needed by dW1, which
        // waits for kTokenDzReady from every worker, including empty lanes.
        if (s.quantizeBackwardTokens) {
            TokenQuantRows(s.x, s.mxXToken.data, s.mxXToken.scale, s.h, worker, workers, s.m, 0, 0, pitch);
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t i = 0; i < 2; ++i) {
            auto dst = MegaMoeSharedBF16::Offset(s.mxDzToken, uint64_t(i) * s.f * pitch);
            TokenQuantRows(s.dz + uint64_t(i) * size * 2, dst.data, dst.scale, s.f, worker, workers, s.m, 0, 0, pitch);
        }
    }
    const uint32_t complete = sharedMx ? MegaMoeSharedBF16::kTokenDzReady : 1U;
    publishSharedVector(complete);
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::ComputeStreamedSharedGradients(KernelGemm* sharedGemm)
{
    const auto& s = a.shared;
    const uint32_t workers = GetBlockNum(), core = GetBlockIdx();
    const bool sharedMx = MegaMoeFlexTrain::kOnly || s.mxDy.data;
    const uint32_t groupRows = sharedMx ? MegaMoeImpl::kMxSharedBackwardRows : MegaMoeImpl::kBf16SharedDownRows;
    const uint32_t groups = (s.m + groupRows - 1) / groupRows, columns = (s.h + 255) / 256;
    auto* ready = reinterpret_cast<__gm__ int32_t*>(s.waveFlags) + groups * MegaMoeImpl::INT_CACHELINE;
    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_GRADS);
    if (sharedMx) {
        const auto dz0 = s.mxDz;
        const auto wt0 = s.mxW1T;
        auto p0 = MakeParams(Addr(dz0.data), Addr(wt0.data), Addr(dz0.scale), Addr(wt0.scale),
                                   Addr(s.dxGate), s.m, s.h, s.f);
        const auto dz1 = MegaMoeSharedBF16::Offset(s.mxDz, uint64_t(s.m) * s.f);
        const auto wt1 = MegaMoeSharedBF16::DxWeight(s, 1U);
        auto p1 = MakeParams(Addr(dz1.data), Addr(wt1.data), Addr(dz1.scale), Addr(wt1.scale),
                                   Addr(s.dxGate), s.m, s.h, s.f);
        if (s.interleavedDgrad) {
            p0.layoutB = p1.layoutB = tla::MakeLayout<Data, Col>(2U * s.f, s.h);
            p0.layoutMxScaleB = p1.layoutMxScaleB = tla::MakeMxScaleLayout<Scale, Col, true>(s.f / 16U, s.h);
        }
        // Ready covers both dZ planes and their scales. One core accumulates
        // the two K segments in a single L0C tile before writing dxGate.
        const uint32_t totalDxTiles = groups * columns;
        const bool swizzleSharedDx = groups >= 4U && columns > 8U;
        const auto dxCoord = [&](uint32_t linearJob, uint32_t& outRow, uint32_t& outCol) __aicore__ {
            if (swizzleSharedDx) {
                const auto c = SwizzleWeightTile(linearJob, groups, columns);
                outRow = c.m;
                outCol = c.n;
            } else {
                outRow = linearJob / columns;
                outCol = linearJob % columns;
            }
        };
        uint32_t waitedRow = 0U;
        for (uint32_t job = core; job < totalDxTiles; job += workers) {
            uint32_t row = 0U, col = 0U;
            dxCoord(job, row, col);
            if (row + 1U > waitedRow) {
                sharedGemm->PrefetchNext(p0, job, row, col, false, true);
                for (uint32_t r = waitedRow; r <= row; ++r) {
                    MegaMoeImpl::WaitUntilGmFlagAtLeast(ready + r * MegaMoeImpl::INT_CACHELINE, workers);
                }
                waitedRow = row + 1U;
            }
            const uint32_t left = s.m - row * 256, rows = left < 256 ? left : 256;
            MegaMoeTrainTimerPassiveScope group(timer_, MegaMoeTrainTimer::AIC_BW_DX, 0, row * 256, rows, col,
                                                256, 256, 0, 0, 0x4110);
            // [2,M,F] and [2,H,F] are separate planes, not rows of width 2F.
            for (uint32_t plane = 0; plane < 2U; ++plane) {
                sharedGemm->Run(plane ? p1 : p0, job, row, col, 0xffffffffU, false, false, true,
                                plane ? MxKSegment::Last : MxKSegment::First);
                if (plane == 0U) {
                    sharedGemm->PrefetchNext(p1, job, row, col, false, true, true);
                } else {
                    const uint32_t next = job + workers;
                    if (next < totalDxTiles) {
                        uint32_t nextRow = 0U, nextCol = 0U;
                        dxCoord(next, nextRow, nextCol);
                        sharedGemm->PrefetchNext(p0, next, nextRow, nextCol, false, true,
                                               nextRow + 1U <= waitedRow);
                    }
                }
            }
        }
    } else {
        for (uint32_t side = 0; side < 2; ++side) {
            MegaMoeSharedBF16::Matmul<Row, Row, true, false, true>(
                *cubeResource_, s.dz + uint64_t(side) * s.m * s.f * 2,
                s.w1 + uint64_t(side) * s.f * s.h * 2, side ? s.dxUp : s.dxGate, s.m, s.h, s.f, ready, workers);
        }
    }
    // Physical MTE uses the routed dHp waits to execute the three full-K shared dW projections.
    if (borrowShared_) return;
    // MX dW2 needs activation, not dZ. The GEMM path checks the second release before dW1.
    WaitWorkers(SHARED_VECTOR, 0, workers);
    // Weight gradients still reduce the complete token axis.
    if (sharedMx) {
        auto* vectorReady = reinterpret_cast<__gm__ int32_t*>(FlagAddress(SHARED_VECTOR, 0, 0));
        MegaMoeSharedBF16::BackwardGradientsWithGemm<true>(s, *sharedGemm, nullptr, vectorReady);
    } else {
        MegaMoeSharedBF16::BackwardGradients<true>(s, *cubeResource_, nullptr);
    }
}

#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
static constexpr uint32_t kBackwardMaxQpsPerOwnerNode = 4U;
static constexpr uint32_t kBackwardMaxQpsPerOwnerNodeSmallWorld = 8U;
static constexpr uint32_t kBackwardMaxQpsPerOwnerSingle = 24U;

__aicore__ inline uint32_t BackwardReplicaOwnerCap(const TrainParams& a, uint32_t weightWorkers)
{
    const bool multiNode = (a.ranksPerNode > 1U && a.world > a.ranksPerNode);
    const uint32_t nodeLimit =
        a.world <= 32U ? kBackwardMaxQpsPerOwnerNodeSmallWorld : kBackwardMaxQpsPerOwnerNode;
    const uint32_t limit = multiNode ? nodeLimit : kBackwardMaxQpsPerOwnerSingle;
    return weightWorkers < limit ? weightWorkers : limit;
}

__aicore__ inline bool BackwardReplicaWorkerActive(const TrainParams& a, uint32_t owner,
                                                   uint32_t worker, uint32_t weightWorkers,
                                                   uint32_t& activeWorker, uint32_t& activeWorkers)
{
    const uint32_t cap = BackwardReplicaOwnerCap(a, weightWorkers);
    const uint32_t firstW = (owner * cap) % weightWorkers;
    activeWorker = (worker + weightWorkers - firstW) % weightWorkers;
    activeWorkers = cap;
    return activeWorker < cap;
}

__aicore__ inline void PublishBackwardReplicaPeerLines(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    uint32_t w1MteSlots, uint32_t matrix, uint32_t targetPeer, uint32_t weightWorkers,
    uint32_t skipSlotsMask = 0U)
{
    using namespace MegaMoeBalance;
    const uint32_t worker = GetBlockIdx() / 2U;
    const uint32_t home = static_cast<uint32_t>(replica.desc[kHomeExperts]);
    const uint32_t slots = static_cast<uint32_t>(replica.desc[kPhysicalExperts]);
    const int32_t readyStripes = static_cast<int32_t>((matrix ? a.ffn : a.hidden) / 256U);
    for (uint32_t slot = home; slot < slots; ++slot) {
        if (skipSlotsMask & (1U << (slot - home))) continue;
        // Never publish a later slot's MTE stripes on retirement of the first GET.
        if (!matrix && (w1MteSlots & (1U << (slot - home)))) continue;
        const int32_t expert = ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(a.balanceMap) +
                                                  uint64_t(a.rank) * slots + slot);
        if (expert < 0) continue;
        const uint32_t owner = static_cast<uint32_t>(expert) / home;
        if (owner != targetPeer) continue;
        uint32_t activeWorker = 0U, activeWorkers = 1U;
        if (!BackwardReplicaWorkerActive(a, owner, worker, weightWorkers, activeWorker, activeWorkers)) continue;
        for (uint32_t line = activeWorker; line < GetBlockNum(); line += activeWorkers) {
            WriteGmByPassDCache(replica.Line(matrix, slot, line), readyStripes);
        }
    }
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void SubmitBackwardReplicaGetHelper(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    MegaMoeTrainTimerDevice* timer, uint32_t w1MteSlots,
    uint32_t matrix, uint32_t targetPeer, uint32_t weightWorkers,
    uint64_t skipPeersLo, uint64_t skipPeersHi,
    uint64_t& peerMaskLo, uint64_t& peerMaskHi,
    uint32_t skipSlotsMask = 0U)
{
    using namespace MegaMoeBalance;
    const uint32_t worker = GetBlockIdx() / 2U;
    if (worker >= weightWorkers) return;
    const uint32_t home = static_cast<uint32_t>(replica.desc[kHomeExperts]);
    const uint32_t slots = static_cast<uint32_t>(replica.desc[kPhysicalExperts]);
    const uint32_t depth = matrix ? a.hidden : 2U * a.ffn;
    const uint32_t rows = matrix ? a.ffn : a.hidden;
    const uint64_t plane = uint64_t(rows) * depth;
    const uint32_t qp = GetBlockNum() + worker;
    GM_ADDR dstBaseData = reinterpret_cast<GM_ADDR>(matrix ? a.w2b : a.w1b);
    GM_ADDR dstBaseScale = reinterpret_cast<GM_ADDR>(matrix ? a.s2b : a.s1b);
    const int32_t readyStripes = static_cast<int32_t>(rows / 256U);
    PipeBarrier<PIPE_ALL>();
    LocalTensor<uint8_t> wqe{TPosition::VECIN, 0, 512};
    auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr());
    for (uint32_t slot = home; slot < slots; ++slot) {
        if (skipSlotsMask & (1U << (slot - home))) continue;
        if (!matrix && (w1MteSlots & (1U << (slot - home)))) continue;
        const int32_t expert = ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(a.balanceMap) +
                                                  uint64_t(a.rank) * slots + slot);
        if (expert < 0) continue;
        const uint32_t owner = static_cast<uint32_t>(expert) / home;
        if (targetPeer != UINT32_MAX && owner != targetPeer) continue;
        if (targetPeer == UINT32_MAX && owner != a.rank) {
            const uint64_t bit = 1ULL << (owner & 63U);
            if ((owner < 64U ? skipPeersLo : skipPeersHi) & bit) continue;
        }
        const auto source = replica.WeightSource(matrix, static_cast<uint32_t>(expert), plane);
        const uint64_t dstOffset = uint64_t(slot - replica.weightSlotBase) * plane;
        if (owner == a.rank) {
            GM_ADDR localData = reinterpret_cast<GM_ADDR>(aclshmem_ptr(source.data, static_cast<int>(owner)));
            GM_ADDR localScale = reinterpret_cast<GM_ADDR>(aclshmem_ptr(source.scale, static_cast<int>(owner)));
            LocalTensor<uint8_t> ubBuf{TPosition::VECIN, 1024U, 32U * 1024U};
            const uint32_t dataBlocks = static_cast<uint32_t>(plane / 32U);
            const uint32_t dBase = dataBlocks / weightWorkers, dExtra = dataBlocks % weightWorkers;
            const uint64_t dOff = (uint64_t(worker) * dBase + (worker < dExtra ? worker : dExtra)) * 32U;
            const uint64_t dCnt = (dBase + uint32_t(worker < dExtra)) * 32U;
            if (dCnt) MegaMoeImpl::CopyContiguous(dstBaseData + dstOffset + dOff, localData + dOff, dCnt, 0, 1, ubBuf);
            const uint32_t sBlocks = static_cast<uint32_t>(plane / 1024U);
            const uint32_t sBase = sBlocks / weightWorkers, sExtra = sBlocks % weightWorkers;
            const uint64_t sOff = (uint64_t(worker) * sBase + (worker < sExtra ? worker : sExtra)) * 32U;
            const uint64_t sCnt = (sBase + uint32_t(worker < sExtra)) * 32U;
            if (sCnt) MegaMoeImpl::CopyContiguous(dstBaseScale + dstOffset / 32U + sOff, localScale + sOff, sCnt, 0, 1, ubBuf);
            SyncFunc<HardEvent::MTE3_S>();
            DataSyncBarrier<MemDsbT::ALL>();
            for (uint32_t line = worker; line < GetBlockNum(); line += weightWorkers) {
                WriteGmByPassDCache(replica.Line(matrix, slot, line), readyStripes);
            }
            DataSyncBarrier<MemDsbT::ALL>();
            continue;
        }
        // Task 5 note: backward node-shared W1_T/W2_T pull cannot safely resolve a
        // node leader's replica weight buffers via aclshmem_ptr because a.w1b/a.s1b/
        // a.w2b/a.s2b are caller-provided non-symmetric torch::Tensor inputs (only the
        // owner's home weights in replica.desc[kSymW1..kSymS2] are SHMEM-symmetric).
        // Cleanly fall back to direct cross-node UDMA GET capped at
        // kBackwardMaxQpsPerOwnerNode = 4 QPs per owner per rank.
        const bool multiNode = (a.ranksPerNode > 1U && a.world > a.ranksPerNode);
        const uint32_t cap = BackwardReplicaOwnerCap(a, weightWorkers);
        const uint32_t firstW = (owner * cap) % weightWorkers;
        uint32_t activeWorker = 0U, activeWorkers = 1U;
        if (!BackwardReplicaWorkerActive(a, owner, worker, weightWorkers, activeWorker, activeWorkers)) continue;
        for (uint32_t row = 0; row < rows; row += 256U) {
            MegaMoeTrainTimerPassiveScope transfer(timer, matrix ? MegaMoeTrainTimer::AIV_REPLICA_W2
                                                                 : MegaMoeTrainTimer::AIV_REPLICA_W1,
                                                   slot, row, 256, qp, 256, 256, depth, depth, 0x4721U, owner);
            aclshmemx_submit_state_t batch{};
            const auto get = [&](GM_ADDR dst, GM_ADDR src, uint32_t bytes, bool submit) __aicore__ {
                const auto s = MegaMoeTrainW8A8::WeightedUdmaSlice(
                    bytes, activeWorker, activeWorkers, firstW, weightWorkers, GetBlockNum(), multiNode);
                if (submit) {
                    aclshmemx_udma_qp_get_nbi<uint8_t>(dst + s.offset, src + s.offset, scratch, s.bytes, owner, qp,
                                                       EVENT_ID7, aclshmemx_submit_t(batch));
                } else {
                    aclshmemx_udma_qp_get_nbi<uint8_t>(dst + s.offset, src + s.offset, scratch, s.bytes, owner, qp,
                                                       EVENT_ID7, aclshmemx_defer_t(batch));
                }
            };
            const uint64_t off = uint64_t(row) * depth;
            get(dstBaseData + dstOffset + off, source.data + off, 256U * depth, false);
            get(dstBaseScale + (dstOffset + off) / 32U, source.scale + off / 32U, 8U * depth, true);
        }
        if (owner < 64U) peerMaskLo |= (1ULL << owner);
        else peerMaskHi |= (1ULL << (owner - 64U));
    }
    PipeBarrier<PIPE_ALL>();
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void SubmitTwoLevelWeightGet(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    const MegaMoeBalance::GradientTiles& gt, MegaMoeTrainTimerDevice* timer,
    uint32_t matrix, uint32_t repMask, uint32_t weightWorkers, uint32_t cap)
{
    using namespace MegaMoeBalance;
    if (!repMask || !cap) return;
    const uint32_t worker = GetBlockIdx() / 2U;
    if (worker >= weightWorkers) return;
    const uint32_t home = static_cast<uint32_t>(replica.desc[kHomeExperts]);
    const uint32_t slots = static_cast<uint32_t>(replica.desc[kPhysicalExperts]);
    const uint32_t depth = matrix ? a.hidden : 2U * a.ffn;
    const uint32_t rows = matrix ? a.ffn : a.hidden;
    const uint64_t plane = uint64_t(rows) * depth;
    const uint64_t stageOff = matrix ? 0ULL : TwoLevelW2StageBytes(a);
    const uint32_t qp = GetBlockNum() + worker;
    PipeBarrier<PIPE_ALL>();
    LocalTensor<uint8_t> wqe{TPosition::VECIN, 0, 512};
    auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr());
    for (uint32_t slot = home; slot < slots; ++slot) {
        if (!(repMask & (1U << (slot - home)))) continue;
        const int32_t expert = ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(a.balanceMap) +
                                                  uint64_t(a.rank) * slots + slot);
        if (expert < 0) continue;
        const uint32_t owner = static_cast<uint32_t>(expert) / home;
        if (matrix == 1U && worker == 0U) {
            WriteGmByPassDCache(TwoLevelActiveFlag(gt, a.rank, slot), a.balanceEpoch);
            DataSyncBarrier<MemDsbT::ALL>();
        }
        const uint32_t firstW = (owner * cap) % weightWorkers;
        const uint32_t activeWorker = (worker + weightWorkers - firstW) % weightWorkers;
        if (activeWorker >= cap) continue;
        const auto source = replica.WeightSource(matrix, static_cast<uint32_t>(expert), plane);
        GM_ADDR dstStage = gt.Partial(a.rank, slot, 0U) + stageOff;
        for (uint32_t row = 0U; row < rows; row += 256U) {
            MegaMoeTrainTimerPassiveScope transfer(timer, matrix ? MegaMoeTrainTimer::AIV_REPLICA_W2
                                                                 : MegaMoeTrainTimer::AIV_REPLICA_W1,
                                                   slot, row, 256, qp, 256, 256, depth, depth, 0x4723U, owner);
            aclshmemx_submit_state_t batch{};
            const auto get = [&](GM_ADDR dst, GM_ADDR src, uint32_t bytes, bool submit) __aicore__ {
                const auto s = MegaMoeTrainW8A8::WeightedUdmaSlice(
                    bytes, activeWorker, cap, firstW, weightWorkers, GetBlockNum(), true);
                if (submit) {
                    aclshmemx_udma_qp_get_nbi<uint8_t>(dst + s.offset, src + s.offset, scratch, s.bytes, owner, qp,
                                                       EVENT_ID7, aclshmemx_submit_t(batch));
                } else {
                    aclshmemx_udma_qp_get_nbi<uint8_t>(dst + s.offset, src + s.offset, scratch, s.bytes, owner, qp,
                                                       EVENT_ID7, aclshmemx_defer_t(batch));
                }
            };
            const uint64_t off = uint64_t(row) * depth;
            get(dstStage + off, source.data + off, 256U * depth, false);
            get(dstStage + plane + off / 32U, source.scale + off / 32U, 8U * depth, true);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void RetireTwoLevelWeightGet(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    const MegaMoeBalance::GradientTiles& gt, MegaMoeTrainTimerDevice* timer,
    uint32_t matrix, uint32_t repMask, uint32_t weightWorkers, uint32_t cap)
{
    using namespace MegaMoeBalance;
    if (!repMask || !cap) return;
    const uint32_t worker = GetBlockIdx() / 2U;
    if (worker >= weightWorkers) return;
    const uint32_t home = static_cast<uint32_t>(replica.desc[kHomeExperts]);
    const uint32_t slots = static_cast<uint32_t>(replica.desc[kPhysicalExperts]);
    const uint32_t qp = GetBlockNum() + worker;
    MegaMoeTrainTimerPassiveScope scope(timer, matrix ? MegaMoeTrainTimer::AIV_REPLICA_W2
                                                      : MegaMoeTrainTimer::AIV_REPLICA_W1,
                                        0, 0, 1, qp, 0, 0, 0, 0, 0x4724U);
    for (uint32_t slot = home; slot < slots; ++slot) {
        if (!(repMask & (1U << (slot - home)))) continue;
        const int32_t expert = ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(a.balanceMap) +
                                                  uint64_t(a.rank) * slots + slot);
        if (expert < 0) continue;
        const uint32_t owner = static_cast<uint32_t>(expert) / home;
        const uint32_t firstW = (owner * cap) % weightWorkers;
        const uint32_t activeWorker = (worker + weightWorkers - firstW) % weightWorkers;
        if (activeWorker >= cap) continue;
        aclshmemx_udma_qp_quiet(static_cast<int>(owner), qp);
        DataSyncBarrier<MemDsbT::ALL>();
        __gm__ uint64_t* readyFlag = matrix ? TwoLevelW2ReadyFlag(gt, a.rank, slot, activeWorker)
                                            : TwoLevelW1ReadyFlag(gt, a.rank, slot, activeWorker);
        WriteGmByPassDCache(readyFlag, a.balanceEpoch);
        DataSyncBarrier<MemDsbT::ALL>();
    }
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FinishTwoLevelWeightCopy(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    const MegaMoeBalance::GradientTiles& gt, uint32_t matrix, uint32_t allMask,
    uint32_t cap, uint32_t worker, uint32_t workers)
{
    using namespace MegaMoeBalance;
    if (!allMask || !cap) return;
    const uint32_t home = static_cast<uint32_t>(replica.desc[kHomeExperts]);
    const uint32_t slots = static_cast<uint32_t>(replica.desc[kPhysicalExperts]);
    for (uint32_t s = home; s < slots; ++s) {
        if (!(allMask & (1U << (s - home)))) continue;
        TwoLevelWeightGroup grp{};
        if (!FindTwoLevelWeightGroup(a, replica, gt, s, grp)) continue;
        for (uint32_t c = 0U; c < cap; ++c) {
            __gm__ uint64_t* fl = matrix ? TwoLevelW2ReadyFlag(gt, grp.repRank, grp.repSlot, c)
                                         : TwoLevelW1ReadyFlag(gt, grp.repRank, grp.repSlot, c);
            while (ReadGmByPassDCache(fl) != a.balanceEpoch) {
                const uint64_t t0 = GetSystemCycle();
                while (GetSystemCycle() - t0 < 64ULL) {}
            }
        }
        DataSyncBarrier<MemDsbT::ALL>();
        CopyTwoLevelWeightSlice(a, replica, gt, matrix, s, grp, worker, workers);
        if (matrix == 0U && worker == 0U) {
            const uint32_t rW1 = a.hidden / 256U;
            const uint32_t rW2 = a.ffn / 256U;
            while (!replica.AllStripesReady(0U, s, rW1) || !replica.AllStripesReady(1U, s, rW2)) {
                const uint64_t t0 = GetSystemCycle();
                while (GetSystemCycle() - t0 < 64ULL) {}
            }
            DataSyncBarrier<MemDsbT::ALL>();
            WriteGmByPassDCache(TwoLevelSibDoneFlag(gt, grp.repRank, grp.repSlot, grp.myIdx), a.balanceEpoch);
            DataSyncBarrier<MemDsbT::ALL>();
        }
    }
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void RetireBackwardReplicaGetImpl(
    const TrainParams& a, const MegaMoeBalance::MxReplica& replica,
    MegaMoeTrainTimerDevice* timer, uint32_t w1MteSlots,
    uint32_t matrix, uint32_t weightWorkers,
    uint64_t& peerMaskLo, uint64_t& peerMaskHi,
    bool chainW1, uint64_t& chainedW1Lo, uint64_t& chainedW1Hi,
    uint64_t& w1PeersLo, uint64_t& w1PeersHi,
    uint32_t skipSlotsMask = 0U)
{
    const bool hasPeers = (peerMaskLo != 0ULL || peerMaskHi != 0ULL);
    if (!hasPeers) return;
    const uint32_t worker = GetBlockIdx() / 2U;
    if (worker >= weightWorkers) return;
    const uint32_t qp = GetBlockNum() + worker;
    const auto retireWord = [&](uint64_t& mask, uint32_t basePeer) __aicore__ {
        while (mask != 0ULL) {
            const uint32_t peer = basePeer + static_cast<uint32_t>(__builtin_ctzll(mask));
            aclshmemx_udma_qp_quiet(static_cast<int>(peer), qp);
            DataSyncBarrier<MemDsbT::ALL>();
            PublishBackwardReplicaPeerLines(a, replica, w1MteSlots, matrix, peer, weightWorkers, skipSlotsMask);
            DataSyncBarrier<MemDsbT::ALL>();
            if (chainW1) {
                SubmitBackwardReplicaGetHelper(a, replica, timer, w1MteSlots,
                                               0U, peer, weightWorkers,
                                               0ULL, 0ULL, w1PeersLo, w1PeersHi, skipSlotsMask);
                if (peer < 64U) chainedW1Lo |= (1ULL << peer);
                else chainedW1Hi |= (1ULL << (peer - 64U));
            }
            mask &= mask - 1ULL;
        }
    };
    MegaMoeTrainTimerPassiveScope scope(timer, matrix ? MegaMoeTrainTimer::AIV_REPLICA_W2
                                                      : MegaMoeTrainTimer::AIV_REPLICA_W1,
                                        0, 0, 1, qp, 0, 0, 0, 0, 0x4722U);
    retireWord(peerMaskLo, 0U);
    retireWord(peerMaskHi, 64U);
}

__aicore__ inline uint32_t FusedTrain::BackwardReplicaWeightWorkers(bool w2Only)
{
    if (!a.balanceMap || !replica_.desc || replica_.OwnerPush() ||
        !replica_.desc[MegaMoeBalance::kStagedUdmaPull] ||
        !(a.udmaStages & MegaMoeTransport::BackwardDispatch) ||
        a.world > 128U || (a.hidden % 256U) != 0U || (a.ffn % 256U) != 0U ||
        a.hidden < 256U || a.ffn < 256U) {
        return 0U;
    }
    const uint32_t blockNum = GetBlockNum();
    const uint32_t totalQps = aclshmemi_udma_qp_info_fetch()->qp_num;
    if (totalQps <= blockNum) return 0U;
    const uint32_t home = static_cast<uint32_t>(replica_.desc[MegaMoeBalance::kHomeExperts]);
    const uint32_t phys = static_cast<uint32_t>(replica_.desc[MegaMoeBalance::kPhysicalExperts]);
    const uint32_t slots = phys - home;
    const uint32_t maxRows = a.hidden > a.ffn ? a.hidden : a.ffn;
    const uint32_t wqesPerSlot = 2U * ((maxRows + 255U) / 256U);
    if (uint64_t(slots) * wqesPerSlot >= shm::UDMA_SQ_BASKBLK_CNT / 4U) return 0U;
    // W2.T must make the same choice on both lanes. Do not touch the W1.T slot mask here.
    if (w2Only) {
        const uint32_t avail = totalQps - blockNum;
        return avail < blockNum ? avail : blockNum;
    }
    // W1.T uses a 32-bit per-slot MTE fallback mask. Wider EP2/4 layouts
    // may still use W2.T GET, which has no such mask.
    if (slots > 32U) return 0U;
    // On multi-node runs with sufficient SQ budget, keep same-owner duplicate
    // replica slots on the capped per-owner UDMA GET window instead of routing
    // them to cross-node MTE PullW1Chunk.
    const bool multiNode = (a.ranksPerNode > 1U && a.world > a.ranksPerNode);
    const bool keepSameOwnerOnUdma =
        multiNode && (2ULL * uint64_t(slots) * wqesPerSlot < shm::UDMA_SQ_BASKBLK_CNT / 4U);
    if (!keepSameOwnerOnUdma) {
        // Keep at most one W1.T GET stream per owner while ReplaySourceRows is active.
        // Later slots on the same link use PullW1Chunk during dHp waits.
        // Physical slot order is also the AIC's visit order for guest experts.
        uint64_t seenOwnerLo = 0ULL;
        uint64_t seenOwnerHi = 0ULL;
        for (uint32_t slot = home; slot < phys; ++slot) {
            const int32_t expert = I32(a.balanceMap, uint64_t(a.rank) * phys + slot);
            if (expert < 0) continue;
            const uint32_t owner = static_cast<uint32_t>(expert) / home;
            const uint64_t bit = 1ULL << (owner & 63U);
            if ((owner < 64U ? seenOwnerLo : seenOwnerHi) & bit) {
                if (!readyGrad_ || !(a.backwardTransportFlags & kMixedW1Pull)) return 0U;
                w1MteSlots_ |= 1U << (slot - home);
            }
            if (owner < 64U) seenOwnerLo |= bit;
            else seenOwnerHi |= bit;
        }
    }
    const uint32_t spare = totalQps - blockNum;
    return spare < blockNum ? spare : blockNum;
}

__aicore__ inline void FusedTrain::SubmitBackwardReplicaGet(uint32_t matrix, uint32_t weightWorkers,
                                                            uint64_t& peerMaskLo, uint64_t& peerMaskHi)
{
    SubmitBackwardReplicaGetHelper(a, replica_, timer_, w1MteSlots_,
                                   matrix, UINT32_MAX, weightWorkers,
                                   0ULL, 0ULL, peerMaskLo, peerMaskHi);
}

__aicore__ inline void FusedTrain::RetireBackwardReplicaGet(uint32_t matrix, uint32_t weightWorkers,
                                                            uint64_t& peerMaskLo, uint64_t& peerMaskHi)
{
    uint64_t unusedChainedLo = 0ULL, unusedChainedHi = 0ULL;
    uint64_t unusedW1Lo = 0ULL, unusedW1Hi = 0ULL;
    RetireBackwardReplicaGetImpl(a, replica_, timer_, w1MteSlots_,
                                 matrix, weightWorkers, peerMaskLo, peerMaskHi,
                                 false, unusedChainedLo, unusedChainedHi,
                                 unusedW1Lo, unusedW1Hi);
}
#endif

#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void RunOwnerNodeHelperImpl(
    const TrainParams& a,
    const PeerLayout& peer,
    const MegaMoeBalance::GradientTiles& gradientTiles_,
    MegaMoeBalance::GradientTiles::OwnerDrain& drain,
    uint32_t perWorkerCap,
    uint32_t udmaQp)
{
    const uint32_t vCore = GetBlockIdx();
    const uint32_t vCores = GetBlockNum() * 2U;
    const auto peerPtr = [&](uint32_t rankId, uint64_t off) __aicore__ -> GM_ADDR {
        return reinterpret_cast<GM_ADDR>(
            ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(a.peers) + rankId) + off);
    };
    AscendC::SyncAll<true>();
    for (uint32_t i = vCore; i < MegaMoeBalance::kNodeHelperXqLinesEnd; i += vCores) {
        WriteGmByPassDCache(
            reinterpret_cast<__gm__ uint64_t*>(peerPtr(a.rank, peer.xq + uint64_t(i) * 64ULL)),
            uint64_t{0});
    }
    DataSyncBarrier<MemDsbT::ALL>();
    AscendC::SyncAll<true>();
    if (vCore == 0U) {
        const uint32_t rpn = a.ranksPerNode;
        const uint32_t nodeBegin = (a.rank / rpn) * rpn;
        const uint32_t nodeEnd = (nodeBegin + rpn < a.world) ? (nodeBegin + rpn) : a.world;
        uint32_t owners[MegaMoeBalance::kMaxNodeSibs]{};
        uint32_t ownerCount = 0U;
        uint32_t myOrdinal = 0U;
        for (uint32_t p = nodeBegin; p < nodeEnd; ++p) {
            if (p == a.rank) continue;
            if (peerPtr(p, 0ULL) == nullptr) continue;
            __gm__ uint64_t* pBase = reinterpret_cast<__gm__ uint64_t*>(peerPtr(p, peer.ownerNode));
            const uint64_t st =
                ReadGmByPassDCache(pBase + MegaMoeBalance::kNodeOwnerStateLine * MegaMoeBalance::kEpochLineWords);
            if ((st & 3ULL) != MegaMoeBalance::kNodeStateClosed) {
                if (ownerCount < MegaMoeBalance::kMaxNodeSibs) owners[ownerCount++] = p;
            } else if (p < a.rank) {
                ++myOrdinal;
            }
        }
        uint64_t bcastVal = 0ULL;
        if (ownerCount > 0U) {
            uint32_t chosen = owners[myOrdinal % ownerCount];
            __gm__ uint64_t* oBase = reinterpret_cast<__gm__ uint64_t*>(peerPtr(chosen, peer.ownerNode));
            __gm__ uint64_t* oStatePtr = oBase + MegaMoeBalance::kNodeOwnerStateLine * MegaMoeBalance::kEpochLineWords;
            uint64_t st = 0ULL;
            while ((st = ReadGmByPassDCache(oStatePtr)) == MegaMoeBalance::kNodeStateInit) {}
            if ((st & 3ULL) == MegaMoeBalance::kNodeStateClosed) {
                for (uint32_t attempt = 1U; attempt < ownerCount; ++attempt) {
                    const uint32_t cand = owners[(myOrdinal + attempt) % ownerCount];
                    __gm__ uint64_t* cBase = reinterpret_cast<__gm__ uint64_t*>(peerPtr(cand, peer.ownerNode));
                    __gm__ uint64_t* cStatePtr =
                        cBase + MegaMoeBalance::kNodeOwnerStateLine * MegaMoeBalance::kEpochLineWords;
                    uint64_t cSt = 0ULL;
                    while ((cSt = ReadGmByPassDCache(cStatePtr)) == MegaMoeBalance::kNodeStateInit) {}
                    if ((cSt & 3ULL) == MegaMoeBalance::kNodeStateOpen) {
                        chosen = cand;
                        oBase = cBase;
                        st = cSt;
                        break;
                    }
                }
            }
            if ((st & 3ULL) == MegaMoeBalance::kNodeStateOpen) {
                const uint32_t lh = a.rank - nodeBegin;
                WriteGmByPassDCache(
                    oBase + (MegaMoeBalance::kNodeHelperArrivedBase + lh) * MegaMoeBalance::kEpochLineWords,
                    uint64_t{1});
                DataSyncBarrier<MemDsbT::ALL>();
                bcastVal = (1ULL << 32U) | (st & ~3ULL) | uint64_t(chosen);
            }
        }
        WriteGmByPassDCache(
            reinterpret_cast<__gm__ uint64_t*>(
                peerPtr(a.rank, peer.xq + uint64_t(MegaMoeBalance::kNodeHelperBroadcastLine) * 64ULL)),
            bcastVal);
        DataSyncBarrier<MemDsbT::ALL>();
    }
    AscendC::SyncAll<true>();
    const uint64_t bcast = ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(
        peerPtr(a.rank, peer.xq + uint64_t(MegaMoeBalance::kNodeHelperBroadcastLine) * 64ULL)));
    if (((bcast >> 32U) & 1ULL) == 0ULL || (vCore & 1U) == 0U) return;

    const uint32_t worker = vCore / 2U;
    const uint32_t workers = GetBlockNum();
    const uint32_t ownerRank = static_cast<uint32_t>(bcast & 0xFFU);
    MegaMoeBalance::GradientTiles ownerGt = gradientTiles_;
    ownerGt.rank = ownerRank;
    ownerGt.weightedOwnerDrain = ((bcast >> 8U) & 1ULL) != 0ULL;
    ownerGt.balanceOwner = ((bcast >> 9U) & 1ULL) != 0ULL;
    __gm__ uint64_t* oBase = reinterpret_cast<__gm__ uint64_t*>(peerPtr(ownerRank, peer.ownerNode));
    const uint64_t homeInfo =
        ReadGmByPassDCache(oBase + MegaMoeBalance::kNodeOwnerHomeMaskLine * MegaMoeBalance::kEpochLineWords);
    if ((homeInfo >> 32U) & 1ULL) {
        ownerGt.LoadHomeMask();
    } else {
        ownerGt.sharedHomes.bits[0] = static_cast<uint32_t>(homeInfo & 0xFFFFFFFFULL);
        ownerGt.indexedGuests = UINT32_MAX;
    }
    const auto layout = MegaMoeBalance::WindowLayout::W8A8(
        ownerGt.world, ownerGt.hidden, ownerGt.ffn, ownerGt.home, ownerGt.slots - ownerGt.home);
    drain.table.ids.Init(gradientTiles_.regions[a.rank], layout, worker);
    ownerGt.Collect(drain.table);
    drain.epoch = ownerGt.Epoch();
    ownerGt.QueueHomes(drain, worker, workers, reinterpret_cast<GM_ADDR>(a.dw1), reinterpret_cast<GM_ADDR>(a.dw2),
                       true, MegaMoeBalance::GradientTiles::DrainPart::All, 0U);
    ownerGt.BindAssistUdma(reinterpret_cast<GM_ADDR>(a.ownerDwScratch), worker, workers,
                           MegaMoeBalance::GradientTiles::kOwnerWeightLanes, udmaQp);

    __gm__ uint64_t* offerLine = reinterpret_cast<__gm__ uint64_t*>(
        peerPtr(a.rank, peer.xq + uint64_t(MegaMoeBalance::kNodeHelperOfferBase + worker) * 64ULL));
    __gm__ uint64_t* workerStateLine =
        oBase + (MegaMoeBalance::kNodeWorkerStateBase + worker) * MegaMoeBalance::kEpochLineWords;
    __gm__ uint64_t* doneLine = reinterpret_cast<__gm__ uint64_t*>(
        peerPtr(a.rank, peer.xq + uint64_t(MegaMoeBalance::kNodeHelperDoneBase + worker) * 64ULL));
    GM_ADDR dstResultBase = peerPtr(a.rank, peer.result);
    GM_ADDR peersTable = reinterpret_cast<GM_ADDR>(a.peers);
    uint64_t prevOffer = 0ULL;
    for (;;) {
        uint64_t offer = 0ULL;
        do {
            offer = ReadGmByPassDCache(offerLine);
            if (offer != prevOffer) break;
        } while (ReadGmByPassDCache(workerStateLine) != MegaMoeBalance::kNodeStateClosed);
        if (offer == prevOffer || offer == MegaMoeBalance::kNodeOfferSkip ||
            (offer & MegaMoeBalance::kNodeOfferWorkBit) == 0ULL) {
            break;
        }
        const uint32_t round = static_cast<uint32_t>((offer >> 54U) & 0x1FFU);
        const uint32_t numPairs = static_cast<uint32_t>((offer >> 40U) & 0x3FFFU);
        const uint32_t bufSlotBase = static_cast<uint32_t>((offer >> 20U) & 0xFFFFFU);
        const uint32_t totalTiles = static_cast<uint32_t>(offer & 0xFFFFFU);
        if (totalTiles == 0U || totalTiles > perWorkerCap) break;
        const uint32_t pairs = numPairs <= 14U ? numPairs : 14U;
        uint64_t words[7]{};
        const uint32_t wordCount = (pairs + 1U) >> 1U;
        for (uint32_t wi = 0U; wi < wordCount; ++wi) {
            words[wi] = ReadGmByPassDCache(offerLine + 1U + wi);
        }
        ownerGt.PullOwnerNodeBatch(drain, a.rank, workers, udmaQp, pairs, bufSlotBase, words,
                                   dstResultBase, peersTable);
        DataSyncBarrier<MemDsbT::ALL>();
        WriteGmByPassDCache(doneLine, uint64_t(round));
        DataSyncBarrier<MemDsbT::ALL>();
        prevOffer = offer;
    }
}
#endif

__aicore__ inline void FusedTrain::BackwardPipeline()
{
    if (a.shared.useRoutedQuantizedInput) {
        const auto data = reinterpret_cast<uint64_t>(Peer(a.rank, peer.xq));
        a.shared.mxDy = {data, data + (a.dyRowBytes ? a.hidden : uint64_t(a.maxTokens) * a.hidden)};
    }
    // Routed shared dY must be bound before testing UsesReplicaSchedule().
    InitExpertOffsetCache();
    const bool shared = MegaMoeFlexTrain::kOnly || a.shared.f != 0;
    bool snapshotHomes = false;
    const bool replayByExpert = MegaMoeFlexTrain::kOnly || ((shared || HasRoutedFlexReplay()) && UsesWaveBackwardParams(a) && a.replaySourceX);
    const bool splitReplicaWeights =
        a.balanceMap && replayByExpert && (UsesReplicaSchedule() || PeerwiseSourceReady());
    bool twoLevelWeightsGlobal = false;
    if (a.balanceMap) {
        GM_ADDR windows[MegaMoeBalance::kMaxWorld];
        const bool localRegionOnly = g_coreType == AIC;
        if constexpr (g_coreType == AIV) {
            // Both vector lanes may drain remote contributors. Fetch all
            // immutable little-endian peer addresses in one exact-size copy.
            if (a.world && a.world <= MegaMoeBalance::kMaxWorld && !(a.peers & 31U)) {
                static_assert(MegaMoeBalance::kMaxWorld * 8U <= 1024U);
                LocalTensor<int32_t> words{TPosition::VECIN, 17U * 1024U, 256U};
                GlobalTensor<int32_t> table;
                table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.peers));
                DataCopyPad(words, table, DataCopyExtParams{1, a.world * 8U, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                SyncFunc<HardEvent::MTE2_S>();
                for (uint32_t r = 0; r < a.world; ++r) {
                    const uint32_t lo = static_cast<uint32_t>(words.GetValue(2U * r));
                    const uint32_t hi = static_cast<uint32_t>(words.GetValue(2U * r + 1U));
                    windows[r] = Addr((uint64_t(hi) << 32U) | lo);
                }
            } else {
                for (uint32_t r = 0; r < a.world; ++r) windows[r] = Peer(r, 0);
            }
        } else if (localRegionOnly) {
            windows[a.rank] = Peer(a.rank, 0);
        } else {
            for (uint32_t r = 0; r < a.world; ++r) windows[r] = Peer(r, 0);
        }
        replica_.Bind(a.replica);
        replica_.weightSlotBase = a.dgradSlotBase;
        replica_.timer = timer_;
        if constexpr (g_coreType == AIV) {
            if (VCore() % 2) replica_.ResetReady(VCore() / 2);
            DataSyncBarrier<MemDsbT::ALL>();
        }
        // When shared is enabled, MegaMoeSharedBF16::Fence() below runs SyncAll<false>()
        // before any core touches replica ready lines, gradient tiles, or pipeline flags.
        if (!shared) SyncAll<false>();
        const bool prefetchOwner = (a.shared.f == 0U ? HasRoutedFlexReplay() : bool(a.shared.mxDy.data)) &&
                                   UsesWaveBackwardParams(a) && a.replaySourceX &&
                                   UsesReplicaSchedule();
        snapshotHomes = gradientTiles_.Init(
            Addr(a.balanceMap), a.balanceOffset, a.experts / 2, windows, a.rank, a.world,
            a.experts, a.hidden, a.ffn, prefetchOwner, MegaMoeFlexTrain::Fp32WeightGrad(a),
            a.transposeWeightGrad, (a.backwardTransportFlags & kPackedPartials) != 0U, shared, localRegionOnly);
        gradientTiles_.singleRemoteBf16 = (a.backwardTransportFlags & kOwnerSum) != 0;
        gradientTiles_.ownerPrefetch = (a.backwardTransportFlags & kOwnerPrefetch) != 0;
        gradientTiles_.reuseAssistContributors = (a.backwardTransportFlags & kReuseOwnerList) != 0;
        gradientTiles_.preReduceNodeRanks =
            (a.ranksPerNode > 1U && a.world > a.ranksPerNode &&
             gradientTiles_.fp32 && gradientTiles_.packedPartials)
                ? a.ranksPerNode
                : 0U;
#if defined(DEEPEP_MEGAMOE_UDMA)
        gradientTiles_.tsRsgEnabled =
            (a.backwardTransportFlags & kOwnerGetMask) != 0U && a.ownerDwScratch != 0ULL &&
            gradientTiles_.preReduceNodeRanks > 1U && gradientTiles_.prefetchRemote;
#else
        gradientTiles_.tsRsgEnabled = false;
#endif
        twoLevelWeightRepMask_ = 0U;
        twoLevelWeightReleasedMask_ = 0U;
        twoLevelWeightsGlobal =
            PeerwiseSourceReady() &&
            TwoLevelWeightsGlobalEligible(a, replica_, gradientTiles_, splitReplicaWeights, replayByExpert,
                                          readyGrad_);
        if (twoLevelWeightsGlobal) {
            const uint32_t homeS = static_cast<uint32_t>(replica_.desc[MegaMoeBalance::kHomeExperts]);
            const uint32_t physS = static_cast<uint32_t>(replica_.desc[MegaMoeBalance::kPhysicalExperts]);
            for (uint32_t slot = homeS; slot < physS; ++slot) {
                TwoLevelWeightGroup grp{};
                if (FindTwoLevelWeightGroup(a, replica_, gradientTiles_, slot, grp) && grp.myIdx == 0U) {
                    twoLevelWeightRepMask_ |= (1U << (slot - homeS));
                }
            }
        }
        if constexpr (g_coreType == AIV) {
            if (VCore() == 0) {
                for (uint32_t slot = gradientTiles_.home; slot < gradientTiles_.slots; ++slot) {
                    AscendC::WriteGmByPassDCache(TwoLevelActiveFlag(gradientTiles_, a.rank, slot), uint64_t{0});
                }
                if (gradientTiles_.preReduceNodeRanks != 0U && gradientTiles_.TsRsgActive() &&
                    gradientTiles_.slots > gradientTiles_.home && gradientTiles_.regions[a.rank] != nullptr) {
                    __gm__ uint64_t* base = TwoLevelFlagBase(gradientTiles_, a.rank, gradientTiles_.home);
                    for (uint32_t i = 64U; i < 96U; ++i) {
                        AscendC::WriteGmByPassDCache(base + i * MegaMoeBalance::kEpochLineWords, uint64_t{0});
                    }
                }
                if (hasCachedOffsets_) {
                    if (snapshotHomes) gradientTiles_.PublishHomeMask(cachedOffsets_ + 1U, a.capacity, a.balanceEpoch);
                    else gradientTiles_.BeginCached(cachedOffsets_ + 1U, a.capacity, a.balanceEpoch);
                } else {
                    GlobalTensor<int32_t> ends;
                    ends.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.offsets) + 1);
                    gradientTiles_.Begin(ends, true, a.capacity, a.balanceEpoch);
                    if (snapshotHomes) gradientTiles_.PublishHomeMask();
                }
            }
        }
    }
    if (a.balanceMap && replayByExpert && Begin(a.experts / 2) < Total()) firstBackwardExpert_ = a.experts / 2;
    const bool flexRecompute = FlexRecomputeParams(a);
    const bool replayBeforeDispatch = SaveMode() == kSaveNone && a.replaySourceX && (!a.balanceMap || flexRecompute);
    const bool replayAfterDispatch = !replayBeforeDispatch && (a.replayRows || (a.balanceMap && a.replaySourceX));
    const bool hasReplayFlags = shared || replayByExpert || (SaveMode() == kSaveNone && a.replaySourceX);
    const bool startRecomputeEarly = SaveMode() == kSaveNone && !shared && !replayAfterDispatch && !replayByExpert;
    if constexpr (g_coreType == AIV) {
        if (a.peers != 0ULL && a.ranksPerNode > 1U && a.world > a.ranksPerNode &&
            VCore() < MegaMoeBalance::kNodeOwnerLinesEnd && Peer(a.rank, 0ULL) != nullptr) {
            AscendC::WriteGmByPassDCache(
                reinterpret_cast<__gm__ uint64_t*>(
                    Peer(a.rank, peer.ownerNode + uint64_t(VCore()) * 64ULL)),
                uint64_t{0});
        }
        const uint64_t flags = RowFlagCount() + uint64_t(a.experts) * (11 * VCores() + DzStripes());
        const uint64_t sharedCounters = a.balanceMap ? MegaMoeImpl::SharedBackwardWaveCounters(a.shared) : 0;
        Zero(a.pipeline, (flags + (hasReplayFlags ? 3 * GetBlockNum() : 0) + sharedCounters) * 64);
    }
    // Finish clearing counters and publishing the optional home mask before
    // any AIC or AIV reads them. The earlier !shared SyncAll only orders the
    // ready-line handoff before Init and cannot cover these later writes.
    MegaMoeSharedBF16::Fence();
    // The existing mixed-core fence joins the sole writer before any
    // AIC or AIV uses the local mask. No remote epoch wait is required.
    if (snapshotHomes) gradientTiles_.LoadHomeMask();
    if constexpr (g_coreType == AIV) {
        if (VCore() == 0U && a.peers != 0ULL && a.ranksPerNode > 1U && a.world > a.ranksPerNode &&
            Peer(a.rank, 0ULL) != nullptr) {
            const uint32_t ownerNodeNodesEarly = (a.world + a.ranksPerNode - 1U) / a.ranksPerNode;
            const uint64_t peerResBytesEarly = peer.dp - peer.result;
            const uint32_t peerResCapEarly = static_cast<uint32_t>(
                peerResBytesEarly / (MegaMoeBalance::kGradTileM * MegaMoeBalance::kGradTileN * sizeof(float)));
            const uint32_t perWCapEarly = GetBlockNum() ? (peerResCapEarly / GetBlockNum()) : 0U;
            const bool wideEarly = a.experts > 2U * MegaMoeBalance::kMaxHomeExperts;
            const bool canServeOwnerNode =
                !wideEarly && a.balanceMap && ownerNodeNodesEarly >= 3U &&
                gradientTiles_.TsRsgActive() && perWCapEarly > 0U && a.ownerDwScratch != 0ULL &&
                gradientTiles_.slots > gradientTiles_.home && gradientTiles_.regions[a.rank] != nullptr &&
                GetBlockNum() == 32U && OwnsDxCombine() == (VCore() % 2U == 1U) &&
                gradientTiles_.sharedHomes.Any();
            auto* nodeBase = reinterpret_cast<__gm__ uint64_t*>(Peer(a.rank, peer.ownerNode));
            if (!canServeOwnerNode) {
                AscendC::WriteGmByPassDCache(
                    nodeBase + MegaMoeBalance::kNodeOwnerStateLine * MegaMoeBalance::kEpochLineWords,
                    MegaMoeBalance::kNodeStateClosed);
            } else {
                const uint64_t homeInfo =
                    uint64_t(gradientTiles_.sharedHomes.bits[0]) | (uint64_t(snapshotHomes ? 1U : 0U) << 32U);
                AscendC::WriteGmByPassDCache(
                    nodeBase + MegaMoeBalance::kNodeOwnerHomeMaskLine * MegaMoeBalance::kEpochLineWords,
                    homeInfo);
            }
        }
    }
    if (MegaMoeTrainW8A8::ShouldDisableBalancedSplitDy(a, gradientTiles_.sharedHomes.Any())) {
        splitDy_.single = UINT32_MAX;
        splitDy_.all = false;
        SelectHotExpert();
    }
    InitHomeOrder();
    if constexpr (g_coreType == AIV) {
        if (startRecomputeEarly) VectorPublish();
        {
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_GATHER);
            PublishDy();
        }
        if (replayByExpert) {
            SourceFenceForSharedReplay();
        } else {
            RankFence(0);
        }
        const auto waitReplicaSources = [&]() __aicore__ {
            if (splitReplicaWeights && PeerwiseSourceReady()) {
                // Publication on the peer's caller stream precedes its phase-0 signal.
                // This check runs on both lanes, each with its own generation cache.
                const uint32_t home = a.experts / 2;
                for (uint32_t slot = home; slot < a.experts; ++slot) {
                    const int32_t expert = I32(a.balanceMap, uint64_t(a.rank) * a.experts + slot);
                    if (expert >= 0) WaitReplaySource(static_cast<uint32_t>(expert) / home);
                }
            }
        };
        const auto pullWeights = [&](uint32_t matrix, uint32_t firstSlot, uint32_t limitSlot) __aicore__ {
            GM_ADDR windows[MegaMoeBalance::kMaxWorld];
            // GradientTiles::Init retained every peer window for this call.
            // Remove the balance offset to recover the same weight-pull base.
            for (uint32_t r = 0; r < a.world; ++r) {
                windows[r] = a.balanceMap ? gradientTiles_.regions[r] - a.balanceOffset : Peer(r, 0);
            }
            if (!firstSlot) waitReplicaSources();
            replica_.Pull(windows, a.balanceOffset, a.rank, a.hidden, a.ffn, Addr(a.w1b), Addr(a.s1b),
                          Addr(a.w2b), Addr(a.s2b), 0, true, matrix, 16384, 0, UINT32_MAX, UsesAlignedFullDxReplay(),
                          firstSlot, limitSlot);
        };
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        // The weight transport policy owns W1.T independently of the X/dX
        // schedule. Zero workers retain the MTE stripe publication protocol.
        const bool useUdmaReplicaPull = VCore() % 2U == 0U &&
                                        splitReplicaWeights && (shared || replayByExpert) && PeerwiseSourceReady() &&
                                        !(a.backwardTransportFlags & kReplicaW1Mte);
        bwdReplicaWeightWorkers_ = useUdmaReplicaPull ? BackwardReplicaWeightWorkers() : 0U;
        bwdW1Pending_ = false;
        bwdW1PeersLo_ = 0ULL;
        bwdW1PeersHi_ = 0ULL;
        twoLevelWeightAllMask_ = 0U;
        twoLevelRepW1Pending_ = false;
        twoLevelSibW1Pending_ = false;
        twoLevelWeightsActive_ = false;
        twoLevelWeightCap_ = 0U;
        // No shared lane state is used for the W2 decision. AIV1 must not start
        // the MTE fallback when AIV0 owns this pull, even on a group without a spare QP.
        const bool pullW2 = (a.backwardTransportFlags & kOwnerDwGet) && splitReplicaWeights &&
                            (shared || replayByExpert) && PeerwiseSourceReady();
        const uint32_t w2Workers = pullW2 ? BackwardReplicaWeightWorkers(true) : 0U;
        if (w2Workers > 0U && bwdReplicaWeightWorkers_ == w2Workers && w1MteSlots_ == 0U &&
            twoLevelWeightsGlobal) {
            const uint32_t homeS = static_cast<uint32_t>(replica_.desc[MegaMoeBalance::kHomeExperts]);
            const uint32_t physS = static_cast<uint32_t>(replica_.desc[MegaMoeBalance::kPhysicalExperts]);
            for (uint32_t slot = homeS; slot < physS; ++slot) {
                TwoLevelWeightGroup grp{};
                if (!FindTwoLevelWeightGroup(a, replica_, gradientTiles_, slot, grp)) continue;
                twoLevelWeightAllMask_ |= (1U << (slot - homeS));
            }
            if (twoLevelWeightAllMask_ != 0U) {
                twoLevelWeightsActive_ = true;
                twoLevelWeightCap_ = w2Workers < kTwoLevelMaxCap ? w2Workers : kTwoLevelMaxCap;
                twoLevelWeightRepMask_ &= twoLevelWeightAllMask_;
            }
        }
        uint64_t w2Lo = 0ULL, w2Hi = 0ULL;
        if (w2Workers) {
            if (!(VCore() & 1U) && VCore() / 2U < w2Workers) {
                waitReplicaSources();
                SubmitBackwardReplicaGetHelper(a, replica_, timer_, w1MteSlots_,
                                               1U, UINT32_MAX, w2Workers,
                                               0ULL, 0ULL, w2Lo, w2Hi, twoLevelWeightAllMask_);
                if (twoLevelWeightsActive_ && twoLevelWeightRepMask_) {
                    SubmitTwoLevelWeightGet(a, replica_, gradientTiles_, timer_,
                                            1U, twoLevelWeightRepMask_, w2Workers, twoLevelWeightCap_);
                }
            }
        }
#else
        constexpr uint32_t w2Workers = 0U;
#endif
        const uint32_t worker = VCore() / 2;
        const bool sender = VCore() % 2U != 0;
        // On two live guests, start dHp for guest 0 before pulling guest 1.
        // The first pull checks both sources. W2 via spare QPs excludes MTE.
        const uint32_t home = a.experts / 2;
        const bool interleaveW2 = sender && !w2Workers && splitReplicaWeights && UsesFlexTrainingProfile() &&
                                  UsesReplicaSchedule() && home >= 2 && firstBackwardExpert_ == home &&
                                  Rows(home) && Rows(home + 1) && Begin(home + 2) == Total();
        if (sender && a.balanceMap && !w2Workers) {
            pullWeights(splitReplicaWeights ? 1 : 2, 0U, interleaveW2 ? home + 1U : UINT32_MAX);
        }
        if (UsesWaveBackwardParams(a)) PrepareWavePlans();
        const bool interleaveReplayDispatch = replayBeforeDispatch && flexRecompute;
        const uint32_t aiv0ReplayWorkers = Aiv0OverlapReplayWorkers(
            a, gradientTiles_, replayByExpert, HasSavedGateUp(SaveMode()), PeerwiseSourceReady(),
            UsesWaveBackwardParams(a), UsesReplicaSchedule(), DispatchBf16(), UsesBackwardUdma(), GetBlockNum());
        if (sender) {
            if (replayBeforeDispatch && !interleaveReplayDispatch) ReplayBeforeDispatch();
            else if (!shared && !replayByExpert) PrepareRawRows(worker, GetBlockNum());
        } else if (shared || replayByExpert) {
            const auto quantSharedRows = [&](uint64_t source, uint64_t q, uint64_t scale, uint32_t width,
                                             uint32_t w, uint32_t ws, uint32_t rows, uint32_t firstRow,
                                             uint32_t paddedBefore, uint32_t pitch) __aicore__ {
                TokenQuantRows(source, q, scale, width, w, ws, rows, firstRow, paddedBefore, pitch);
            };
            const auto publishSharedVector = [&](uint32_t value) __aicore__ {
                PublishFlag(SHARED_VECTOR, 0, worker, value);
            };
            // Step 1: quantize token-axis shared dY while AIC runs Shared dHp.
            const bool deferSharedRest = a.shared.m <= 2048U;
            if (shared) {
                PrepareSharedDyInputImpl(a.shared, timer_, worker, GetBlockNum(), quantSharedRows);
                if (!deferSharedRest) {
                    PrepareSharedRestInputsImpl(a.shared, timer_, worker, GetBlockNum(), quantSharedRows,
                                                publishSharedVector);
                }
            }
            // Step 2: overlap BackwardExpert(0U) replay BEFORE W1.T reuses QPs 32..35.
            if (aiv0ReplayWorkers > 0U && worker < aiv0ReplayWorkers) {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                const uint32_t replayQp = UsesBackwardUdma() ? (GetBlockNum() + worker) : UINT32_MAX;
#else
                constexpr uint32_t replayQp = UINT32_MAX;
#endif
                const uint32_t e0 = BackwardExpert(0U);
                const uint32_t rows0 = Rows(e0);
                if (rows0) {
                    MegaMoeTrainTimerPassiveScope replay(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e0, 0, rows0,
                                                        UINT32_MAX, 256, 256, 0, 0, 0x2000);
                    ReplaySourceRows(worker, aiv0ReplayWorkers, e0, true, 0U, nullptr, nullptr, nullptr,
                                     replayQp);
                }
            }
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
            // Step 3: retire W2.T (unblocking AIC routed dHp) and submit W1.T GETs
            // BEFORE waiting on Shared dHp / SwiGLUGrad / X / dZ quantization.
            // AIV0 uses its spare queue in strict W2.T -> W1.T -> owner dW order.
            // Retire W2.T per peer, publishing its ready lines and immediately
            // chaining that peer's W1.T GET while slower peers finish W2.T.
            uint64_t chainedW1Lo = 0ULL, chainedW1Hi = 0ULL;
            const bool chainW1 = (bwdReplicaWeightWorkers_ > 0U && bwdReplicaWeightWorkers_ == w2Workers);
            if (w2Lo || w2Hi) {
                RetireBackwardReplicaGetImpl(a, replica_, timer_, w1MteSlots_,
                                             1U, w2Workers, w2Lo, w2Hi,
                                             chainW1, chainedW1Lo, chainedW1Hi,
                                             bwdW1PeersLo_, bwdW1PeersHi_, twoLevelWeightAllMask_);
            }
            if (twoLevelWeightsActive_) {
                if (twoLevelWeightRepMask_) {
                    RetireTwoLevelWeightGet(a, replica_, gradientTiles_, timer_,
                                            1U, twoLevelWeightRepMask_, w2Workers, twoLevelWeightCap_);
                    SubmitTwoLevelWeightGet(a, replica_, gradientTiles_, timer_,
                                            0U, twoLevelWeightRepMask_, bwdReplicaWeightWorkers_, twoLevelWeightCap_);
                    twoLevelRepW1Pending_ = true;
                }
                FinishTwoLevelWeightCopy(a, replica_, gradientTiles_, 1U,
                                         twoLevelWeightAllMask_, twoLevelWeightCap_, worker, GetBlockNum());
                twoLevelSibW1Pending_ = (twoLevelWeightAllMask_ != 0U);
            }
            if (splitReplicaWeights && bwdReplicaWeightWorkers_ > 0U) {
                // All AIV0 workers own an MTE slice, even those with no spare QP.
                if (worker < bwdReplicaWeightWorkers_ || w1MteSlots_) waitReplicaSources();
                if (worker < bwdReplicaWeightWorkers_) {
                    SubmitBackwardReplicaGetHelper(a, replica_, timer_, w1MteSlots_,
                                                   0U, UINT32_MAX, bwdReplicaWeightWorkers_,
                                                   chainedW1Lo, chainedW1Hi,
                                                   bwdW1PeersLo_, bwdW1PeersHi_, twoLevelWeightAllMask_);
                    bwdW1Pending_ = (bwdW1PeersLo_ != 0ULL || bwdW1PeersHi_ != 0ULL);
                }
            }
#endif
            // Step 4: wait for Shared dHp and finish SwiGLUGrad + Activation + X + dZ (deferred for small bs).
            if (shared && deferSharedRest) {
                PrepareSharedRestInputsImpl(a.shared, timer_, worker, GetBlockNum(), quantSharedRows,
                                            publishSharedVector);
            }
            // Step 5: non-UDMA fallback / non-FlexBal dY prefix.
            if (splitReplicaWeights) {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                if (bwdReplicaWeightWorkers_ == 0U)
#endif
                {
                    if (!PeerwiseSourceReady()) WaitWorkers(SOURCE_PEERS_READY, 0, GetBlockNum());
                    if (readyGrad_ && (a.backwardTransportFlags & kReplicaW1Mte)) {
                        waitReplicaSources();
                        w1MteSlots_ = UINT32_MAX;
                    } else {
                        pullWeights(0, 0U, UINT32_MAX);
                    }
                }
            } else if (!MegaMoeFlexTrain::kOnly && !a.balanceMap && replayByExpert && !DispatchBf16()) {
                // FlexBal has a separate stripe order and may still own the replica GET slots.
                PrepareDPrefix();
            }
        }
        if (!shared && !replayByExpert && !startRecomputeEarly) VectorPublish();
        if (sender) {
            if (interleaveReplayDispatch) {
                // Interleave per-expert X replay and dY dispatch so AIC starts
                // Recompute(visit) while AIV1 dispatches dY(visit), eliminating
                // the full-rank ReplayBeforeDispatch stall before dHp(0).
                uint32_t preceding = 0U;
                for (uint32_t visit = 0; visit < a.experts; ++visit) {
                    const uint32_t e = BackwardExpert(visit);
                    const uint32_t rows = Rows(e);
                    if (rows) {
                        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, rows,
                                                            UINT32_MAX, 256, 256, 0, 0, 0x2000);
                        ReplaySourceRows(worker, GetBlockNum(), e, true);
                    }
                    PublishFlag(REPLAY_READY, 0, worker, visit + 1U);
                    preceding = DispatchTiles(visit, visit + 1U, preceding);
                    if (interleaveW2 && visit == 0U) pullWeights(1U, home + 1U, UINT32_MAX);
                }
            } else if (interleaveW2) {
                // Dispatch retires MTE3_MTE2 credits before Pull reuses events 0/1.
                const uint32_t preceding = DispatchTiles(0U, 1U, 0U);
                pullWeights(1U, home + 1U, UINT32_MAX);
                DispatchTiles(1U, a.experts, preceding);
            } else {
                DispatchTiles(0U, a.experts, 0U);
            }
            if (shared && !replayBeforeDispatch && !replayByExpert) {
                // FlexBal recompute still needs the full X replay after dY dispatch.
                PrepareRawRows(worker, GetBlockNum());
                PublishFlag(REPLAY_READY, 0, worker, 1);
            }
        }
        if (shared && replayAfterDispatch && !replayByExpert)
            WaitWorkers(REPLAY_READY, 0, GetBlockNum());
        // A lane with no gradient tile bypasses the dHp wait but still
        // requantizes X for dW1. In recompute mode all replay producers
        // finish before dY dispatch starts. Observe those same local cursors
        // once, including on lanes that will not consume a single dHp tile.
        if (replayBeforeDispatch && !flexRecompute && VCore() % 2U == 0U) {
            WaitWorkers(REPLAY_READY, 0, GetBlockNum(), a.experts);
        }
        uint32_t combineExpert = 0, combineSequence = 0;
        MegaMoeBalance::GradientTiles::OwnerDrain drain;
        // Wide owners drain one group at a time. No early queue borrowing,
        // dP handoff or assistant may hold a cursor across a group boundary.
        const bool wideOwner = a.experts > 2U * MegaMoeBalance::kMaxHomeExperts;
        const bool ownerPair = !wideOwner && FlexPipeline(MegaMoeTransport::kFlexOwner) && replayByExpert &&
                               PeerwiseSourceReady() && gradientTiles_.sharedHomes.Any();
        const bool helpOwner = ownerPair && !OwnsDxCombine() && VCore() % 2 == 0;
        // G2_SEQUENCE handoff slots 0..3 (assistOwner + ownerDp) fit whenever
        // a.experts >= 4U (e.g. Case 2 EP=128 with home=2, experts=4).
        // Slot 4 (ownerFold) and slot 5 (balanceOwner) require a.experts >= 6U
        // so they never alias DB_SEQUENCE.
        const bool ownerDp = ownerPair && (a.backwardTransportFlags & kOwnerDp) &&
                             FlexPipeline(MegaMoeTransport::kFlexDp) &&
                             !DispatchBf16() && FitsDpPage(a.ffn, a.mapStride) &&
                             a.experts >= 4U && AggregatesDzDone();
        gradientTiles_.balanceOwner = ownerDp && a.experts >= 6U && (a.backwardTransportFlags & kOwnerBalance);
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        // BindUdma checks the spare lane after the weight pulls retire.
        // Zero permits local and remote peers on every bound lane.
        gradientTiles_.ownerNodeRanks = (a.backwardTransportFlags & kOwnerAllPeerGet) ? 0U : a.ranksPerNode;
        gradientTiles_.weightedOwnerDrain =
            ((a.backwardTransportFlags & kOwnerGetMask) &&
             gradientTiles_.fp32 && gradientTiles_.packedPartials && gradientTiles_.prefetchRemote &&
             gradientTiles_.tileCount[0] + gradientTiles_.tileCount[1] >=
                 MegaMoeBalance::GradientTiles::kWeightedOwnerMinTiles &&
             GetBlockNum() == 32U && kOwnerGetLanes < 32U &&
             aclshmemi_udma_qp_info_fetch()->qp_num >= 32U + kOwnerGetLanes);
#endif
        const bool tsRsgRankActive =
            a.balanceMap && gradientTiles_.preReduceNodeRanks != 0U && gradientTiles_.TsRsgActive();
        const bool preReduceLane = a.balanceMap && gradientTiles_.preReduceNodeRanks != 0U && !OwnsDxCombine();
        const bool tsRsgLane = tsRsgRankActive && !OwnsDxCombine();
        MegaMoeBalance::PreReducePlan preReducePlan_{};
        MegaMoeBalance::TsRsgPlan tsRsgPlan_{};
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        bool tsRsgAssistAiv1 = false;
        const bool tsRsgReserveOwner = gradientTiles_.sharedHomes.Any();
        if (tsRsgRankActive && replayByExpert && (a.backwardTransportFlags & kOwnerGetMask) &&
            a.ownerDwScratch != 0ULL && gradientTiles_.fp32 && gradientTiles_.packedPartials &&
            gradientTiles_.prefetchRemote) {
            const uint32_t totalQps = aclshmemi_udma_qp_info_fetch()->qp_num;
            const uint32_t avail = totalQps > GetBlockNum()
                                       ? (totalQps - GetBlockNum() < GetBlockNum() ? totalQps - GetBlockNum() : GetBlockNum())
                                       : 0U;
            const uint32_t assistLimit = MegaMoeBalance::GradientTiles::TsRsgAssistLimit(
                avail, MegaMoeBalance::GradientTiles::kOwnerScratchTotalTiles, tsRsgReserveOwner,
                MegaMoeBalance::GradientTiles::kOwnerWeightLanes, GetBlockNum());
            if (avail > 0U && avail <= GetBlockNum() && worker < assistLimit &&
                gradientTiles_.slots > gradientTiles_.home && gradientTiles_.regions[a.rank] != nullptr) {
                __gm__ uint64_t* base = TwoLevelFlagBase(gradientTiles_, a.rank, gradientTiles_.home);
                if (tsRsgLane) {
                    tsRsgPlan_.aiv1Arrived = base + (64U + worker) * MegaMoeBalance::kEpochLineWords;
                    tsRsgPlan_.aiv0Reply = base + (80U + worker) * MegaMoeBalance::kEpochLineWords;
                } else if (OwnsDxCombine() && VCore() % 2U == 1U) {
                    tsRsgAssistAiv1 = true;
                }
            }
        }
#endif
        ConsumeGradientTiles(combineExpert, combineSequence, replayByExpert, helpOwner ? &drain : nullptr, ownerDp,
                             preReduceLane ? &preReducePlan_ : nullptr,
                             tsRsgLane ? &tsRsgPlan_ : nullptr);
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (VCore() % 2 == 0 && (bwdW1Pending_ || twoLevelRepW1Pending_ || twoLevelSibW1Pending_)) {
            if (bwdW1Pending_) {
                RetireBackwardReplicaGetImpl(a, replica_, timer_, w1MteSlots_,
                                             0U, bwdReplicaWeightWorkers_, bwdW1PeersLo_, bwdW1PeersHi_,
                                             false, bwdW1PeersLo_, bwdW1PeersHi_, bwdW1PeersLo_, bwdW1PeersHi_,
                                             twoLevelWeightAllMask_);
                bwdW1Pending_ = false;
            }
            if (twoLevelWeightsActive_ && (twoLevelRepW1Pending_ || twoLevelSibW1Pending_)) {
                if (twoLevelRepW1Pending_) {
                    RetireTwoLevelWeightGet(a, replica_, gradientTiles_, timer_, 0U,
                                            twoLevelWeightRepMask_, bwdReplicaWeightWorkers_, twoLevelWeightCap_);
                    twoLevelRepW1Pending_ = false;
                }
                FinishTwoLevelWeightCopy(a, replica_, gradientTiles_, 0U,
                                         twoLevelWeightAllMask_, twoLevelWeightCap_, VCore() / 2U, GetBlockNum());
                twoLevelSibW1Pending_ = false;
            }
        }
        // This AIV0 worker has retired its weight QP before loaning it to the owner drain or TS-RSG.
        if ((a.backwardTransportFlags & kOwnerGetMask) && VCore() % 2U == 0 && !OwnsDxCombine() &&
            a.balanceMap && replayByExpert) {
            gradientTiles_.BindUdma(Addr(a.ownerDwScratch), VCore() / 2U, GetBlockNum(),
                                    MegaMoeBalance::GradientTiles::kOwnerWeightLanes, tsRsgLane,
                                    MegaMoeBalance::GradientTiles::kOwnerScratchTotalTiles);
        }
#endif
        const bool splitOwner = a.balanceMap && gradientTiles_.sharedHomes.Any();
        const bool ownerLane = splitOwner && !OwnsDxCombine();
        // In the fused MTE/UDMA path both lanes have already published every dZ/X/dY
        // input needed by the Cubes. The dX lane always finishes dP and
        // FenceReturnedDxDp. Its sister can keep reducing dW in parallel.
        const bool earlyOwner = splitOwner && replayByExpert;
        // Every DZ/X/dY consumer has published its per-expert readiness on this
        // lane. Owner dW2 depends only on the participating FIX tiles and epoch;
        // its sister lane can still be returning dX across the fabric.
        using DrainPart = MegaMoeBalance::GradientTiles::DrainPart;
        const bool flexOwner = FlexPipeline(MegaMoeTransport::kFlexOwner);
        const bool assistOwner = !wideOwner && earlyOwner && a.experts >= 2U &&
                                 VCores() <= MegaMoeBalance::kMaxVectorCores &&
                                 (flexOwner || gradientTiles_.tileCount[1] >= 8 * GetBlockNum());
        const bool ownerFold = ownerPair && assistOwner && a.experts >= 6U &&
                               (a.backwardTransportFlags & kOwnerFold);
        MegaMoeBalance::GradientTiles::AdaptiveHandoff handoff;
        if (assistOwner) {
            const uint32_t handoffWorker = VCore() / 2U, handoffWorkers = GetBlockNum();
            handoff.aiv1Arrived = reinterpret_cast<__gm__ int32_t*>(FlagAddress(G2_SEQUENCE, 0, handoffWorkers + handoffWorker));
            handoff.aiv0Done = reinterpret_cast<__gm__ int32_t*>(FlagAddress(G2_SEQUENCE, 1, handoffWorkers + handoffWorker));
            handoff.midBase = reinterpret_cast<__gm__ int32_t*>(FlagAddress(G2_SEQUENCE, 0, handoffWorker));
            handoff.midStrideInts = uint64_t(VCores()) * 16ULL;
            handoff.active = true;
            handoff.flex = flexOwner;
            handoff.fold = ownerFold;
        }
        const uint32_t ownerNodeNodes =
            a.ranksPerNode > 1U ? (a.world + a.ranksPerNode - 1U) / a.ranksPerNode : 1U;
        const uint64_t peerResultBytes = peer.dp - peer.result;
        const uint32_t peerResultCapTiles = static_cast<uint32_t>(
            peerResultBytes / (MegaMoeBalance::kGradTileM * MegaMoeBalance::kGradTileN * sizeof(float)));
        const uint32_t ownerNodePerWorkerCap = GetBlockNum() ? (peerResultCapTiles / GetBlockNum()) : 0U;
        const bool ownerNodeEligible =
            !wideOwner && a.balanceMap && a.ranksPerNode > 1U && ownerNodeNodes >= 3U &&
            a.peers != 0ULL && Peer(a.rank, 0ULL) != nullptr &&
            gradientTiles_.TsRsgActive() && ownerNodePerWorkerCap > 0U && a.ownerDwScratch != 0ULL &&
            gradientTiles_.slots > gradientTiles_.home && gradientTiles_.regions[a.rank] != nullptr &&
            GetBlockNum() == 32U && OwnsDxCombine() == (VCore() % 2U == 1U);
        const auto runOwnerNodeDrain = [&](bool waitDrain) __aicore__ {
            MegaMoeBalance::OwnerNodeHandoff nodeHandoff{};
            if (waitDrain && ownerNodeEligible && !drain.assisting && gradientTiles_.sharedHomes.Any()) {
                __gm__ uint64_t* nodeFlagBase = reinterpret_cast<__gm__ uint64_t*>(Peer(a.rank, peer.ownerNode));
                const uint32_t nodeBegin = (a.rank / a.ranksPerNode) * a.ranksPerNode;
                const uint32_t nodeEnd =
                    (nodeBegin + a.ranksPerNode < a.world) ? (nodeBegin + a.ranksPerNode) : a.world;
                nodeHandoff.flagBase = nodeFlagBase;
                nodeHandoff.peersTable = Addr(a.peers);
                nodeHandoff.peerResultOff = peer.result;
                nodeHandoff.peerXqOff = peer.xq;
                nodeHandoff.nodeBegin = nodeBegin;
                nodeHandoff.nodeCount = nodeEnd - nodeBegin;
                nodeHandoff.perWorkerCap = ownerNodePerWorkerCap;
                nodeHandoff.worker = worker;
                uint32_t openOwners = 0U;
                uint32_t availHelpers = 0U;
                for (uint32_t p = nodeBegin; p < nodeEnd; ++p) {
                    if (Peer(p, 0ULL) == nullptr) continue;
                    const uint64_t pSt = ReadGmByPassDCache(
                        reinterpret_cast<__gm__ uint64_t*>(Peer(p, peer.ownerNode)) +
                        MegaMoeBalance::kNodeOwnerStateLine * MegaMoeBalance::kEpochLineWords);
                    if (p == a.rank || (pSt & 3ULL) != MegaMoeBalance::kNodeStateClosed) ++openOwners;
                    else ++availHelpers;
                }
                const uint32_t helpersPerOwner =
                    (availHelpers && openOwners) ? ((availHelpers + openOwners - 1U) / openOwners) : availHelpers;
                nodeHandoff.expectedAssist = static_cast<uint8_t>(helpersPerOwner);
                nodeHandoff.active = true;
                if (worker == 0U) {
                    const uint64_t openState =
                        MegaMoeBalance::kNodeStateOpen |
                        (uint64_t(gradientTiles_.weightedOwnerDrain ? 1U : 0U) << 8U) |
                        (uint64_t(gradientTiles_.balanceOwner ? 1U : 0U) << 9U);
                    AscendC::WriteGmByPassDCache(
                        nodeFlagBase + MegaMoeBalance::kNodeOwnerStateLine * MegaMoeBalance::kEpochLineWords,
                        openState);
                    DataSyncBarrier<MemDsbT::ALL>();
                }
            } else if (waitDrain && worker == 0U && a.peers != 0ULL && a.ranksPerNode > 1U &&
                       a.world > a.ranksPerNode && Peer(a.rank, 0ULL) != nullptr) {
                __gm__ uint64_t* nodeFlagBase = reinterpret_cast<__gm__ uint64_t*>(Peer(a.rank, peer.ownerNode));
                AscendC::WriteGmByPassDCache(
                    nodeFlagBase + MegaMoeBalance::kNodeOwnerStateLine * MegaMoeBalance::kEpochLineWords,
                    MegaMoeBalance::kNodeStateClosed);
                DataSyncBarrier<MemDsbT::ALL>();
            }
            gradientTiles_.DrainReady(drain, GetBlockNum(), waitDrain, timer_,
                                      assistOwner ? &handoff : nullptr, 0, true,
                                      nodeHandoff.active ? &nodeHandoff : nullptr);
            if (waitDrain && worker == 0U && nodeHandoff.flagBase != nullptr) {
                AscendC::WriteGmByPassDCache(
                    nodeHandoff.flagBase + MegaMoeBalance::kNodeOwnerStateLine * MegaMoeBalance::kEpochLineWords,
                    MegaMoeBalance::kNodeStateClosed);
                DataSyncBarrier<MemDsbT::ALL>();
            }
        };
        bool phase0Acquired = false;
        const auto acquirePhase0ForBalance = [&]() __aicore__ {
            if (phase0Acquired || !replayByExpert) return;
            // SourceFenceForSharedReplay skips the phase-0 receive on AIV0
            // for both UDMA and MTE, even when flexOwner is false (e.g. odd bs).
            // Acquire every peer's phase-0 signal before Collect reads Active().
            if (PeerwiseSourceReady()) {
                for (uint32_t r = 0; r < a.world; ++r) WaitReplaySource(r);
            } else {
                for (uint32_t r = 0; r < a.world; ++r) {
                    if (r == a.rank) continue;
                    auto* signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(r) * 64));
                    while (ReadGmByPassDCache(signal) < int32_t(a.generation)) {
                    }
                }
            }
            DataSyncBarrier<MemDsbT::ALL>();
            phase0Acquired = true;
        };
        if (preReduceLane) {
            if (!preReducePlan_.collected) {
                if (!drain.started) acquirePhase0ForBalance();
                gradientTiles_.CollectPreReduce(preReducePlan_);
            }
            if (preReducePlan_.pending) {
                gradientTiles_.DrainPreReduce(preReducePlan_, worker, GetBlockNum(), /*wait=*/false);
            }
        }
        if (tsRsgLane) {
            if (!tsRsgPlan_.collected) {
                if (!drain.started) acquirePhase0ForBalance();
                gradientTiles_.CollectTsRsg(tsRsgPlan_);
                if (!tsRsgPlan_.pending) gradientTiles_.CompleteTsRsgHandoff(tsRsgPlan_);
            }
            if (tsRsgPlan_.pending && (!drain.started || !drain.issuedMask)) {
                gradientTiles_.DrainTsRsg(tsRsgPlan_, worker, GetBlockNum(), /*wait=*/false);
            }
        }
        if (ownerLane) {
            if (!drain.started) {
                if (replayByExpert) {
                    if (!phase0Acquired) {
                        if (PeerwiseSourceReady()) {
                            for (uint32_t r = 0; r < a.world; ++r) WaitReplaySource(r);
                        } else {
                            for (uint32_t r = 0; r < a.world; ++r) {
                                if (r == a.rank) continue;
                                auto* signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(r) * 64));
                                while (ReadGmByPassDCache(signal) < int32_t(a.generation)) {
                                }
                            }
                        }
                        DataSyncBarrier<MemDsbT::ALL>();
                        phase0Acquired = true;
                    }
                }
                gradientTiles_.StartDrain(drain, VCore() / 2, GetBlockNum(), Addr(a.dw1), Addr(a.dw2), true,
                                          DrainPart::All);
            }
            // Deadlock-free interleaving: a rank can simultaneously own a shared
            // home and host replica/TS-RSG slots for a remote owner. Never block in
            // DrainReady(wait=true) (or pass single-shot handoff) before
            // DrainPreReduce and DrainTsRsg have finished completely.
            while ((preReducePlan_.pending || tsRsgPlan_.pending) && drain.pending) {
                const bool prProgressed = preReducePlan_.pending
                    ? gradientTiles_.DrainPreReduce(preReducePlan_, worker, GetBlockNum(), /*wait=*/false)
                    : false;
                const bool tsProgressed = (tsRsgPlan_.pending && !drain.issuedMask)
                    ? gradientTiles_.DrainTsRsg(tsRsgPlan_, worker, GetBlockNum(), /*wait=*/false)
                    : false;
                gradientTiles_.DrainReady(drain, GetBlockNum(), /*wait=*/false, timer_, nullptr);
                if (!prProgressed && !tsProgressed && (preReducePlan_.pending || tsRsgPlan_.pending) &&
                    drain.pending) {
                    const uint64_t spinStart = GetSystemCycle();
                    while (GetSystemCycle() - spinStart < 64) {}
                }
            }
            if (preReducePlan_.pending) {
                gradientTiles_.DrainPreReduce(preReducePlan_, worker, GetBlockNum(), /*wait=*/true);
            }
            if (tsRsgPlan_.pending) {
                gradientTiles_.DrainTsRsg(tsRsgPlan_, worker, GetBlockNum(), /*wait=*/true);
            }
            // Reuse the exact early cursor, including holes. On AIV1
            // arrival only untouched suffixes can change ownership.
            runOwnerNodeDrain(earlyOwner);
            // In the fused profile replayByExpert is always true. AIV0 has
            // published all dZ/X/dY inputs and the preceding blocking drain
            // has no pending tile. AIV1 independently finishes dX and dP.
            // All epochs and partials remain live until RankFence(2).
            if constexpr (MegaMoeFlexTrain::kOnly) {
                for (uint32_t base = MegaMoeBalance::kMaxHomeExperts; base < a.experts / 2U;
                     base += MegaMoeBalance::kMaxHomeExperts) {
                    gradientTiles_.QueueHomes(drain, VCore() / 2, GetBlockNum(), Addr(a.dw1), Addr(a.dw2), true,
                                              DrainPart::All, base);
                    gradientTiles_.DrainReady(drain, GetBlockNum(), true, timer_);
                }
            }
        }
        if (!MegaMoeFlexTrain::kOnly && !a.balanceMap) {
            const bool splitDxAndDp = HasSavedGateUp(SaveMode());
            const bool dxLane = OwnsDxCombine();
            constexpr uint32_t batch = 8U;
            const uint32_t workers = GetBlockNum();
            const uint32_t stride = workers * batch;
            const bool fitsDpBatch = a.ffn % 256U == 0U && a.ffn <= (65536U - 4096U) / (batch * sizeof(float));
            // Bound each detour by the dX row size and the eight-row product bank.
            const bool canShareDp = splitDxAndDp && replayByExpert && a.hidden <= 4096U &&
                                    !DispatchBf16() && fitsDpBatch;
            const uint32_t total = canShareDp ? Total() : 0U;
            const bool shareDp = canShareDp && total >= 10U * stride;
            DpDuringDxDrain dp{};
            uint32_t headBatches = 0U;
            if (shareDp) {
                const uint32_t firstRow = worker * batch;
                const uint32_t batches = CeilDiv(total - firstRow, stride);
                headBatches = batches - batches / 4U;
                dp.nextRow = firstRow + headBatches * stride;
                dp.rows = total;
                dp.lastExpert = a.experts - 1U;
                while (dp.lastExpert != 0U && !Rows(dp.lastExpert)) --dp.lastExpert;
            }
            if (dxLane) {
                while (SendNextDxRowGroup(combineExpert, combineSequence, true, shareDp ? &dp : nullptr)) {
                }
    #ifdef DEEPEP_MEGAMOE_UDMA
                RetireDxPut();
    #endif
            }
            // Keep the original striped, eight-row batches and their reduction order.
            if (shareDp && (!dxLane || dp.nextRow < dp.rows)) {
                WaitWorkers(DZ_DONE, a.experts - 1, VCores());
                MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DP_REDUCE);
                PipeBarrier<PIPE_ALL>();
                uint32_t row = dxLane ? dp.nextRow : worker * batch;
                ComputeDp(worker, workers, &row, total, dxLane ? UINT32_MAX : headBatches);
            } else if (!shareDp && (!splitDxAndDp || !dxLane)) {
                WaitWorkers(DZ_DONE, a.experts - 1, VCores());
                MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DP_REDUCE);
                ComputeDp(splitDxAndDp ? worker : VCore(), splitDxAndDp ? workers : VCores());
            }
        } else {
            // FlexBal reserves the sister lane for owner reductions and visits guests first.
            const bool overlapDp = earlyOwner && OwnsDxCombine() && UsesFlexVectorPath();
            const auto drainDx = [&]() __aicore__ {
                while (SendNextDx(combineExpert, combineSequence, true)) {
                }
    #ifdef DEEPEP_MEGAMOE_UDMA
                RetireDxPut();
    #endif
            };
            if (overlapDp) {
                // Return the contiguous FIX-ready prefix before using gaps for dP.
                while (SendNextDxRowGroup(combineExpert, combineSequence, false)) {}
            } else if (OwnsDxCombine()) {
                drainDx();
            }
            // Each Vector lane publishes DZ_DONE in expert order. The final
            // publication proves every dHp tile is available for the existing
            // reduction, while a different lane can still be sending dX.
            const bool splitDxAndDp = UsesWaveBackwardParams(a);
            if (earlyOwner ? OwnsDxCombine() : (!splitDxAndDp || !OwnsDxCombine())) {
                {
                    WaitWorkers(DZ_DONE, BackwardExpert(a.experts - 1), VCores());
                }
                if (ownerDp && !(a.backwardTransportFlags & kDpHandoff)) {
                    // Only the upper half of G2_SEQUENCE is used here.
                    // Lines 0/1 belong to SUM handoff and every lower
                    // half is reserved for its per-queue split indices.
                    const uint32_t line = GetBlockNum() + worker;
                    PublishFlag(G2_SEQUENCE, 2, line, 1U);
                    WaitFlagValue(G2_SEQUENCE, 3, line, 1U);
                    auto* release = reinterpret_cast<__gm__ int32_t*>(FlagAddress(G2_SEQUENCE, 3, line));
                    flexDpPages_.Resume(Begin(a.experts / 2U), Total(), uint32_t(ReadGmByPassDCache(release)));
                    DataSyncBarrier<MemDsbT::ALL>();
                }
                MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DP_REDUCE);
                // On early owners this fixed interval includes any dX bursts
                // scheduled between dP batches. Per-send dX intervals remain visible.
                OwnerDpPair pair{};
                pair.tail.SetBatch(DpBatchRows(a.ffn));
                const bool balance = gradientTiles_.balanceOwner;
                const uint32_t peerLine = balance ? GetBlockNum() + OwnerDpTail::Peer(worker) : 0U;
                if (balance) {
                    // Upper halves 0/1, 2/3 and 4 are SUM, page and fold handoffs.
                    // One AIV1 writes each upper-half line of slot 5 exactly once.
                    pair.mine = reinterpret_cast<__gm__ int32_t*>(FlagAddress(G2_SEQUENCE, 5, GetBlockNum() + worker));
                    pair.other = reinterpret_cast<__gm__ int32_t*>(FlagAddress(G2_SEQUENCE, 5, peerLine));
                }
                // At most one assist. Publish before waiting. A donor sees an
                // already completed peer and never waits for another response.
                for (uint32_t pass = 0; pass < 2; ++pass) {
                    ComputeFlexDp(splitDxAndDp ? VCore() / 2 : VCore(), splitDxAndDp ? GetBlockNum() : VCores(),
                                  overlapDp ? &combineExpert : nullptr, overlapDp ? &combineSequence : nullptr,
                                  UINT32_MAX, balance ? &pair : nullptr);
                    if (!balance || pass || pair.tail.donated) break;
                    PublishFlag(G2_SEQUENCE, 5, GetBlockNum() + worker, OwnerDpTail::finished);
                    if (!ReadGmByPassDCache(pair.other)) {
#ifdef DEEPEP_MEGAMOE_TIMER
                        MegaMoeTrainTimerPassiveScope waiting(timer_, MegaMoeTrainTimer::AIV_BW_OWNER_DW1_WAIT,
                            0, worker, 1U, UINT32_MAX, 1U, 1U, 0U, 0U, 0x4503);
#endif
                        WaitFlagValue(G2_SEQUENCE, 5, peerLine, 1U);
                    }
                    const uint32_t reply = uint32_t(ReadGmByPassDCache(pair.other));
                    if (reply == OwnerDpTail::finished) break;
                    DataSyncBarrier<MemDsbT::ALL>();
                    // With early handoff, AIV1 seals the extended prefix in
                    // slot 2. Otherwise only AIV0 committed pages (slot 3).
                    const uint32_t source = OwnerDpTail::PrefixSlot((a.backwardTransportFlags & kDpHandoff) != 0U);
                    auto* release = reinterpret_cast<__gm__ int32_t*>(FlagAddress(G2_SEQUENCE, source, peerLine));
                    flexDpPages_.Resume(Begin(a.experts / 2U), Total(), uint32_t(ReadGmByPassDCache(release)));
                    pair.tail.assistFirst = reply - OwnerDpTail::bias;
                }
            }
            if (overlapDp) drainDx();
        }

        for (uint32_t e = 0; e < a.experts; ++e)
            // A replicated empty home is initialized by SumTile from zero.
            // A separate late zero would race the early owner dW2 write.
            if (!Rows(e) && (!a.balanceMap || (e < a.experts / 2 && !gradientTiles_.SharedHome(e)))) {
                const uint64_t dw2Bytes = uint64_t(a.hidden) * a.ffn * WeightGradBytes();
                Zero(a.dw1 + 2 * e * dw2Bytes, 2 * dw2Bytes);
                Zero(a.dw2 + e * dw2Bytes, dw2Bytes);
            }

        if (preReducePlan_.pending) {
            gradientTiles_.DrainPreReduce(preReducePlan_, worker, GetBlockNum(), /*wait=*/true);
        }
        if (tsRsgPlan_.pending) {
            gradientTiles_.DrainTsRsg(tsRsgPlan_, worker, GetBlockNum(), /*wait=*/true);
        } else if (tsRsgLane) {
            gradientTiles_.CompleteTsRsgHandoff(tsRsgPlan_);
        }
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (tsRsgAssistAiv1) {
            RetireDxPut();
            __gm__ uint64_t* base = TwoLevelFlagBase(gradientTiles_, a.rank, gradientTiles_.home);
            __gm__ uint64_t* arr = base + (64U + worker) * MegaMoeBalance::kEpochLineWords;
            __gm__ uint64_t* rep = base + (80U + worker) * MegaMoeBalance::kEpochLineWords;
            DataSyncBarrier<MemDsbT::ALL>();
            WriteGmByPassDCache(arr, uint64_t{1});
            DataSyncBarrier<MemDsbT::ALL>();
            uint64_t reply = 0ULL;
            do {
                reply = ReadGmByPassDCache(rep);
            } while (reply == 0ULL);
            if ((reply & MegaMoeBalance::GradientTiles::kTsRsgAssistTag) != 0ULL) {
                gradientTiles_.BindAssistTsRsgUdma(
                    Addr(a.ownerDwScratch), worker, GetBlockNum(), BackwardUdmaQueue(),
                    MegaMoeBalance::GradientTiles::kOwnerScratchTotalTiles, tsRsgReserveOwner,
                    MegaMoeBalance::GradientTiles::kOwnerWeightLanes);
                if (replayByExpert) {
                    if (PeerwiseSourceReady()) {
                        for (uint32_t r = 0; r < a.world; ++r) WaitReplaySource(r);
                    } else {
                        for (uint32_t r = 0; r < a.world; ++r) {
                            if (r == a.rank) continue;
                            auto* signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(r) * 64));
                            while (ReadGmByPassDCache(signal) < int32_t(a.generation)) {}
                        }
                    }
                    DataSyncBarrier<MemDsbT::ALL>();
                }
                gradientTiles_.CollectTsRsg(tsRsgPlan_);
                if (tsRsgPlan_.pending) {
                    const uint32_t cutM = static_cast<uint32_t>((reply >> 40) & 0xFFULL);
                    const uint32_t cutG = static_cast<uint32_t>((reply >> 24) & 0xFFFFULL);
                    const uint32_t cutT = static_cast<uint32_t>(reply & 0xFFFFFFULL);
                    tsRsgPlan_.nextMatrix = static_cast<uint8_t>(cutM);
                    tsRsgPlan_.nextGroup = static_cast<uint16_t>(cutG);
                    tsRsgPlan_.nextTile = static_cast<uint16_t>(cutT);
                    tsRsgPlan_.handoffMatrix = static_cast<uint8_t>(cutM);
                    tsRsgPlan_.handoffGroup = static_cast<uint8_t>(cutG);
                    tsRsgPlan_.handoffCut = static_cast<uint16_t>(cutT);
                    tsRsgPlan_.assistParity = 2U;
                    gradientTiles_.DrainTsRsg(tsRsgPlan_, worker, GetBlockNum(), /*wait=*/true);
                }
            }
        }
#endif
        if (earlyOwner) {
            if (!ownerLane) FenceReturnedDxDp();
        } else {
            RankFence(1);
        }
        bool foldHere = !ownerLane;
        if (ownerLane) {
            if (!earlyOwner) runOwnerNodeDrain(true);
            // AIV0 wrote exactly one decision in DrainReady. Only a fully
            // completed drain may take the second fold. A late request
            // leaves it with AIV1 regardless of whether SUM could be split.
            foldHere = ownerFold && drain.takeFold;
            if (foldHere) {
                WaitFlagValue(G2_SEQUENCE, 4, GetBlockNum() + worker, 1U);
                DataSyncBarrier<MemDsbT::ALL>();
            }
        } else {
            if (shared) {
                for (uint32_t i = 0; i < GetBlockNum(); ++i) WaitFlagValue(SHARED_CUBE, 0, i, kSharedComplete);
            }
            if (ownerFold) {
                // AIV0 may read the returned payload only after *both*
                // phase 1 and shared gradient completion on its partner.
                DataSyncBarrier<MemDsbT::ALL>();
                PublishFlag(G2_SEQUENCE, 4, GetBlockNum() + worker, 1U);
            }
        }
        if (foldHere) {
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_UNPERMUTE);
            // The dP partition still includes donated folds even when
            // the double-buffered dX path uses one logical worker per pair.
            const uint32_t foldWorker = ownerFold ? worker + (ownerLane ? GetBlockNum() : 0U)
                                                  : splitOwner ? worker : VCore();
            CombinePipelined(true, foldWorker, splitOwner && !ownerFold ? GetBlockNum() : VCores(), splitOwner);
        }
        // The final fence protects both scratch and published partials.
        // No helper may delay delivery of the dX/dP payloads to its peers.
        if (assistOwner && !ownerLane) {
            DataSyncBarrier<MemDsbT::ALL>();
            WriteGmByPassDCache(handoff.aiv1Arrived, int32_t(1));
            DataSyncBarrier<MemDsbT::ALL>();
            int32_t status = 0;
            {
                do {
                    status = ReadGmByPassDCache(handoff.aiv0Done);
                } while (status == 0);
            }
            if (ownerFold && status != MegaMoeBalance::OwnerComplete) {
#ifdef DEEPEP_MEGAMOE_TIMER
                // AIV1 already used its fixed UNPERMUTE slot before requesting
                // the handoff. Keep both spans and the gap between them. The
                // dynamic record carries one logical fold worker, not a row.
                MegaMoeTrainTimerPassiveScope fallback(timer_, MegaMoeTrainTimer::AIV_BW_DP_SEND,
                    0, worker + GetBlockNum(), 1U, UINT32_MAX, 1U, 1U, 0U, 0U, 0x4505);
#endif
                CombinePipelined(true, worker + GetBlockNum(), VCores(), true);
            }
            if (status == MegaMoeBalance::AssistSum) {
                DataSyncBarrier<MemDsbT::ALL>();
                drain.assisting = flexOwner;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                // FenceReturnedDxDp() / RankFence(1) has already quieted every AIV1
                // token QP across all 32 workers; reuse each AIV1 core's own
                // BackwardUdmaQueue() in dense mode so L1-cached queue state stays
                // core-local and assisting AIV1 cores run pipelined UDMA GET.
                if (a.backwardTransportFlags & kOwnerGetMask) {
                    gradientTiles_.BindAssistUdma(Addr(a.ownerDwScratch), VCore() / 2U, GetBlockNum(),
                                                  MegaMoeBalance::GradientTiles::kOwnerWeightLanes,
                                                  BackwardUdmaQueue());
                }
#endif
                gradientTiles_.StartAdaptiveAssistDrain(drain, VCore() / 2, GetBlockNum(), Addr(a.dw1), Addr(a.dw2),
                                                        true, handoff.midBase, handoff.midStrideInts);
                gradientTiles_.DrainReady(drain, GetBlockNum(), true, timer_);
            }
        }
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        if (ownerNodeEligible && !splitOwner) {
            RunOwnerNodeHelperImpl(a, peer, gradientTiles_, drain, ownerNodePerWorkerCap, BackwardUdmaQueue());
        }
#endif
        RankFence(2);
        WaitWorkers(DW_DONE, 0, GetBlockNum());
        VectorPublish();
    } else {
        // Both layouts can borrow after the token producers release their inputs.
        // A transposed shared dW1 is one joint projection in BackwardMxProjection.
        borrowShared_ = shared && replayByExpert && a.shared.mxDy.data && a.balanceMap &&
                        UsesReplicaSchedule();
        const bool sharedUsesPersistentGemm =
            MegaMoeFlexTrain::kOnly ||
            (shared && a.shared.mxDy.data && !a.shared.recompute &&
             (HasSavedGateUp(SaveMode()) || !a.rowMajorRecomputeWeight));
        if (shared && !sharedUsesPersistentGemm) {
            ComputeSharedDhp();
            if (a.shared.mxDy.data) {
                // The local dHp GEMM has released its hard events before these gradients use them.
                KernelGemm sharedGemm(*cubeResource_);
                ComputeStreamedSharedGradients(&sharedGemm);
            } else {
                ComputeStreamedSharedGradients(nullptr);
            }
            if (!borrowShared_) PublishFlag(SHARED_CUBE, 0, GetBlockIdx(), kSharedComplete);
        }
        const bool recompute = SaveMode() == kSaveNone;
        if (!shared && !replayByExpert)
            CubeWait();
        else if (replayAfterDispatch && recompute)
            WaitWorkers(REPLAY_READY, 0, GetBlockNum());
        // Row-major and column-major MMADs own the same hard events. Finish
        // and release the row-major context before constructing the dB one.
        if (recompute && a.rowMajorRecomputeWeight) {
            KernelGemmFor<Row> rowGemm(*cubeResource_);
            RecomputeGateUp<Row>(rowGemm, replayBeforeDispatch);
        }
        KernelGemm persistentGemm(*cubeResource_);
        cubeGemm = &persistentGemm;
        if (sharedUsesPersistentGemm) {
            {
                const auto& s = a.shared;
                MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS);
                auto* ready = reinterpret_cast<__gm__ int32_t*>(s.waveFlags);
                const bool streamDy = StreamsSharedDy();
                // Full dY completion covers any prefetched row in the tail/local layout.
                if (s.quantizeBackwardTokens && !streamDy)
                    MegaMoeImpl::WaitUntilGmFlagAtLeast(SharedDyReady(0), VCores());
                const auto params = MakeReceivedParams(Addr(s.mxDy.data), Addr(s.mxW2T.data), Addr(s.mxDy.scale),
                                               Addr(s.mxW2T.scale), Addr(s.dh), s.m, s.f, s.h,
                                   s.useRoutedQuantizedInput ? a.dyRowBytes : 0U);
                const uint32_t cols = (s.f + 255) / 256;
                const uint32_t total = ((s.m + 255) / 256) * cols;
                uint32_t readyGroup = UINT32_MAX;
                for (uint32_t job = GetBlockIdx(); job < total; job += GetBlockNum()) {
                    const uint32_t row = job / cols;
                    const uint32_t left = s.m - row * 256, rows = left < 256 ? left : 256;
                    const uint32_t next = job + GetBlockNum();
                    if (streamDy && row != readyGroup) {
                        const uint32_t dyGroups = s.m / MegaMoeImpl::kMxSharedBackwardRows;
                        const uint32_t first = row * VCores() / dyGroups;
                        const uint32_t last = ((row + 1U) * VCores() - 1U) / dyGroups;
                        MegaMoeImpl::WaitUntilGmFlagAtLeast(SharedDyReady(row), last - first + 1);
                        readyGroup = row;
                    }
                    MegaMoeTrainTimerPassiveScope actual(timer_, MegaMoeTrainTimer::AIC_BW_DHP, 0, row * 256,
                                                        rows, job % cols, 256, 256, 0, 0, 0x4120);
                    cubeGemm->Run(params, job, row, job % cols, 0xffffffffU, false, false, true);
                    if (next < total) {
                        cubeGemm->PrefetchNext(params, next, next / cols, next % cols, false, true,
                                               !streamDy || next / cols == readyGroup);
                    }
                    // AIV0 waits for the full N width of the oldest M row.
                    // Release each completed tile after FIX so the first row
                    // need not wait for this core's remaining row tiles.
                    SyncFunc<HardEvent::FIX_S>();
                    DataSyncBarrier<MemDsbT::ALL>();
                    AscendC::AtomicAdd(ready + row * MegaMoeImpl::INT_CACHELINE, 1);
                    DataSyncBarrier<MemDsbT::ALL>();
                }
            }
            ComputeStreamedSharedGradients(&persistentGemm);
            if (!borrowShared_) PublishFlag(SHARED_CUBE, 0, GetBlockIdx(), kSharedComplete);
        }
        if (recompute && !a.rowMajorRecomputeWeight && !FlexRecomputeParams(a))
            RecomputeGateUp<Col>(persistentGemm, replayBeforeDispatch);
        // Early, borrowed and ordinary consumers must use the same first
        // job. The six-lane rotation only applies to a 2+4 tile remainder.
        ownerCubeSchedule_ = UsesFlexVectorPath() && hasCachedOffsets_ &&
                             GetBlockNum() == kFlexWorkers && UsesWholeDxRows() && (readyGrad_ || !UsesUdmaDxHalves());
        rotateCubeJobs_ = ownerCubeSchedule_ &&
                          FitsWeightRotation(GetBlockNum(), a.hidden, a.ffn);
        guestPipe_ = ownerCubeSchedule_ && readyGrad_ && (a.backwardTransportFlags & kGuestPipe);
        if (guestPipe_) {
            uint32_t groups = 0, largestGuest = 0;
            for (uint32_t e = 0; e < a.experts; ++e) {
                const uint32_t rows = Rows(e);
                groups += (rows + 255U) / 256U;
                if (e >= a.experts / 2 && rows > largestGuest) largestGuest = rows;
            }
            guestWeightPhase_ = GuestWeightPhase(groups, largestGuest, DxColumns());
        }
        // FlexBal uses its own per-slot owner and guest schedule.
        if (!a.balanceMap) dw1Phase_ = Dw1RotationPhase(Dw1Tiles(), ActiveExpertsBefore(a.experts), GetBlockNum());
        dw1Expert_ = 0;
        priorityDw1_ = bool(a.balanceMap);
        SelectDw1Expert();
        dw1Job_ = FirstDw1Job();
        dw1GradReady_ = 0;
        dw1XReady_ = 0;
        uint32_t tailMask = 0;
        if (readyGrad_) {
            for (uint32_t e = 0; e < a.experts; ++e) {
                if (Rows(e)) {
                    // For a non-rotated shape use the exact same start as the
                    // final drain, including its half-round balancing rule.
                    readyDw1_.first[e] = Dw1FirstForSlot(e);
                    if (UsesXStripes(e, Rows(e))) readyDw1_.xStriped |= 1U << e;
                }
                if (!Rows(e) || readyDw1_.first[e] >= 2U * Dw2Jobs()) readyDw1_.exhausted |= 1U << e;
            }
            // Split each donor between two receivers. Bound the extra work on
            // each receiver to two half-stripes and never move a shared home.
            constexpr uint32_t tail = 2U;
            if (ownerCubeSchedule_ && gradientTiles_.prefetchRemote && gradientTiles_.fp32 &&
                gradientTiles_.packedPartials && (a.backwardTransportFlags & kOwnerAllPeerGet)) {
                uint32_t guestsCount = gradientTiles_.indexedGuests;
                if (gradientTiles_.TwoLevelActive() && guestsCount != UINT32_MAX &&
                    guestsCount <= MegaMoeBalance::GradientTiles::kIndexedGuests) {
                    const uint32_t rpn = gradientTiles_.preReduceNodeRanks;
                    const uint32_t selfNode = a.rank / rpn;
                    uint32_t collapsed = 0U;
                    uint64_t nodeMask[MegaMoeBalance::GradientTiles::kSnapshotHomes]{};
                    uint64_t word = 0ULL;
                    for (uint32_t j = 0U; j < guestsCount; ++j, word >>= 16U) {
                        if (j % 4U == 0U) {
                            word = AscendC::ReadGmByPassDCache(gradientTiles_.HomeMaskWord() + 1U + j / 4U);
                        }
                        const uint32_t local = (word >> MegaMoeBalance::GradientTiles::kSnapshotIdBits) &
                                               (MegaMoeBalance::GradientTiles::kSnapshotHomes - 1U);
                        const uint32_t id = word & (MegaMoeBalance::GradientTiles::kSnapshotSlots - 1U);
                        const uint32_t p = id / a.experts;
                        const uint32_t node = p / rpn;
                        if (node == selfNode || node >= 64U) {
                            ++collapsed;
                        } else if (!(nodeMask[local] & (1ULL << node))) {
                            nodeMask[local] |= (1ULL << node);
                            ++collapsed;
                        }
                    }
                    guestsCount = collapsed;
                }
                const uint32_t sharedCount = SharedHomeCount(gradientTiles_);
                const bool lowFanInCorr =
                    sharedCount >= 2U && gradientTiles_.indexedGuests != UINT32_MAX &&
                    gradientTiles_.indexedGuests <= 4U * sharedCount;
                const uint32_t home = a.experts / 2U;
                for (uint32_t i = 0; !lowFanInCorr && i < home && i < tail; ++i) {
                    const uint32_t e = home - 1U - i;
                    if (gradientTiles_.SharedHome(e) || !Rows(e)) break;
                    const uint32_t k = (Rows(e) + 63U) / 64U * 64U;
                    if (!ShouldShareDw1(kFlexWorkers, kOwnerGetLanes, guestsCount,
                                        2U * Dw2Jobs(), k, gradientTiles_.TsRsgActive())) break;
                    tailMask |= 1U << e;
                    if (GetBlockIdx() >= kOwnerGetLanes) {
                        readyDw1_.retired[e] = OwnedTileMask(readyDw1_.first[e], 2U * Dw2Jobs());
                        readyDw1_.exhausted |= 1U << e;
                    }
                }
            }
        }
        dw1TailMask_ = tailMask;
        ComputeDBTiles();
        if (borrowShared_) {
            // Every dZ producer released activation first. A completed dZ
            // count covers both stages even when no dW job was borrowed.
            if (sharedGradientJob_ <= 1U) {
                WaitFlagValue(SHARED_VECTOR, 0, MegaMoeSharedBF16::TokenDzSlot(),
                              MegaMoeSharedBF16::TokenDzTarget());
            }
            while (sharedGradientJob_ < MegaMoeSharedBF16::kSharedMxGradientJobs) RunSharedGradient();
        }
        ComputeEarlyDw2();
        ComputeWgrad(tailMask);
        CubeWait();
    }
}
