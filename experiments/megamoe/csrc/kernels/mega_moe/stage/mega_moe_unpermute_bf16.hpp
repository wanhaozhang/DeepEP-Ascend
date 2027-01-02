// Copyright (c) 2026, Lu Lu
// Modified by guofanfeng 2026
// Modified by xixing 2026

#pragma once

#include "kernel_operator.h"
#include <type_traits>
#include "common/mega_moe_utils.hpp"
#include "common/mega_moe_shared_bf16_args.hpp"
#include "common/mega_moe_unpermute_plan.hpp"

namespace MegaMoeBF16Routing {

template <bool HasDropped = false>
__aicore__ inline void LoadUnpermuteInput(AscendC::LocalTensor<bfloat16_t> input,
                                          AscendC::GlobalTensor<bfloat16_t> expandedX, int32_t row, uint32_t hidden,
                                          uint32_t slot)
{
    using namespace AscendC;
    if (HasDropped && row < 0) {
        return;
    }
    const auto event = static_cast<TEventID>(slot);
    WaitFlag<HardEvent::V_MTE2>(event);
    DataCopy(input, expandedX[uint64_t{static_cast<uint32_t>(row)} * hidden], hidden);
    SetFlag<HardEvent::MTE2_V>(event);
}

__aicore__ inline void AccumulateUnpermuteRoute(AscendC::LocalTensor<float> sum, AscendC::LocalTensor<float> converted,
                                                AscendC::LocalTensor<bfloat16_t> input, uint32_t length, bool first,
                                                bool applyWeight = false, float weight = 1.0F)
{
    using namespace AscendC;
    auto value = first ? sum : converted;
    Cast(value, input, RoundMode::CAST_NONE, length);
    if (!first) PipeBarrier<PIPE_V>();
    if (applyWeight)
        MegaMoeImpl::AccumulateRoute<true, true>(sum, value, length, first, weight);
    else
        MegaMoeImpl::AccumulateRoute<false, true>(sum, value, length, first);
    PipeBarrier<PIPE_V>();
}

// The old output pass consumed the rounded routed result. Keep that BF16
// rounding before adding the already-rounded shared GEMM result.
__aicore__ inline void AddSharedOutput(AscendC::LocalTensor<bfloat16_t> result, AscendC::LocalTensor<float> routed,
                                       AscendC::LocalTensor<float> shared, uint32_t length)
{
    using namespace AscendC;
    Cast(routed, result, RoundMode::CAST_NONE, length);
    PipeBarrier<PIPE_V>();
    Add(routed, routed, shared, length);
    PipeBarrier<PIPE_V>();
    Cast(result, routed, RoundMode::CAST_RINT, length);
}

template <typename TopkWeightT>
__aicore__ inline float RouteWeight(GM_ADDR address, uint64_t route)
{
    if constexpr (std::is_same_v<TopkWeightT, float>) {
        AscendC::GlobalTensor<float> weights;
        weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(address));
        return weights.GetValue(route);
    } else {
        AscendC::GlobalTensor<uint16_t> weights;
        weights.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(address));
        union FloatBits {
            uint32_t bits;
            float value;
        };
        FloatBits word{static_cast<uint32_t>(weights.GetValue(route)) << 16U};
        return word.value;
    }
}

__aicore__ inline void WaitSharedRow(__gm__ int32_t* ready, uint64_t row, uint32_t hidden, uint32_t& lastGroup)
{
    if (!ready) return;
    const uint32_t group = row / MegaMoeImpl::kSharedDownRows;
    if (group == lastGroup) return;
    const uint32_t tiles = 1 + (hidden - 1) / MegaMoeImpl::kSharedDownColumns;
    MegaMoeImpl::WaitUntilGmFlagAtLeast(ready + group * MegaMoeImpl::INT_CACHELINE, tiles);
    lastGroup = group;
}

// Called only after Combine completion and the existing cross-rank barrier.
// False selects the bounded-scratch path below.
template <typename TopkWeightT = bfloat16_t, bool Backward = false, bool HasDropped = false>
__aicore__ inline bool TryUnpermute(GM_ADDR indicesAddr, GM_ADDR expandedXAddr, GM_ADDR outputAddr, uint32_t hidden,
                                    uint32_t topK, uint32_t tokenBegin, uint32_t tokenCount, uint32_t ubBytes,
                                    GM_ADDR weightsAddr = nullptr, bool applyWeights = false,
                                    GM_ADDR sharedAddr = nullptr, __gm__ int32_t* sharedReady = nullptr,
                                    uint32_t groupStride = 1U)
{
    using namespace AscendC;
    const UnpermutePlan plan(hidden, topK, ubBytes);
    if (!plan.enabled) {
        return false;
    }
    if (tokenCount == 0) {
        return true;
    }

    TPipe pipe;
    TBuf<> rowsBuf;
    TBuf<> fp32Buf;
    TBuf<> indicesBuf;
    pipe.InitBuffer(rowsBuf, plan.bf16Rows * plan.rowBytes);
    pipe.InitBuffer(fp32Buf, UnpermutePlan::kFp32Rows * hidden * sizeof(float));
    pipe.InitBuffer(indicesBuf, UnpermutePlan::kIndexBytes);
    auto rows = rowsBuf.Get<bfloat16_t>();
    auto sum = fp32Buf.Get<float>();
    auto converted = sum[hidden];
    auto indices = indicesBuf.Get<int32_t>();
    GlobalTensor<int32_t> indicesGm;
    GlobalTensor<bfloat16_t> expandedX;
    GlobalTensor<bfloat16_t> output, shared;
    indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indicesAddr));
    expandedX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(expandedXAddr));
    expandedX.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outputAddr));

    if (sharedAddr) shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sharedAddr));

    for (uint32_t slot = 0; slot < plan.inputSlots; ++slot) {
        SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    }
    SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
    uint32_t lastSharedGroup = UINT32_MAX;
    for (uint32_t offset = 0; offset < tokenCount;) {
        const uint32_t count = groupStride > 1U ? UnpermutePlan::kInterleaveRows
                                                : plan.BatchCount(tokenCount - offset);
        const uint64_t begin = uint64_t{tokenBegin} + uint64_t{offset} * groupStride;
        // Scalar must finish reading the old index batch before MTE2 reuses UB.
        SyncFunc<HardEvent::S_MTE2>();
        DataCopyPad(indices, indicesGm[begin * topK],
                    DataCopyExtParams{1U, count * topK * uint32_t{sizeof(int32_t)}, 0U, 0U, 0U},
                    DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
        SyncFunc<HardEvent::MTE2_S>();
        const uint32_t prime = topK < plan.inputSlots ? topK : plan.inputSlots;
        for (uint32_t token = 0; token < count; ++token) {
            const uint32_t outputSlot = (offset + token) % UnpermutePlan::kOutputRows;
            const auto outputEvent = outputSlot == 0 ? EVENT_ID4 : EVENT_ID5;
            auto result = rows[outputSlot * hidden];
            const uint32_t indexBase = token * topK;

            // Prime up to four input slots before consuming slot 0 so MTE2
            // gathers overlap FP32 accumulation even on narrow H=2048 rows.
            for (uint32_t slot = 0; slot < prime; ++slot) {
                LoadUnpermuteInput<HasDropped>(rows[(UnpermutePlan::kOutputRows + slot) * hidden], expandedX,
                                               indices.GetValue(indexBase + slot), hidden, slot);
            }
            for (uint32_t expert = 0; expert < topK; ++expert) {
                const uint32_t inputSlot = expert % plan.inputSlots;
                const auto inputEvent = static_cast<TEventID>(inputSlot);
                auto input = rows[(UnpermutePlan::kOutputRows + inputSlot) * hidden];
                if (!HasDropped || indices.GetValue(indexBase + expert) >= 0) {
                    WaitFlag<HardEvent::MTE2_V>(inputEvent);
                    const float weight =
                        applyWeights
                            ? RouteWeight<TopkWeightT>(weightsAddr, (begin + token) * topK + expert)
                            : 1.0F;
                    if constexpr (Backward) {
                        // Match the legacy dX reduction, including addition of +0 to slot 0.
                        AccumulateUnpermuteRoute(sum, converted, input, hidden, expert == 0);
                        if (expert == 0) {
                            Adds(sum, sum, 0.0F, hidden);
                            PipeBarrier<PIPE_V>();
                        }
                    } else {
                        AccumulateUnpermuteRoute(sum, converted, input, hidden, expert == 0, applyWeights, weight);
                    }
                    SetFlag<HardEvent::V_MTE2>(inputEvent);
                } else if (expert == 0) {
                    Duplicate(sum, 0.0F, hidden);
                    PipeBarrier<PIPE_V>();
                }
                // The next valid slot can reuse this input buffer after a dropped route.
                if (expert + plan.inputSlots < topK) {
                    LoadUnpermuteInput<HasDropped>(
                        input, expandedX, indices.GetValue(indexBase + expert + plan.inputSlots), hidden, inputSlot);
                }
            }
            // Reusing a BF16 writeback slot must wait for its previous DMA.
            WaitFlag<HardEvent::MTE3_V>(outputEvent);
            const uint64_t row = begin + token;
            Cast(result, sum, RoundMode::CAST_RINT, hidden);
            if (sharedAddr) {
                auto input = rows[UnpermutePlan::kOutputRows * hidden];
                WaitSharedRow(sharedReady, row, hidden, lastSharedGroup);
                LoadUnpermuteInput(input, shared, row, hidden, 0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                PipeBarrier<PIPE_V>();
                Cast(converted, input, RoundMode::CAST_NONE, hidden);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                AddSharedOutput(result, sum, converted, hidden);
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(outputEvent);
            WaitFlag<HardEvent::V_MTE3>(outputEvent);
            DataCopy(output[row * hidden], result, hidden);
            SetFlag<HardEvent::MTE3_V>(outputEvent);
        }
        offset += count;
    }
    for (uint32_t slot = 0; slot < plan.inputSlots; ++slot) {
        WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    // Waits above retire both rings; drain the pipes before releasing their UB.
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
    return true;
}

template <typename TopkWeightT = bfloat16_t, bool HasDropped = false, bool Backward = false>
__aicore__ inline void UnpermuteByHiddenChunk(GM_ADDR indicesAddr, GM_ADDR expandedXAddr, GM_ADDR outputAddr,
                                              uint32_t hidden, uint32_t topK, uint32_t tokenBegin, uint32_t tokenCount,
                                              GM_ADDR weightsAddr = nullptr, bool applyWeights = false,
                                              GM_ADDR sharedAddr = nullptr, __gm__ int32_t* sharedReady = nullptr)
{
    using namespace AscendC;
    if (tokenCount == 0) {
        return;
    }
    constexpr uint32_t kChunkCols = 4096;
    const uint32_t chunkCols = hidden < kChunkCols ? hidden : kChunkCols;
    TPipe pipe;
    TBuf<> bf16Buf;
    TBuf<> fp32Buf;
    pipe.InitBuffer(bf16Buf, chunkCols * sizeof(bfloat16_t));
    pipe.InitBuffer(fp32Buf, 2 * chunkCols * sizeof(float));
    auto row = bf16Buf.Get<bfloat16_t>();
    auto sum = fp32Buf.Get<float>();
    auto converted = sum[chunkCols];
    GlobalTensor<int32_t> indices;
    GlobalTensor<bfloat16_t> expandedX;
    GlobalTensor<bfloat16_t> output, shared;
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indicesAddr));
    expandedX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(expandedXAddr));
    expandedX.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outputAddr));

    if (sharedAddr) shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sharedAddr));

    uint32_t lastSharedGroup = UINT32_MAX;
    for (uint64_t token = tokenBegin; token < uint64_t{tokenBegin} + tokenCount; ++token) {
        for (uint32_t col = 0; col < hidden; col += chunkCols) {
            const uint32_t remaining = hidden - col;
            const uint32_t count = remaining < chunkCols ? remaining : chunkCols;
            for (uint32_t route = 0; route < topK; ++route) {
                const auto index = static_cast<uint32_t>(indices.GetValue(token * topK + route));
                if (HasDropped && static_cast<int32_t>(index) < 0) {
                    if (route == 0) {
                        Duplicate(sum, 0.0F, count);
                        PipeBarrier<PIPE_V>();
                    }
                    continue;
                }
                DataCopy(row, expandedX[uint64_t{index} * hidden + col], count);
                SyncFunc<HardEvent::MTE2_V>();
                if constexpr (Backward) {
                    // Match the legacy dX reduction, including addition of +0 to slot 0.
                    AccumulateUnpermuteRoute(sum, converted, row, count, route == 0);
                    if (route == 0) {
                        Adds(sum, sum, 0.0F, count);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    const float weight =
                        applyWeights ? RouteWeight<TopkWeightT>(weightsAddr, token * topK + route) : 1.0F;
                    AccumulateUnpermuteRoute(sum, converted, row, count, route == 0, applyWeights, weight);
                }
                SyncFunc<HardEvent::V_MTE2>();
            }
            Cast(row, sum, RoundMode::CAST_RINT, count);
            if (sharedAddr) {
                PipeBarrier<PIPE_V>();
                Cast(sum, row, RoundMode::CAST_NONE, count);
                SyncFunc<HardEvent::V_MTE2>();
                WaitSharedRow(sharedReady, token, hidden, lastSharedGroup);
                DataCopy(row, shared[token * hidden + col], count);
                SyncFunc<HardEvent::MTE2_V>();
                Cast(converted, row, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, converted, count);
                PipeBarrier<PIPE_V>();
                Cast(row, sum, RoundMode::CAST_RINT, count);
            }
            SyncFunc<HardEvent::V_MTE3>();
            DataCopy(output[token * hidden + col], row, count);
            SyncFunc<HardEvent::MTE3_MTE2>();
            if constexpr (HasDropped) {
                // When every route for the next chunk/token is dropped, no MTE2 load or
                // MTE2_V wait precedes Cast(row, sum, ...); retire MTE3 before PIPE_V reuses `row`.
                SyncFunc<HardEvent::MTE3_V>();
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
}

}  // namespace MegaMoeBF16Routing
