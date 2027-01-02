// Copyright (c) 2026, Lu Lu
// Modified by guofanfeng 2026
// Modified by xixing 2026

#pragma once

#include <cstdint>
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#include "kernel_operator.h"
#define MEGA_MOE_UNPERMUTE_HOST_DEVICE __host_aicore__
#else
#define MEGA_MOE_UNPERMUTE_HOST_DEVICE
#endif

namespace MegaMoeBF16Routing {

struct UnpermutePlan {
    // Ascend 950 hybrid SIMD+SIMT kernels reserve 8 KiB system + 32 KiB SIMT DCache (216 KiB usable UB),
    // matching moonep_rank.cpp::kAscend950MixedUbSizeBytes.
    static constexpr uint32_t kHybridUbBytes = 216U * 1024U;
    static constexpr uint32_t kInterleaveRows = 4;
    static constexpr uint32_t kIndexElements = 1024;
    static constexpr uint32_t kIndexBytes = kIndexElements * sizeof(int32_t);
    static constexpr uint32_t kOutputRows = 2;
    static constexpr uint32_t kMinInputRows = 2;
    static constexpr uint32_t kMaxInputRows = 4;
    static constexpr uint32_t kFp32Rows = 2;
    bool enabled = false;
    uint32_t rowBytes = 0;
    uint32_t inputSlots = 0;
    uint32_t bf16Rows = 0;
    uint32_t batchTokens = 0;

    MEGA_MOE_UNPERMUTE_HOST_DEVICE constexpr UnpermutePlan(uint32_t hidden, uint32_t topK, uint32_t ubBytes)
    {
        const uint64_t bytes = uint64_t{hidden} * sizeof(uint16_t);
        const uint64_t fp32Bytes = uint64_t{kFp32Rows} * hidden * sizeof(float);
        const uint64_t minScratchBytes = (kOutputRows + kMinInputRows) * bytes + fp32Bytes;
        if (hidden == 0 || bytes % 32 != 0 || topK == 0 || topK > kIndexElements ||
            minScratchBytes + kIndexBytes > ubBytes) {
            return;
        }
        enabled = true;
        rowBytes = static_cast<uint32_t>(bytes);
        const uint64_t maxScratchBytes = (kOutputRows + kMaxInputRows) * bytes + fp32Bytes;
        inputSlots = (maxScratchBytes + kIndexBytes <= ubBytes) ? kMaxInputRows : kMinInputRows;
        bf16Rows = kOutputRows + inputSlots;
        batchTokens = kIndexElements / topK;
    }

    MEGA_MOE_UNPERMUTE_HOST_DEVICE constexpr uint32_t BatchCount(uint32_t remaining) const
    {
        return remaining < batchTokens ? remaining : batchTokens;
    }
};

}  // namespace MegaMoeBF16Routing

#undef MEGA_MOE_UNPERMUTE_HOST_DEVICE
