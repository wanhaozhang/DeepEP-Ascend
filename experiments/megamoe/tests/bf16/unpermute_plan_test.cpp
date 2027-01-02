// Copyright (c) 2026, FlexBal contributors
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_unpermute_plan.hpp"

using MegaMoeBF16Routing::UnpermutePlan;

constexpr uint32_t ub = UnpermutePlan::kHybridUbBytes;
static_assert(ub == 216 * 1024);
constexpr UnpermutePlan plan(2048, 16, ub);
static_assert(plan.enabled && plan.inputSlots == 4 && plan.bf16Rows == 6 && plan.rowBytes == 4096);
static_assert(plan.BatchCount(0) == 0 && plan.BatchCount(12) == 12 && plan.BatchCount(140) == 64);

// Six BF16 rows, two FP32 rows and the index table fit exactly in 44 KiB at H=2048.
constexpr uint32_t fourSlots = 44 * 1024;
static_assert(UnpermutePlan(2048, 16, fourSlots).inputSlots == 4);
static_assert(UnpermutePlan(2048, 16, fourSlots - 1).inputSlots == 2);
static_assert(UnpermutePlan(7168, 8, ub).inputSlots == 4);
static_assert(UnpermutePlan(12288, 8, ub).inputSlots == 2);
constexpr UnpermutePlan twoSlots(13568, 16, ub);
static_assert(twoSlots.enabled && twoSlots.inputSlots == 2 && twoSlots.bf16Rows == 4);
static_assert(!UnpermutePlan(13568, 16, ub - 1).enabled);
static_assert(!UnpermutePlan(14336, 8, ub).enabled);

static_assert(UnpermutePlan(2048, 1, ub).batchTokens == 1024);
static_assert(UnpermutePlan(2048, 3, ub).batchTokens == 341);
static_assert(UnpermutePlan(2048, 1024, ub).batchTokens == 1);
static_assert(!UnpermutePlan(2048, 1025, ub).enabled);
static_assert(!UnpermutePlan(2048, 0, ub).enabled);
static_assert(!UnpermutePlan(0, 16, ub).enabled);
static_assert(!UnpermutePlan(2056, 16, ub).enabled);
static_assert(!UnpermutePlan(1U << 28, 16, ub).enabled);
