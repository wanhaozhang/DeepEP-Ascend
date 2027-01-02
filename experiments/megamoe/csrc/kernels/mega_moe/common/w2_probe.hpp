// Bounded read-only CQE probe for W2 async replica GETs on Ascend950 UDMA
// (non-relay, shared-Jetty safe; SHMEM commit f0eab21fc8c43279df1ffffc13fb50693c7f838d).
// Never mutates SHMEM SQ/CQ state, doorbell, or cq_tail; retirement always uses
// aclshmemx_udma_qp_quiet.
#pragma once
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
namespace MegaMoeImpl {
struct W2Probe {
    __gm__ aclshmemi_udma_queue_state_t* state = nullptr;
    uint64_t base = 0;
    uint32_t stride = 0, tail = 0, next = 0, target = 0;
    uint32_t peer = 0, qp = 0, wave = 0;

    // One AIV1 owns each weight QP across all peers. The window pins ONE
    // physical queue through quiet, even on a shared Jetty. A required tail
    // can extend this projection but may never change the queue or the slot.
    __aicore__ inline void Capture(uint32_t owner, uint32_t id, uint32_t batches, uint32_t now)
    {
        static_assert(!ACLSHMEM_RELAY_SUPPORTED);
        auto* info = aclshmemi_udma_qp_info_fetch();
        auto* table = aclshmemi_udma_active_table(info);
        const uint32_t index = owner * info->qp_num + id;
        auto* sq = reinterpret_cast<__gm__ aclshmemi_udma_wq_ctx_t*>(table->sq_ptr) + index;
        auto* cq = reinterpret_cast<__gm__ aclshmemi_udma_cq_ctx_t*>(table->scq_ptr) + index;
        auto* queue = reinterpret_cast<__gm__ aclshmemi_udma_queue_state_t*>(cq->state_addr);
        if (!queue || sq->state_addr != cq->state_addr || !cq->buf_addr ||
            cq->cqe_size < sizeof(aclshmemi_jfc_cqe_ctx_t)) trap();
        if (!state) {
            state = queue;
            base = cq->buf_addr;
            stride = cq->cqe_size;
            target = next = tail = queue->cq_tail;
            peer = owner;
            qp = id;
            wave = now;
        }
        // Flush accounts once per aggregate, NOT per data/scale WQE. All
        // counters use uint32 modular subtraction, including a zero target.
        const uint32_t count = queue->cqe_cnt;
        if (state != queue || peer != owner || qp != id || base != cq->buf_addr ||
            stride != cq->cqe_size || queue->cq_tail != tail || count - target != batches ||
            count - tail >= shm::UDMA_CQ_DEPTH_DEFAULT) trap();
        target = count;
    }

    __aicore__ inline bool Ready()
    {
        constexpr uint32_t depth = shm::UDMA_CQ_DEPTH_DEFAULT;
        static_assert((depth & (depth - 1U)) == 0U);
        // Incremental, bounded, no retry of a stale owner in this turn.
        for (uint32_t i = 0; i < 4U && next != target; ++i) {
            auto* entry = reinterpret_cast<__gm__ aclshmemi_jfc_cqe_ctx_t*>(base + stride * (next & (depth - 1U)));
            dcci_cachelines(reinterpret_cast<__gm__ uint8_t*>(entry), sizeof(aclshmemi_jfc_cqe_ctx_t));
            if (entry->owner == ((next / depth) & 1U)) return false;
            if (entry->status || entry->substatus) trap();
            ++next;
        }
        return next == target;
    }

    __aicore__ inline void Check(uint32_t owner, uint32_t id) const
    {
        if (!state || owner != peer || id != qp || state->cq_tail != tail || state->cqe_cnt != target) trap();
    }
};
} // namespace MegaMoeImpl
#endif
