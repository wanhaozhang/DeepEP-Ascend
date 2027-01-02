// Copyright (c) 2026, Lu Lu
// Host-only. Build with a C++17 compiler and -I experiments/megamoe/csrc.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_wgrad_schedule.hpp"
#include "kernels/mega_moe/common/mega_moe_gradient_tiles.hpp"
#include "kernels/mega_moe/stage/mega_moe_w8a8_early_dx.hpp"
#include "kernels/mega_moe/stage/mega_moe_w8a8_vector_pipeline.hpp"
#ifndef MEGA_MOE_HOST_TEST
#define MEGA_MOE_HOST_TEST
#endif
#include "kernels/mega_moe/common/mega_moe_weight_swizzle.hpp"

namespace {
using namespace MegaMoeTrainW8A8;

// The shifted dY payload of a hot home includes both MX data and scales.
// A complete row of dX may be written early only outside both intervals.
void CheckDxAliasing()
{
    constexpr uint64_t h = 3584;
    for (uint32_t m = 1; m <= 78080; m += 13) {
        const auto groups = (m + 255U) / 256U;
        for (uint32_t packed : {0U, 3712U}) {
            const uint64_t pitch = packed ? packed : h + h / 32U;
            const uint32_t prefix = uint32_t(m * (2U * h - pitch) / (256U * 2U * h));
            for (uint32_t shifted : {0U, prefix}) {
                const uint64_t dy = shifted * 256U * h * 2U;
                const uint64_t end = dy + m * pitch;
                assert(end <= m * h * 2U);
                for (uint32_t i = 0; i < groups; ++i) {
                    const uint64_t first = i * 256U * h * 2U;
                    const uint64_t last = std::min((i + 1U) * 256U, m) * h * 2U;
                    // A shifted hot home deliberately leaves any disjoint
                    // partial suffix to its normal post-dY row-first drain.
                    const bool early = FlexDxAliasFree(m, h, i, shifted, packed);
                    assert(!early || last <= dy || first >= end);
                    assert(early == (shifted ? last <= dy : first >= end));
                }
            }
        }
    }
}

// Simulate a slow head, then progressively unblock it. Check both the
// hot-home order and the staggered peer order on odd and even group counts.
void CheckDxWindow()
{
    for (uint32_t groups = 1; groups <= 305; ++groups) {
        for (uint32_t rank = 0; rank < 32; ++rank) {
            for (bool hot : {false, true}) {
                FlexDxWindow cursor;
                std::vector<bool> sent(groups);
                uint32_t head = 0;
                for (uint32_t iter = 0; iter < groups; ++iter) {
                    const uint32_t start = (rank + iter) % FlexDxWindow::depth;
                    for (uint32_t j = 0; j < FlexDxWindow::depth; ++j) {
                        const uint32_t i = (start + j) % FlexDxWindow::depth;
                        if (head + i >= groups || cursor.Done(i)) continue;
                        const auto tile = FlexDxWindow::Tile(head + i, groups, rank, hot);
                        assert(tile < groups && !sent[tile]);
                        sent[tile] = true;
                        cursor.Retire(head, i);
                        break;
                    }
                    assert(head == groups || !cursor.Done(0));
                }
                assert(head == groups && !cursor.sent);
            }
        }
    }
}

void CheckDpPages()
{
    std::mt19937 rng(20261214);
    for (uint32_t i = 0; i < 1200; ++i) {
        const uint32_t total = i < 32 ? i : rng() % 78081U;
        const uint32_t home = i % 7 == 0 ? 0 : i % 5 == 0 ? total : rng() % (total + 1U);
        std::vector<bool> seen(total);
        uint32_t hits = 0;
        for (uint32_t worker = 0; worker < FlexDpPages::workers; ++worker) {
            FlexDpPages pages;
            pages.Init(home);
            const uint32_t offset = worker * DpUb::batch;
            const auto visit = [&](uint32_t row) {
                assert(row % 256U == offset);
                for (uint32_t r = row; r < std::min(row + DpUb::batch, total); ++r) {
                    assert(!seen[r]);
                    seen[r] = true;
                    ++hits;
                }
            };
            for (uint32_t count = rng() % 80U; count; --count) {
                const auto first = pages.Candidate(home, total);
                if (first == UINT32_MAX) break;
                const auto end = first + FlexDpPages::rows;
                assert(first % 1024U == 0 && end <= total && (end <= home || first >= home));
                for (uint32_t row = first + offset; row < end; row += 256U) visit(row);
                pages.Commit(first);
            }
            // AIV1 starts with no private cursor. AIV0 publishes only a
            // completed prefix, even when its partner asks during a page.
            FlexDpPages partner;
            assert(pages.Release() > 0);
            partner.Resume(home, total, pages.Release());
            assert(partner.homeNext == pages.homeNext && partner.guestFirst == pages.guestFirst &&
                   partner.guestNext == pages.guestNext);
            for (uint32_t row = partner.TailRow(0) + offset; row < total; row = partner.TailRow(row + 256U))
                visit(row);
        }
        assert(hits == total);
    }
}

void CheckOwnerFold()
{
    using namespace MegaMoeBalance;
    static_assert(OwnerReplyFor(true, false) == AssistSum);
    static_assert(OwnerReplyFor(false, false) == OwnerComplete);
    static_assert(OwnerReplyFor(true, true) == AssistSum);
    static_assert(OwnerReplyFor(false, true) == OwnerBusy);
    static_assert(!WorthOwnerAssist(3, false) && WorthOwnerAssist(4, false));
    static_assert(!WorthOwnerAssist(9, true) && WorthOwnerAssist(10, true));
    constexpr uint32_t groups = 32, workers = 2 * groups;
    // Sweep different late groups, including no late or all late. A mixed
    // 32/64 assignment can cover dX yet duplicate or omit a dP byte stripe.
    for (uint32_t tokens : {0U, 1U, 31U, 32U, 33U, 63U, 65U, 4095U, 4096U, 4097U}) {
        const uint32_t bytes = tokens * 8U * 2U;
        const uint32_t stripe = (bytes + workers * 32U - 1U) / (workers * 32U) * 32U;
        for (uint32_t late = 0; late <= groups; ++late) {
            std::vector<uint8_t> dx(tokens), dp(bytes);
            const auto fold = [&](uint32_t worker) {
                // Model the two complete-token slots, including the second
                // invocation on AIV1 when the owner misses its handoff.
                constexpr uint32_t slotBytes = 120U * 1024U, hidden = 3584, topk = 8;
                static_assert((topk + 3U) * hidden * sizeof(uint16_t) <= slotBytes);
                uint32_t slots[2] = {UINT32_MAX, UINT32_MAX};
                if (worker < tokens) slots[0] = worker;
                uint32_t slot = 0;
                for (uint32_t t = worker; t < tokens; t += workers, slot ^= 1U) {
                    if (t + workers < tokens) {
                        assert(slots[slot ^ 1U] == UINT32_MAX);
                        slots[slot ^ 1U] = t + workers;
                    }
                    assert(slots[slot] == t && !dx[t]++);
                    slots[slot] = UINT32_MAX;
                }
                assert(slots[0] == UINT32_MAX && slots[1] == UINT32_MAX);
                for (uint32_t b = worker * stripe; b < std::min(bytes, (worker + 1U) * stripe); ++b)
                    assert(!dp[b]++);
            };
            for (uint32_t g = 0; g < groups; ++g) {
                const bool requestBeforeDone = (g * 13U + 5U) % groups < late;
                const int32_t reply = requestBeforeDone ? OwnerReplyFor(g % 2U, true) : OwnerComplete;
                fold(g);  // AIV1
                if (reply == OwnerComplete) fold(g + groups);  // AIV0
                if (reply == OwnerBusy || reply == AssistSum) fold(g + groups);  // AIV1 fallback
            }
            assert(std::count(dx.begin(), dx.end(), 1) == tokens);
            assert(std::count(dp.begin(), dp.end(), 1) == bytes);
        }
    }
}

void CheckOwnerRotation()
{
    using namespace MegaMoeBalance;
    for (uint32_t active = 1; active <= 8; ++active) {
        uint32_t loads[32]{};
        uint64_t preceding = 0;
        for (uint32_t limit : {196U, 392U}) {
            for (uint32_t home = 0; home < active; ++home) {
                std::vector<int> hits(limit);
                for (uint32_t worker = 0; worker < 32; ++worker) {
                    const auto first = OwnerQueueStart(worker, preceding);
                    const auto mid = OwnerAssistCut(first, limit, 0, 32);
                    for (uint32_t t = first; t < mid; t += 32) {
                        ++loads[worker];
                        ++hits[t];
                    }
                    // The assist uses the published mid, never an unrotated start.
                    for (uint32_t t = mid; t < limit; t += 32) {
                        ++loads[worker];
                        ++hits[t];
                    }
                }
                for (auto n : hits) assert(n == 1);
                preceding += limit;
            }
        }
        for (uint32_t n : loads) assert(n >= preceding / 32 && n <= (preceding + 31) / 32);
    }
}

void CheckOwnerGradTail()
{
    using Tail = OwnerGradTail;
    static_assert(!Tail::ProtectLast(0, 4096, 7, 32));
    static_assert(!Tail::ProtectLast(1, 4096, 7, 32));
    static_assert(!Tail::ProtectLast(3, 2304, 7, 32));
    static_assert(Tail::ProtectLast(3, 2305, 7, 32));
    static_assert(!Tail::ProtectLast(0x80000001U, 1536, 10, 32));
    static_assert(Tail::ProtectLast(0x80000001U, 1537, 10, 32));
    // All placements of nonempty and shared home slots, including holes,
    // trailing empty slots, and a chain too expensive to defer.
    for (uint32_t mask = 0; mask < 256; ++mask) {
        uint32_t offsets[9]{};
        std::vector<uint32_t> nonempty;
        for (uint32_t e = 0; e < 8; ++e)
            if (mask & (1U << e)) nonempty.push_back(e);
        const uint32_t first = nonempty.size() > 2 ? nonempty[nonempty.size() - 2] : 8U;
        for (uint32_t e = 0; e < 8; ++e)
            offsets[e + 1] = offsets[e] + ((mask & (1U << e)) ? (e >= first ? 2305U : 255U) : 0U);
        const uint32_t freeze = nonempty.empty() ? UINT32_MAX :
                                nonempty[nonempty.size() > 1 ? nonempty.size() - 2 : 0];
        assert(Tail::Handoff(8U, offsets) == freeze);
        for (uint32_t shared = 0; shared < 256; ++shared) {
            const bool one = shared && !(shared & (shared - 1));
            for (uint32_t copies = 0; copies <= 4; ++copies) {
                const auto start = Tail::First(8U, offsets, shared, copies, 7);
                assert(start == (one && (copies == 1 || copies == 2) ? first : 8U));
                assert(Tail::First(8U, offsets, shared, copies, 1) == 8U);  // Too few gradient jobs.
                for (uint32_t e = 0; e <= 16; ++e)
                    assert(Tail::Protect(8U, e, start) == (e >= start && e < 8U));
            }
        }
    }
    constexpr uint32_t balanced[] = {0, 4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768};
    constexpr uint32_t heavy[] = {0, 768, 6912, 8512, 15552, 19648, 22208, 29756, 32068};
    static_assert(Tail::First(8U, balanced, 1, 1, 7) == 8);
    static_assert(Tail::First(8U, heavy, 2, 2, 7) == 6);
    const uint32_t home = heavy[8], total = home + 5123U;
    // Request before, during or after the tail. Retiring no SUM or dP page
    // inside protected gradients cannot advance either cursor.
    for (uint32_t restart = 0; restart <= 35; ++restart) {
        FlexDpPages pages{};
        pages.Init(home);
        const auto step = [&](uint32_t e) {
            const auto first = pages.Candidate(home, total);
            if (first != UINT32_MAX && !Tail::Protect(8U, e, Tail::First(8U, heavy, 2, 2, 7))) pages.Commit(first);
        };
        for (uint32_t e = 2; e < 6; ++e) step(e);
        const uint32_t release = pages.Release();
        for (uint32_t e = 6; e < 8; ++e)
            for (uint32_t i = 0; i < 16; ++i) step(e);
        assert(pages.Release() == release);
        for (uint32_t n = 0; n < restart; ++n) step(16);
        FlexDpPages sender{}, helper{};
        sender.Resume(home, total, pages.Release());
        helper.Resume(home, total, pages.Release());
        for (uint32_t row = 0; row < total; row += OwnerDpTail::step) {
            assert(sender.TailRow(row) == pages.TailRow(row));
            assert(helper.TailRow(row) == pages.TailRow(row));
        }
    }
}

void CheckTailX()
{
    using Tail = OwnerGradTail;
    // All occupancy and ownership patterns. Never move an empty, shared,
    // last-only or absent expert, and never trust a worker-local cursor.
    for (uint32_t mask = 0; mask < 256; ++mask) {
        std::vector<uint32_t> slots;
        for (uint32_t e = 0; e < 8; ++e)
            if (mask & (1U << e)) slots.push_back(e);
        const auto pen = slots.size() > 1 ? slots[slots.size() - 2] : UINT32_MAX;
        uint32_t offsets[9]{};
        for (uint32_t e = 0; e < 8; ++e)
            offsets[e + 1] = offsets[e] + (e == pen || (slots.size() == 1 && e == slots.front()) ? 4096U :
                                            (mask & (1U << e)) ? 128U : 0U);
        for (uint32_t shared = 0; shared < 256; ++shared) {
            const bool move = pen != UINT32_MAX && shared && !(shared & (1U << pen));
            assert(Tail::TailX(8U, offsets, offsets[8], shared) == (move ? pen : UINT32_MAX));
            assert(Tail::TailX(8U, offsets, offsets[8] + 4096U, shared) == UINT32_MAX);
        }
    }
    constexpr uint32_t heavy[] = {0, 774, 7015, 8582, 15614, 19701, 22270, 29818, 32130};
    constexpr uint32_t shortTail[] = {0, 0, 0, 0, 0, 4095, 4100, 4100, 4100};
    constexpr uint32_t balanced[] = {0, 4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768};
    constexpr uint32_t boundary[] = {0, 2048, 4096, 6144, 10240, 14336, 19456, 25600, 28672};
    constexpr uint32_t nearTie[] = {0, 2048, 4096, 6144, 10240, 14336, 19455, 25599, 28672};
    constexpr uint32_t longLast[] = {0, 2151, 3374, 3374, 8293, 15067, 21336, 27824, 32708};
    static_assert(Tail::TailX(8U, heavy, 32768U, 2U) == 6U);
    static_assert(Tail::TailX(8U, heavy, 32768U, 66U) == UINT32_MAX);
    static_assert(Tail::TailX(8U, shortTail, 4100U, 1U) == UINT32_MAX);
    static_assert(Tail::TailX(8U, balanced, 32768U, 1U) == UINT32_MAX);
    static_assert(Tail::TailX(8U, boundary, 28672U + 512U, 1U) == 6U);
    static_assert(Tail::TailX(8U, boundary, 28672U + 513U, 1U) == UINT32_MAX);
    static_assert(Tail::TailX(8U, nearTie, 28672U, 1U) == UINT32_MAX);
    static_assert(Tail::TailX(8U, longLast, 32768U, 20U) == UINT32_MAX);
}

// Replay interleaved AIV1 workers after independent AIV0 page handoffs.
// Both must make a single decision before waiting, including idle workers.
void CheckOwnerDpPair()
{
    using Peer = OwnerDpTail;
    std::mt19937 rng(1216);
    uint32_t assists[2]{};
    static_assert(Peer::PrefixSlot(true) == 2U && Peer::PrefixSlot(false) == 3U);
    uint32_t extendedAssists = 0;
    struct Lane {
        FlexDpPages pages;
        OwnerDpTail tail;
        uint32_t prefix[4]{}, row, reply = 0, stride = Peer::step;
        bool waiting = false, done = false;
    };
    for (uint32_t trial = 0; trial < 512; ++trial) {
        const bool handoff = trial % 2;
        const uint32_t total = trial < 64 ? trial : trial == 64 ? 78080U : rng() % 78081U;
        const uint32_t home = trial % 5 == 0 ? total : trial % 7 == 0 ? 0U : rng() % (total + 1U);
        std::vector<bool> seen(total);
        auto visit = [&](uint32_t row) {
            for (uint32_t r = row; r < std::min(total, row + DpUb::batch); ++r) {
                assert(!seen[r]);
                seen[r] = true;
            }
        };
        for (uint32_t g = 0; g < 16; ++g) {
            Lane lane[2]{};
            for (uint32_t i = 0; i < 2; ++i) {
                const uint32_t w = i ? Peer::Peer(g) : g;
                assert(Peer::Peer(Peer::Peer(w)) == w && Peer::Peer(w) != w);
                const uint32_t offset = w * DpUb::batch;
                FlexDpPages early;
                early.Init(home);
                const uint32_t budget = rng() % (handoff ? 16U : 80U);
                for (uint32_t b = 0; b < budget; ++b) {
                    const uint32_t first = early.Candidate(home, total);
                    if (first == UINT32_MAX) break;
                    for (uint32_t t = first + offset; t < first + FlexDpPages::rows; t += Peer::step) visit(t);
                    early.Commit(first);
                }
                auto& x = lane[i];
                x.prefix[3] = early.Release();
                x.pages.Resume(home, total, x.prefix[3]);
                if (handoff) {
                    // AIV1 consumes ready pages before the global dZ fence.
                    // Its helper must not re-read a stale guest prefix.
                    const uint32_t ready = rng() % 24U;
                    for (uint32_t b = 0; b < ready; ++b) {
                        const uint32_t first = x.pages.Candidate(home, total);
                        if (first == UINT32_MAX) break;
                        for (uint32_t t = first + offset; t < first + FlexDpPages::rows; t += Peer::step) visit(t);
                        x.pages.Commit(first);
                    }
                    x.prefix[2] = x.pages.Release();
                }
                x.row = x.pages.TailRow(0) + offset;
            }
            for (uint32_t ticks = 0; !lane[0].done || !lane[1].done; ++ticks) {
                assert(ticks < 2048);  // No wait cycle even on a zero-row or single-batch rank.
                uint32_t i = rng() & 1U;
                if (lane[i].done || (lane[i].waiting && !lane[i ^ 1].reply)) i ^= 1;
                auto& x = lane[i];
                auto& y = lane[i ^ 1];
                if (x.waiting) {
                    assert(x.reply == Peer::finished && y.reply);
                    x.waiting = false;
                    if (y.reply == Peer::finished) {
                        x.done = true;
                        continue;
                    }
                    x.pages.Resume(home, total, y.prefix[Peer::PrefixSlot(handoff)]);
                    if (handoff && y.prefix[2] > y.prefix[3]) ++extendedAssists;
                    x.row = x.tail.assistFirst = y.reply - Peer::bias;
                    x.stride = Peer::step * 2;
                    ++assists[i];
                }
                if (x.row >= total) {
                    if (x.reply) x.done = true;
                    else {
                        x.reply = Peer::finished;
                        x.waiting = true;
                    }
                    continue;
                }
                visit(x.row);
                uint32_t next = x.pages.TailRow(x.row + x.stride);
                if (x.tail.Probe(next, total) && y.reply == Peer::finished) {
                    assert(!x.reply && next < total);
                    x.reply = next + Peer::bias;
                    next = x.tail.Give(next, x.pages);
                    x.stride *= 2;
                }
                x.row = next;
            }
            assert(lane[0].reply == Peer::finished || lane[1].reply == Peer::finished);
        }
        assert(std::count(seen.begin(), seen.end(), true) == total);
    }
    assert(assists[0] && assists[1] && extendedAssists);
}

void CheckHandoff()
{
    constexpr uint32_t workers = 32;
    for (uint32_t limit : {1U, 31U, 32U, 33U, 196U, 392U}) {
        for (uint32_t worker = 0; worker < workers; ++worker) {
            for (uint32_t head = worker; head <= limit + workers; head += workers) {
                // The head is the oldest hole. All other eight-bit completion
                // patterns must stay with the original lane after splitting.
                for (uint32_t mask = 0; mask < 256U; mask += 2U) {
                    const auto mid = MegaMoeBalance::OwnerAssistCut(head, limit, mask, workers);
                    assert(mid == limit || (mid > head && mid < limit && mid % workers == worker));
                    for (uint32_t bit = 1; bit < 8; ++bit) {
                        const auto tile = head + bit * workers;
                        if ((mask & (1U << bit)) && tile < limit) assert(tile < mid);
                    }
                    if (head == worker && limit == 196U && mask == 0) assert(mid < limit);
                }
            }
        }
    }
}

void CheckSplitDyCapacityPolicy()
{
    // bs=8192, topk=6, Case 1: max_seq=8192 uses capacity=56576; max_seq=16384 uses 113152.
    assert(SplitDyCapacityHint(8192U, 6U, 113152U) == 56576U);
    assert(SplitDyCapacityHint(16384U, 6U, 113152U) == 113152U);

    TrainParams a{};
    a.tokens = 8192U;
    a.topk = 6U;
    a.hidden = 3584U;
    a.capacity = 113152U;
    a.fwdW1Reserved = SplitDyCapacityHint(a.tokens, a.topk, a.capacity);
    a.backwardTransportFlags = kDisableBalancedSplitDy;

    const uint32_t bound = SplitDyCapacityBound(a, 49152U);
    assert(bound == 56576U);
    assert(SplitDyCapacityBound(a, 60000U) == 60160U);
    assert(ShouldDisableBalancedSplitDy(a, false));
    assert(!ShouldDisableBalancedSplitDy(a, true));

    // Confirm raw capacity=113152 triggers SplitDyLayout::all whereas bound=56576 matches max_seq=8192.
    SplitDyLayout rawPlan, boundedPlan, max8kPlan;
    rawPlan.Plan(113152U, 49152U, 3584U, 12U, 0U, 8192U);
    boundedPlan.Plan(bound, 49152U, 3584U, 12U, 0U, 8192U);
    max8kPlan.Plan(56576U, 49152U, 3584U, 12U, 0U, 8192U);
    assert(rawPlan.all);
    assert(!boundedPlan.all);
    assert(boundedPlan.single == max8kPlan.single);
}

void CheckGemmL2CachePolicy()
{
    // Intra-wave >256U L2 reuse applies across all token batch sizes (no 48 MiB cutoff).
    for (uint32_t k : {1024U, 4096U, 8192U, 16384U}) {
        const auto dwT = ComputeGemmL2Hints(3584U, 3584U, k, true, true);
        assert(dwT.cacheA && dwT.cacheB && dwT.cacheScaleA && dwT.cacheScaleB);
        const auto dwN = ComputeGemmL2Hints(3584U, 3584U, k, true, false);
        assert(dwN.cacheA && dwN.cacheB && dwN.cacheScaleA && dwN.cacheScaleB);
        const auto dx = ComputeGemmL2Hints(k, 3584U, 3584U, false, false, true);
        assert(dx.cacheA && dx.cacheB && dx.cacheScaleA && dx.cacheScaleB);
    }

    // Up to K=16384 keep full intra-wave L2 allocation on both transposeWeightGrad and !transposeWeightGrad.
    {
        constexpr uint32_t k = 16384U;
        const auto dw1T = ComputeGemmL2Hints(6144U, 7168U, k, true, true);
        assert(dw1T.cacheA && dw1T.cacheB && dw1T.cacheScaleA && dw1T.cacheScaleB);
        const auto dw1N = ComputeGemmL2Hints(6144U, 7168U, k, true, false);
        assert(dw1N.cacheA && dw1N.cacheB && dw1N.cacheScaleA && dw1N.cacheScaleB);
        const auto dx = ComputeGemmL2Hints(k, 7168U, 6144U, false, false, true);
        assert(dx.cacheA && dx.cacheB && dx.cacheScaleA && dx.cacheScaleB);
    }

    // v14 selective streamToL2: when transposeWeightGrad=true and (k >= 24576U && m >= 4096U && n > 2048U),
    // stream non-reused ga (e.g. Case 1 dW1 n=7168, or n=4096), while preserving n <= 2048 (Case 2 dW2)
    // and m < 4096 in L2; !transposeWeightGrad always stays cached.
    for (uint32_t k : {24576U, 32768U}) {
        const auto dw1T = ComputeGemmL2Hints(6144U, 4096U, k, true, true);
        assert(!dw1T.cacheA && dw1T.cacheB && !dw1T.cacheScaleA && dw1T.cacheScaleB);
        const auto dw1C1 = ComputeGemmL2Hints(7168U, 7168U, k, true, true);
        assert(!dw1C1.cacheA && dw1C1.cacheB && !dw1C1.cacheScaleA && dw1C1.cacheScaleB);
        const auto dw2C2 = ComputeGemmL2Hints(6144U, 2048U, k, true, true);
        assert(dw2C2.cacheA && dw2C2.cacheB && dw2C2.cacheScaleA && dw2C2.cacheScaleB);
        const auto smallM = ComputeGemmL2Hints(3584U, 3584U, k, true, true);
        assert(smallM.cacheA && smallM.cacheB && smallM.cacheScaleA && smallM.cacheScaleB);
        const auto dw1N = ComputeGemmL2Hints(6144U, 4096U, k, true, false);
        assert(dw1N.cacheA && dw1N.cacheB && dw1N.cacheScaleA && dw1N.cacheScaleB);
        const auto dx = ComputeGemmL2Hints(k, 6144U, 2048U, false, false, true);
        assert(dx.cacheA && dx.cacheB && dx.cacheScaleA && dx.cacheScaleB);
    }

    // Single-tile <= 256U dimension disables L2 caching unless cacheScaleB overrides.
    const auto smallA = ComputeGemmL2Hints(256U, 3584U, 4096U, false, false, false);
    assert(smallA.cacheA && !smallA.cacheB && smallA.cacheScaleA && !smallA.cacheScaleB);
    const auto smallB = ComputeGemmL2Hints(3584U, 256U, 4096U, false, false, true);
    assert(!smallB.cacheA && smallB.cacheB && !smallB.cacheScaleA && smallB.cacheScaleB);

    // Restored v8-r2 intra-wave L2 hints: cacheA = n > 256U, cacheB = m > 256U for all !weightOrder shapes.
    const auto thinDhp16k = ComputeGemmL2Hints(16384U, 2048U, 6144U, false, false, false);
    assert(thinDhp16k.cacheA && thinDhp16k.cacheB && thinDhp16k.cacheScaleA && thinDhp16k.cacheScaleB);
    const auto wideDhp16k = ComputeGemmL2Hints(16384U, 4096U, 6144U, false, false, false);
    assert(wideDhp16k.cacheA && wideDhp16k.cacheB && wideDhp16k.cacheScaleA && wideDhp16k.cacheScaleB);
    const auto thinDhp8k = ComputeGemmL2Hints(8192U, 2048U, 6144U, false, false, false);
    assert(thinDhp8k.cacheA && thinDhp8k.cacheB && thinDhp8k.cacheScaleA && thinDhp8k.cacheScaleB);
    const auto thinDw16k = ComputeGemmL2Hints(16384U, 2048U, 6144U, true, false, false);
    assert(thinDw16k.cacheA && thinDw16k.cacheB && thinDw16k.cacheScaleA && thinDw16k.cacheScaleB);
}

void CheckBackwardGuardrailsAndTopology()
{
    assert(BackwardIsSameNode(0U, 7U, 8U));
    assert(!BackwardIsSameNode(0U, 8U, 8U));
    assert(BackwardIsSameNode(15U, 8U, 8U));
    assert(BackwardIsSameNode(0U, 7U, 0U));
    assert(!BackwardIsSameNode(1U, 2U, 2U));

    assert(CheckBackwardGuardrails(128U, 256U, 1024U, 16384U, 8U, 9472U, 7168U, 3072U,
                                   4ULL << 30, 64ULL << 30, 32ULL << 30) == BackwardGuardrailStatus::Ok);
    assert(CheckBackwardGuardrails(0U, 64U, 1024U, 1024U, 6U, 7168U, 3584U, 1792U,
                                   1ULL << 30, 64ULL << 30) == BackwardGuardrailStatus::InvalidWorld);
    assert(CheckBackwardGuardrails(256U, 64U, 1024U, 1024U, 6U, 7168U, 3584U, 1792U,
                                   1ULL << 30, 64ULL << 30) == BackwardGuardrailStatus::InvalidWorld);
    assert(CheckBackwardGuardrails(128U, 256U, 1024U, 1024U, 8U, 0U, 7168U, 3072U,
                                   1ULL << 30, 64ULL << 30) == BackwardGuardrailStatus::CapacityOverflow);
    assert(CheckBackwardGuardrails(128U, 256U, 0U, 1024U, 8U, 9472U, 7168U, 3072U,
                                   1ULL << 30, 64ULL << 30) == BackwardGuardrailStatus::CapacityOverflow);
    assert(CheckBackwardGuardrails(128U, 256U, 2048U, 1024U, 8U, 9472U, 7168U, 3072U,
                                   1ULL << 30, 64ULL << 30) == BackwardGuardrailStatus::CapacityOverflow);
    assert(CheckBackwardGuardrails(128U, 256U, 16384U, 16384U, 8U, 150784U, 7168U, 3072U,
                                   70ULL << 30, 64ULL << 30) == BackwardGuardrailStatus::ScratchExceedsHbm);
    assert(CheckBackwardGuardrails(128U, 256U, 16384U, 16384U, 8U, 150784U, 7168U, 3072U,
                                   8ULL << 30, 64ULL << 30, 4ULL << 30) == BackwardGuardrailStatus::ScratchExceedsHbm);

    // 8-row dual-axis AR scratch fits inside DpUb after-banks window, and DpUb stays <= 248 KiB.
    constexpr uint32_t afterBanks = DpUb::alternate + (DpUb::alternate - DpUb::products);
    assert(afterBanks + (8U * 64U + 8U) * sizeof(float) <= DpUb::maps + DpUb::sendShift);
    assert(DpUb::end <= 248U * 1024U);

    // CombinePipelined in-place output fit: Case 1 (H=7168, k=6, shared=2) uses hSplits=1; Case 2 uses hSplits=2.
    constexpr uint32_t kCombineTokenBytes = 124U * 1024U;
    static_assert(2U * kCombineTokenBytes <= 248U * 1024U);
    auto combineSplits = [&](uint32_t h, uint32_t k, uint32_t sharedRows) -> uint32_t {
        if ((uint64_t(k) + sharedRows) * h * sizeof(uint16_t) <= kCombineTokenBytes) return 1U;
        if ((h % 128U) == 0U && (uint64_t(k) + sharedRows) * (h / 2U) * sizeof(uint16_t) <= kCombineTokenBytes) return 2U;
        return 0U;
    };
    assert(combineSplits(7168U, 6U, 2U) == 1U);
    assert(combineSplits(7168U, 6U, 1U) == 1U);
    assert(combineSplits(6144U, 8U, 2U) == 1U);
    assert(combineSplits(7168U, 8U, 2U) == 2U);
    assert(combineSplits(7168U, 8U, 1U) == 2U);

    // SharedTokenPitch breaks >=2048-aligned strides when quantizeBackwardTokens=true and preserves pad otherwise.
    assert(SharedTokenPitch(1024U, true) == 1024U);
    assert(SharedTokenPitch(8192U, true) == 8448U);
    assert(SharedTokenPitch(16384U, true) == 16640U);
    assert(SharedTokenPitch(8192U, false) == 8192U);
    assert(SharedTokenPitch(16384U, false) == 16384U);

    // CombinePipelined !splitOwner uses all 64 AIVs with full zero-overlap coverage;
    // splitOwner keeps only the 32 AIV0/logical-fold workers active.
    for (bool splitOwner : {false, true}) {
        for (uint32_t tokens : {1U, 63U, 1024U, 4096U}) {
            for (uint32_t hSplits : {1U, 2U}) {
                const uint64_t totalTasks = uint64_t(tokens) * hSplits;
                std::vector<uint32_t> hits(totalTasks, 0U);
                constexpr uint32_t kBlockNum = 32U;
                constexpr uint32_t kVCores = 64U;
                const uint32_t workers = splitOwner ? kBlockNum : kVCores;
                const uint32_t stride = splitOwner ? kBlockNum : workers;
                for (uint32_t worker = 0U; worker < workers; ++worker) {
                    const uint64_t first = splitOwner ? (worker < stride ? worker : totalTasks) : worker;
                    for (uint64_t task = first; task < totalTasks; task += stride) {
                        ++hits[task];
                    }
                }
                for (uint64_t task = 0U; task < totalTasks; ++task) {
                    assert(hits[task] == 1U);
                }
            }
        }
    }

    // RankFence Phase 2 even-worker distribution covers every remote leader once.
    for (uint32_t world : {8U, 16U, 64U, 128U}) {
        for (uint32_t rpn : {2U, 4U, 8U}) {
            if (rpn > world) continue;
            const uint32_t numNodes = (world + rpn - 1U) / rpn;
            for (uint32_t leaderNode = 0U; leaderNode < numNodes; ++leaderNode) {
                const uint32_t nodeLeader = leaderNode * rpn;
                std::vector<uint32_t> notified(numNodes, 0U);
                for (uint32_t vcore = 0U; vcore < 64U; ++vcore) {
                    if ((vcore & 1U) != 0U) continue;
                    const uint32_t worker = vcore / 2U;
                    uint32_t wqeSlot = 0U;
                    for (uint32_t node = worker; node < numNodes; node += 32U) {
                        const uint32_t otherLeader = node * rpn;
                        if (otherLeader == nodeLeader) continue;
                        ++notified[node];
                        assert((wqeSlot & 15U) < 16U);
                        ++wqeSlot;
                    }
                }
                for (uint32_t node = 0U; node < numNodes; ++node) {
                    assert(notified[node] == (node == leaderNode ? 0U : 1U));
                }
            }
        }
    }

    // v14 CanBorrowSharedGradient gate: disable only at m >= 16384 when !hasHotExpert && !hasSharedHomes.
    auto canBorrowShared = [](bool borrowShared, uint32_t m, uint32_t hotExpert, bool hasSharedHomes,
                              uint32_t job) -> bool {
        if (!borrowShared || (m >= 16384U && hotExpert == UINT32_MAX && !hasSharedHomes) || job == 3U) {
            return false;
        }
        return true;
    };
    assert(canBorrowShared(true, 8192U, UINT32_MAX, false, 0U));
    assert(!canBorrowShared(true, 16384U, UINT32_MAX, false, 0U));
    assert(canBorrowShared(true, 16384U, 2U, false, 0U));
    assert(canBorrowShared(true, 16384U, UINT32_MAX, true, 0U));
    assert(!canBorrowShared(true, 8192U, 2U, true, 3U));
}

void CheckSharedDxSwizzleAndMonotonicWait()
{
    constexpr uint32_t workers = 32U;
    for (uint32_t groups : {1U, 3U, 4U, 7U, 17U, 64U}) {
        for (uint32_t columns : {8U, 14U, 24U, 28U}) {
            const uint32_t totalDxTiles = groups * columns;
            const bool swizzleSharedDx = groups >= 4U && columns > 8U;
            auto dxCoord = [&](uint32_t linearJob, uint32_t& outRow, uint32_t& outCol) {
                if (swizzleSharedDx) {
                    const auto c = SwizzleWeightTile(linearJob, groups, columns);
                    outRow = c.m;
                    outCol = c.n;
                } else {
                    outRow = linearJob / columns;
                    outCol = linearJob % columns;
                }
            };
            std::vector<uint32_t> hits(totalDxTiles, 0U);
            for (uint32_t core = 0U; core < workers; ++core) {
                uint32_t waitedRow = 0U;
                std::vector<uint8_t> rowAwaited(groups, 0U);
                for (uint32_t job = core; job < totalDxTiles; job += workers) {
                    uint32_t row = 0U, col = 0U;
                    dxCoord(job, row, col);
                    assert(row < groups && col < columns);
                    if (row + 1U > waitedRow) {
                        for (uint32_t r = waitedRow; r <= row; ++r) {
                            assert(rowAwaited[r] == 0U);
                            rowAwaited[r] = 1U;
                        }
                        waitedRow = row + 1U;
                    }
                    assert(rowAwaited[row] == 1U);
                    ++hits[row * columns + col];
                    const uint32_t next = job + workers;
                    if (next < totalDxTiles) {
                        uint32_t nextRow = 0U, nextCol = 0U;
                        dxCoord(next, nextRow, nextCol);
                        const bool readyForPrefetch = nextRow + 1U <= waitedRow;
                        assert(!readyForPrefetch || rowAwaited[nextRow] == 1U);
                    }
                }
            }
            for (uint32_t h : hits) assert(h == 1U);
        }
    }
}
}  // namespace

int main()
{
    CheckDxAliasing();
    CheckDxWindow();
    CheckDpPages();
    CheckOwnerFold();
    CheckOwnerRotation();
    CheckOwnerGradTail();
    // Includes P1 EP64/128, P2 EP16/32, trailing empty slots and a
    // populated guest interval which must never influence the home suffix.
    for (auto home : {1U, 2U, 3U, 4U, 6U, 8U, 12U, 16U, 32U}) {
        uint32_t offsets[65]{};
        for (uint32_t e = 0; e < home; ++e)
            offsets[e + 1U] = offsets[e] + (e + 2U >= home ? 8192U : 0U);
        for (uint32_t e = home; e < 2 * home; ++e) offsets[e + 1U] = offsets[e] + 63U;
        const auto first = OwnerGradTail::Handoff(home, offsets);
        assert(first == (home > 1 ? home - 2U : 0U));
        assert(OwnerGradTail::Protect(home, home - 1U, first));
        assert(!OwnerGradTail::Protect(home, home, first));
        assert(OwnerGradTail::TailX(home, offsets, offsets[2U * home], 1U) == UINT32_MAX);
        assert(OwnerGradTail::First(home, offsets, 1U, 1U, 9U) == home);
    }
    CheckTailX();
    CheckOwnerDpPair();
    CheckHandoff();
    CheckSplitDyCapacityPolicy();
    CheckGemmL2CachePolicy();
    CheckBackwardGuardrailsAndTopology();
    CheckSharedDxSwizzleAndMonotonicWait();
    std::cout << "Flex backward alias, lookahead, page, handoff and policy tests passed\n";
}
