// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Per-token transport, with independent data/scale addresses and two UB slots.
#pragma once

// Route-probability scratch must cover every row in a widened dY map.
constexpr uint32_t kDispatchMapElements = 1024U;

__aicore__ inline uint32_t FusedTrain::SourceRow(uint32_t e, uint32_t source) const
{
    uint32_t lo = 0, hi = Rows(e);
    const uint32_t begin = Begin(e);
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (uint32_t(I32(a.maps, uint64_t(begin + mid) * a.mapStride)) < source)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

__aicore__ inline void FusedTrain::StoreRouteProbabilities(LocalTensor<int32_t> maps, uint32_t first, uint32_t rows)
{
    constexpr uint32_t fields = MegaMoeImpl::META_INFO_SIZE;
    constexpr uint32_t capacity = kDispatchMapElements / fields;
    constexpr uint32_t offsetStorage = capacity * sizeof(int32_t);
    constexpr uint32_t valueStorage = capacity * sizeof(float);
    // Route stores can overlap GET descriptor generation at [67,69) KiB.
    // Keep both dtypes above FetchRows' two 64 KiB banks and below the map.
    constexpr uint32_t base = 216U * 1024U;
    static_assert(base >= 2U * 64U * 1024U &&
                  base + offsetStorage + valueStorage + capacity * sizeof(bfloat16_t) <= 228U * 1024U);
    LocalTensor<int32_t> indices{TPosition::VECCALC, base, capacity};
    LocalTensor<float> values{TPosition::VECCALC, base + offsetStorage, capacity};
    LocalTensor<bfloat16_t> narrow{TPosition::VECOUT, base + offsetStorage + valueStorage, capacity};
    CreateVecIndex(indices, int32_t(0), capacity);
    PipeBarrier<PIPE_V>();
    Muls(indices, indices, static_cast<int32_t>(fields * sizeof(float)), capacity);
    PipeBarrier<PIPE_V>();
    Adds(indices, indices, static_cast<int32_t>(MegaMoeImpl::WEIGHT_INDEX * sizeof(float)), capacity);
    PipeBarrier<PIPE_V>();
    SyncFunc<HardEvent::MTE2_V>();
    const auto source = maps.ReinterpretCast<float>();
    Gather(values, source, indices.ReinterpretCast<uint32_t>(), 0U, rows);
    if (MegaMoeFlexTrain::Fp32Topk(a)) {
        GlobalTensor<float> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.packedP));
        output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        SyncFunc<HardEvent::V_MTE3>();
        DataCopyPad(output[first], values, DataCopyExtParams{1, rows * 4U, 0, 0, 0});
    } else {
        GlobalTensor<bfloat16_t> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.packedP));
        output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        PipeBarrier<PIPE_V>();
        Cast(narrow, values, RoundMode::CAST_RINT, rows);
        SyncFunc<HardEvent::V_MTE3>();
        DataCopyPad(output[first], narrow, DataCopyExtParams{1, rows * 2U, 0, 0, 0});
    }
    // DispatchDy retires the following data and scale DMA before the caller
    // publishes the row. Both dHp and its SwiGLU consumer see the same route.
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::DispatchDy(uint32_t e, uint32_t first, uint32_t rows, uint32_t& ping, bool remote)
{
    const uint32_t begin = Begin(e);
    const uint64_t raw = a.deff + uint64_t(begin + first) * a.hidden * 2;
    const uint64_t q = DqData(e);
    const uint64_t s = DqScale(e);
    // The 4 KiB map at [228, 232) KiB leaves [0, 128) KiB free for FetchRows.
    LocalTensor<int32_t> maps{TPosition::VECIN, 228 * 1024, kDispatchMapElements};
    GlobalTensor<int32_t> mg;
    mg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.maps));
    mg.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    uint32_t lastSource = 0xffffffffU;
    uint64_t remoteBase = 0;
#ifdef DEEPEP_MEGAMOE_UDMA
    const bool paceGets = remote && (a.udmaStages & MegaMoeTransport::BackwardDispatch);
    const bool tuneWindow = MegaMoeTransport::UseW8A8UdmaTuning(a.udmaStages);
#else
    constexpr bool paceGets = false;
    constexpr bool tuneWindow = false;
#endif
    // BackwardUdmaQueue() is a strict per-worker bijection at all EP sizes (8..128),
    // so widening the map/window batch does not share any (peer, qp) across workers.
    const bool wideDy = paceGets && MegaMoeTransport::UseW8A8UdmaSchedule(a.udmaStages) &&
                        !DispatchBf16() && UsesWaveBackwardParams(a) && !a.dispatchQpPlan;
    const uint32_t mapBatch = (wideDy ? kDispatchMapElements : 768U) / a.mapStride;
    for (uint32_t mapBegin = 0; mapBegin < rows; mapBegin += mapBatch) {
        const uint32_t count = rows - mapBegin < mapBatch ? rows - mapBegin : mapBatch;
        SyncFunc<HardEvent::S_MTE2>();
        DataCopyPad(maps, mg[uint64_t(begin + first + mapBegin) * a.mapStride],
                    DataCopyExtParams{1, count * a.mapStride * 4U, 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SyncFunc<HardEvent::MTE2_S>();
        if (!DispatchBf16()) {
            if (a.routeWeightsFromMaps) StoreRouteProbabilities(maps, begin + first + mapBegin, count);
            // Bound the outstanding GETs on each peer/QP. Data and scale both
            // land in their final planes before the existing dHp ready signal.
            const uint32_t window = wideDy ? 256U : (paceGets ? (tuneWindow ? 64U : 32U) : count);
#ifdef DEEPEP_MEGAMOE_UDMA
            uint64_t dirtyLo = 0ULL, dirtyHi = 0ULL;
            const auto quietDirtyDy = [&]() __aicore__ {
                if (!dirtyLo && !dirtyHi) return;
                const uint32_t qp = BackwardUdmaQueue();
                for (uint32_t p = 0U; p < 64U && dirtyLo; ++p, dirtyLo >>= 1U) {
                    if (dirtyLo & 1ULL) aclshmemx_udma_qp_quiet(static_cast<int>(p), qp);
                }
                for (uint32_t p = 0U; p < 64U && dirtyHi; ++p, dirtyHi >>= 1U) {
                    if (dirtyHi & 1ULL) aclshmemx_udma_qp_quiet(static_cast<int>(64U + p), qp);
                }
            };
#endif
            for (uint32_t done = 0; done < count; done += window) {
                const uint32_t n = count - done < window ? count - done : window;
                const uint64_t baseRow = uint64_t(first) + mapBegin + done;
#ifdef DEEPEP_MEGAMOE_UDMA
                if (paceGets && tuneWindow) {
                    for (uint32_t sub = 0U; sub < n;) {
                        const auto records = maps[(done + sub) * a.mapStride];
                        const uint32_t source = static_cast<uint32_t>(records.GetValue(0));
                        uint32_t end = sub + 1U;
                        // maps within an expert are sorted in non-decreasing source order (see SourceRow),
                        // so matching endpoints on EP<=32 prove a single contiguous source across [done, done + n).
                        if (sub == 0U && n > 1U && a.world <= 32U &&
                            static_cast<uint32_t>(maps.GetValue((done + n - 1U) * a.mapStride)) == source) {
                            end = n;
                        } else {
                            while (end < n &&
                                   static_cast<uint32_t>(maps.GetValue((done + end) * a.mapStride)) == source) {
                                ++end;
                            }
                        }
                        const uint32_t span = end - sub;
                        const uint64_t row = baseRow + sub;
                        const uint64_t offset = row * a.hidden;
                        if (source != a.rank) {
                            const bool samePeerPending =
                                !a.dyRowBytes &&
                                (source < 64U ? ((dirtyLo & (1ULL << source)) != 0ULL)
                                              : (source < 128U ? ((dirtyHi & (1ULL << (source - 64U))) != 0ULL)
                                                               : false));
                            if (samePeerPending) quietDirtyDy();
                            RetireDxPutForPeer(source);
                            WaitReplaySource(source);
                            LocalTensor<uint8_t> wqe{TPosition::VECIN, 67 * 1024, 32 * 64};
                            if (a.dyRowBytes) {
                                MegaMoeUrma::GetIndexedRows<32, false>(
                                    Addr(q + row * a.dyRowBytes), Peer(a.rank, peer.xq), span, a.dyRowBytes, source,
                                    BackwardUdmaQueue(), reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr()),
                                    EVENT_ID3,
                                    [&](uint32_t i) __aicore__ -> uint32_t {
                                        return records.GetValue(i * a.mapStride + 1);
                                    });
                            } else {
                                MegaMoeUrma::GetIndexedMxRows<false>(
                                    Addr(q + offset), Addr(s + offset / 32), Peer(a.rank, peer.xq),
                                    Peer(a.rank, peer.xq + uint64_t(a.maxTokens) * a.hidden), span, a.hidden, source,
                                    BackwardUdmaQueue(), reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr()),
                                    EVENT_ID3,
                                    [&](uint32_t i) __aicore__ {
                                        return static_cast<uint32_t>(records.GetValue(i * a.mapStride + 1));
                                    });
                            }
                            if (source < 64U) dirtyLo |= (1ULL << source);
                            else if (source < 128U) dirtyHi |= (1ULL << (source - 64U));
                            else aclshmemx_udma_qp_quiet(static_cast<int>(source), BackwardUdmaQueue());
                        } else if (a.dyRowBytes) {
                            FetchRows(records, span, peer.xq, q + row * a.dyRowBytes, a.dyRowBytes);
                        } else {
                            FetchRows<false>(records, span, peer.xq, q + offset, a.hidden);
                            FetchRows(records, span, peer.xq + uint64_t(a.maxTokens) * a.hidden,
                                      s + offset / 32, a.hidden / 32);
                        }
                        sub = end;
                    }
                    continue;
                }
                quietDirtyDy();
#endif
                const uint64_t row = baseRow;
                const uint64_t offset = row * a.hidden;
                const auto records = maps[done * a.mapStride];
                if (a.dyRowBytes) {
                    // Same-rank and mixed-peer bands use the same row layout.
                    FetchRows(records, n, peer.xq, q + row * a.dyRowBytes, a.dyRowBytes);
                    continue;
                }
                FetchRows<false>(records, n, peer.xq, q + offset, a.hidden);
                FetchRows(records, n, peer.xq + uint64_t(a.maxTokens) * a.hidden, s + offset / 32, a.hidden / 32);
            }
#ifdef DEEPEP_MEGAMOE_UDMA
            quietDirtyDy();
#endif
            // UDMA quiet covers fetched rows. Route probabilities were stored by MTE3.
            if (paceGets && a.routeWeightsFromMaps) SyncFunc<HardEvent::MTE3_S>();
            continue;
        }
#ifdef DEEPEP_MEGAMOE_UDMA
        const bool useUrma = remote && (a.udmaStages & MegaMoeTransport::BackwardDispatch);
        if (useUrma) {
            // Scratch sits between the row map and the second quantization input slot.
            LocalTensor<uint8_t> wqe{TPosition::VECIN, 67 * 1024, 8 * 64};
            for (uint32_t row = 0; row < count;) {
                const uint32_t source = maps.GetValue(row * a.mapStride);
                uint32_t end = row + 1;
                while (end < count && uint32_t(maps.GetValue(end * a.mapStride)) == source) ++end;
                if (source != a.rank) {
                    MegaMoeUrma::GetIndexedRows<8>(
                        Addr(raw + uint64_t(mapBegin + row) * a.hidden * 2), Peer(a.rank, peer.xq), end - row,
                        a.hidden * 2, source, BackwardUdmaQueue(), reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr()),
                        EVENT_ID3,
                        [&](uint32_t i) __aicore__ -> uint32_t { return maps.GetValue((row + i) * a.mapStride + 1); });
                }
                row = end;
            }
        }
#endif
        // Feature groups are contiguous within each route. Quantize the
        // same UB rows that are written to raw dY, including a short last batch.
        if (a.hidden % 256 == 0 && a.hidden <= 32768) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            // Both input slots end before the quantization scratch at 128 KiB.
            constexpr uint32_t secondSlot = 68 * 1024;
            constexpr uint32_t slotElements = (128 * 1024 - secondSlot) / sizeof(bfloat16_t);
            const bool prefetch = HasSavedGateUp(SaveMode()) && a.hidden <= slotElements;
            const uint32_t batchLimit = (prefetch ? slotElements : 32768) / a.hidden;
            const uint32_t prefetchRows = remote ? (batchLimit + 1U) / 2U : batchLimit;
            const auto loadRows = [&](LocalTensor<bfloat16_t> input, uint32_t row, uint32_t batch) __aicore__ {
                for (uint32_t r = 0; r < batch; ++r) {
                    const uint32_t source = maps.GetValue((row + r) * a.mapStride);
                    const uint32_t token = maps.GetValue((row + r) * a.mapStride + 1);
                    if (source != lastSource) {
                        remoteBase = reinterpret_cast<uint64_t>(Peer(source, peer.xq));
                        lastSource = source;
                    }
                    GlobalTensor<bfloat16_t> src;
                    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(remoteBase) + uint64_t(token) * a.hidden);
#ifdef DEEPEP_MEGAMOE_UDMA
                    if (useUrma && source != a.rank)
                        src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(raw) +
                                            uint64_t(mapBegin + row + r) * a.hidden);
#endif
                    src.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    DataCopyPad(input[r * a.hidden], src, DataCopyExtParams{1, a.hidden * 2, 0, 0, 0},
                                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                }
            };
            uint32_t slot = 0;
            LocalTensor<bfloat16_t> input{TPosition::VECIN, 0, 32768};
            loadRows(input, 0, count < batchLimit ? count : batchLimit);
            for (uint32_t row = 0; row < count; row += batchLimit) {
                const uint32_t batch = count - row < batchLimit ? count - row : batchLimit;
                SyncFunc<HardEvent::MTE2_MTE3>();
                SyncFunc<HardEvent::MTE2_V>();
                const uint32_t next = row + batch;
                const uint32_t nextCount = count - next < batchLimit ? count - next : batchLimit;
                LocalTensor<bfloat16_t> other{TPosition::VECIN, slot ? 0U : secondSlot, slotElements};
                const uint32_t early = nextCount < prefetchRows ? nextCount : prefetchRows;
                if (prefetch && early) loadRows(other, next, early);
                GlobalTensor<bfloat16_t> dst;
                dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(raw) + uint64_t(mapBegin + row) * a.hidden);
                dst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                DataCopyPad(dst, input, DataCopyExtParams{1, batch * a.hidden * 2, 0, 0, 0});
                quant.QuantizeTile(input, Addr(q), Addr(s), batch * a.hidden / 256, 256, 256,
                                   uint64_t(first + mapBegin + row) * a.hidden, true);
                if (nextCount) {
                    if (prefetch) {
                        // Issue the rest after quantization, preserving the input batch and its scale groups.
                        if (early < nextCount) loadRows(other[early * a.hidden], next + early, nextCount - early);
                        input = other;
                        slot ^= 1;
                    } else {
                        loadRows(input, next, nextCount);
                    }
                }
            }
            SyncFunc<HardEvent::MTE3_S>();
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            continue;
        }
        for (uint32_t row = 0; row < count; ++row) {
            const uint32_t source = maps.GetValue(row * a.mapStride), token = maps.GetValue(row * a.mapStride + 1);
            if (source != lastSource) {
                remoteBase = reinterpret_cast<uint64_t>(Peer(source, peer.xq));
                lastSource = source;
            }
            for (uint32_t col = 0; col < a.hidden * 2; col += 16384) {
                const uint32_t size = a.hidden * 2 - col < 16384 ? a.hidden * 2 - col : 16384;
                const uint64_t dst = raw + uint64_t(mapBegin + row) * a.hidden * 2 + col;
#ifdef DEEPEP_MEGAMOE_UDMA
                if (useUrma && source != a.rank) continue;
#endif
                const uint64_t src = remoteBase + uint64_t(token) * a.hidden * 2 + col;
                const uint32_t slot = ping++ % 2;
                const auto id = slot ? EVENT_ID1 : EVENT_ID0;
                LocalTensor<uint8_t> buffer{TPosition::VECIN, slot * 32768, 16384};
                GlobalTensor<uint8_t> gs, gd;
                gs.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(src));
                gd.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst));
                gs.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                gd.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                WaitFlag<HardEvent::MTE3_MTE2>(id);
                DataCopyPad(buffer, gs, DataCopyExtParams{1, size, 0, 0, 0},
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_MTE3>(id);
                WaitFlag<HardEvent::MTE2_MTE3>(id);
                DataCopyPad(gd, buffer, DataCopyExtParams{1, size, 0, 0, 0});
                SetFlag<HardEvent::MTE3_MTE2>(id);
            }
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        // Feature quantization of exactly this producer's received fragment.
        // Publish ready only after raw BF16 and feature data/scales are final.
        LocalTensor<bfloat16_t> input{TPosition::VECIN, 0, 32768};
        for (uint32_t row = 0; row < count; row += 128) {
            const uint32_t batch = count - row < 128 ? count - row : 128;
            for (uint32_t col = 0; col < a.hidden; col += 256) {
                const uint32_t columns = a.hidden - col < 256 ? a.hidden - col : 256;
                LoadBFMatrix(input, raw + (uint64_t(mapBegin + row) * a.hidden + col) * 2, batch, columns, a.hidden);
                const uint64_t offset = uint64_t(first + mapBegin + row) * a.hidden + col;
                quant.QuantizeTile(input, Addr(q), Addr(s), batch, columns, a.hidden, offset, true);
            }
        }
        SyncFunc<HardEvent::MTE3_S>();
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
}
