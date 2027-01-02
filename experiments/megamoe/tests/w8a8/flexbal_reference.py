# Copyright (c) 2026, Lu Lu

"""Independent CPU placement and owner delivery around the per-expert W8A8 oracle."""

import numpy as np
import torch
import torch.distributed as dist

from deep_ep_experimental.megamoe.balancing_plan import remap_physical_ids


def physical_inputs(inputs, plan, rank, group):
    home, slots = plan.home_experts, plan.physical_slots
    logical = inputs["ids"].reshape(plan.world_size, -1, inputs["ids"].shape[-1])
    mapped = [remap_physical_ids(plan, r, logical[r].numpy()) for r in range(plan.world_size)]
    physical = dict(inputs, ids=torch.from_numpy(np.concatenate(mapped)))
    for key in ("w1", "w2"):
        source = inputs[key]
        result = source.new_zeros((slots, *source.shape[1:]))
        result[:home].copy_(source)
        for logical_id in np.unique(plan.copies[plan.copies >= 0]):
            owner, index = divmod(int(logical_id), home)
            value = source[index] if rank == owner else torch.empty_like(source[0])
            dist.broadcast(value.view(torch.uint8), src=owner, group=group)
            for slot in np.flatnonzero(plan.copies[rank] == logical_id):
                result[home + slot].copy_(value)
        physical[key] = result
    return physical


def owner_gradients(partial, plan, rank, group, ranks_per_node=8, two_level_pre_reduce=False, ts_rsg=None):
    if ts_rsg is None:
        ts_rsg = bool(two_level_pre_reduce)
    home = plan.home_experts
    exec_counts = getattr(plan, "execution_counts", None)
    for key in ("dw1", "dw2"):
        physical = partial[key]
        result = physical[:home].clone()
        shard_groups_used = {}
        for logical_id in np.unique(plan.copies[plan.copies >= 0]):
            owner, index = divmod(int(logical_id), home)
            total = physical[index].float() if rank == owner else None
            owner_node = owner // ranks_per_node if ranks_per_node > 1 else 0
            received_entries = []

            for peer, replica in np.argwhere(plan.copies == logical_id):
                peer = int(peer)
                replica = int(replica)
                if rank == peer:
                    dist.send(physical[home + replica].view(torch.uint8), dst=owner, group=group)
                if rank == owner:
                    received = torch.empty_like(result[index])
                    dist.recv(received.view(torch.uint8), src=peer, group=group)
                    active = True if exec_counts is None else int(exec_counts[peer, home + replica]) > 0
                    if not active:
                        continue
                    received_entries.append((peer, received))

            if rank == owner:
                same_items = []
                remote_nodes = {}
                for peer, received in received_entries:
                    if two_level_pre_reduce and ranks_per_node > 1 and (peer // ranks_per_node) != owner_node:
                        remote_nodes.setdefault(peer // ranks_per_node, []).append(received)
                    else:
                        same_items.append(received)
                use_ts_rsg = (
                    ts_rsg
                    and two_level_pre_reduce
                    and ranks_per_node > 1
                    and 3 <= len(remote_nodes) <= 15
                    and len(same_items) <= 8
                    and all(len(items) <= 8 for items in remote_nodes.values())
                )
                if use_ts_rsg:
                    for item in same_items:
                        total.add_(item)
                    node_sums = []
                    for node_id in sorted(remote_nodes):
                        items = remote_nodes[node_id]
                        node_sum = items[0].float().clone()
                        for item in items[1:]:
                            node_sum.add_(item)
                        node_sums.append(node_sum)
                    ts_sum = node_sums[0].clone()
                    for ns in node_sums[1:]:
                        ts_sum.add_(ns)
                    total.add_(ts_sum)
                else:
                    cur_node = None
                    node_buf = []

                    def flush_node():
                        nonlocal cur_node, node_buf
                        if not node_buf:
                            cur_node = None
                            return
                        used = shard_groups_used.get(owner, 0)
                        if 2 <= len(node_buf) <= 8 and used < 64:
                            shard_groups_used[owner] = used + 1
                            node_sum = node_buf[0].float().clone()
                            for item in node_buf[1:]:
                                node_sum.add_(item)
                            total.add_(node_sum)
                        else:
                            for item in node_buf:
                                total.add_(item)
                        node_buf = []
                        cur_node = None

                    for peer, received in received_entries:
                        if two_level_pre_reduce and ranks_per_node > 1 and (peer // ranks_per_node) != owner_node:
                            peer_node = peer // ranks_per_node
                            if peer_node != cur_node:
                                flush_node()
                                cur_node = peer_node
                            node_buf.append(received)
                        else:
                            flush_node()
                            total.add_(received)
                    flush_node()
                result[index].copy_(total)
        partial[key] = result
    begin = rank * home
    partial["counts"] = torch.from_numpy(plan.source_counts[:, begin : begin + home].sum(0))


def compare_home_gradients(actual, fixed, start):
    """Compare against logical, unsplit token-axis MX groups one expert at a time."""
    metrics = {}
    for name in ("dw1", "dw2"):
        experts = []
        for i, expected in enumerate(fixed[name]):
            observed = actual[name][i].detach().cpu().reshape(-1)
            expected = expected.reshape(-1)
            max_abs, error_sq, target_sq, nonfinite = 0.0, 0.0, 0.0, 0
            for offset in range(0, len(expected), 1 << 20):
                a = observed[offset : offset + (1 << 20)].float()
                b = expected[offset : offset + (1 << 20)].float()
                valid = torch.isfinite(a) & torch.isfinite(b)
                nonfinite += int((~valid).sum())
                diff = torch.where(valid, a - b, 0)
                max_abs = max(max_abs, diff.abs().max().item())
                error_sq += diff.square().sum(dtype=torch.float64).item()
                target_sq += torch.where(valid, b, 0).square().sum(dtype=torch.float64).item()
            experts.append(
                dict(
                    expert=start + i,
                    max_abs=max_abs,
                    nonfinite=nonfinite,
                    relative_l2=(error_sq / max(target_sq, 1e-30)) ** 0.5,
                )
            )
        metrics[name] = experts
    return metrics
