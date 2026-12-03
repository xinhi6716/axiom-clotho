#!/usr/bin/env python3
"""Find the least declared evidence-withdrawal cost to disconnect fixed splits.

A withdrawal removes an entire revocable declaration group, never individual
traces or arbitrary links. This is an evidence sensitivity counterfactual;
the unmodified graph's exposure is retained and no past access is exonerated.
"""
import argparse
from collections import defaultdict, deque
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re

if __package__:
    from . import audit_trace_fused_exposure as fused
else:
    import audit_trace_fused_exposure as fused

COST_HEADER = ("kind", "key1", "key2", "cost")
MAX_MEMBERSHIPS = 20_000
MAX_REVOCABLE = 128


def minimum_cut(memberships, training, held, costs):
    """Weighted vertex cut via group splitting. Unlisted groups are immutable."""
    # One unit above the total removable cost is a safe infinity: any finite
    # solution costs at most the sum of all removable groups.
    inf = sum(costs.values()) + 1
    residual = defaultdict(dict)
    source, sink = ("source",), ("sink",)

    def edge(a, b, capacity):
        residual[a][b] = capacity
        residual[b].setdefault(a, 0)

    for t in sorted(training):
        edge(source, ("trace", t), inf)
    for t in sorted(held):
        edge(("trace", t), sink, inf)
    for group in sorted(memberships):
        entry, leave = ("group_in", *group), ("group_out", *group)
        edge(entry, leave, costs.get(group, inf))
        for t in sorted(set(memberships[group])):
            node = ("trace", t)
            edge(node, entry, inf)
            edge(leave, node, inf)

    flow = 0
    while flow < inf:
        parent = {source: None}
        q = deque([source])
        while q and sink not in parent:
            a = q.popleft()
            for b, cap in residual[a].items():
                if cap and b not in parent:
                    parent[b] = a
                    q.append(b)
        if sink not in parent:
            cut = [k for k in sorted(costs) if ("group_in", *k) in parent
                   and ("group_out", *k) not in parent]
            if sum(costs[k] for k in cut) != flow:
                raise ValueError("internal cut certificate does not reconcile")
            return flow, cut
        bottleneck = inf - flow
        b = sink
        while b != source:
            a = parent[b]
            bottleneck = min(bottleneck, residual[a][b])
            b = a
        b = sink
        while b != source:
            a = parent[b]
            residual[a][b] -= bottleneck
            residual[b][a] += bottleneck
            b = a
        flow += bottleneck
    return None, []


def _costs(raw, pin, memberships):
    if len(raw) > 64_000 or not isinstance(pin, str) or sha256(raw).hexdigest() != pin:
        raise ValueError("withdrawal-cost manifest exceeds byte limit or differs from external pin")
    rows = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    if tuple(next(rows, ())) != COST_HEADER:
        raise ValueError("invalid withdrawal-cost manifest header")
    costs = {}
    for row in rows:
        if len(row) != 4 or len(costs) >= MAX_REVOCABLE:
            raise ValueError("invalid withdrawal row or revocable-group budget exceeded")
        kind, key1, key2, cost = row
        key = (kind, key1, key2) if kind == "device" else (kind, key1)
        if ((kind != "device" and key2) or key not in memberships or key in costs
                or not re.fullmatch(r"[1-9][0-9]{0,8}", cost)):
            raise ValueError("invalid, duplicate, or undeclared revocable group/cost")
        costs[key] = int(cost)
    return costs


def audit(split_raw, split_pin, graph_raw, graph_pin, digest_raw, digest_pin,
          device_raw, device_pin, costs_raw, costs_pin, training_split, held_split):
    anc, pr = fused.ancestry, fused.provenance
    summary = anc.audit(split_raw, split_pin, graph_raw, graph_pin)
    split_sizes = summary["scored_traces_by_split"]
    if (not isinstance(training_split, str) or not isinstance(held_split, str)
            or training_split == held_split or training_split not in split_sizes
            or held_split not in split_sizes):
        raise ValueError("select distinct declared training and held splits")
    pr.audit(digest_raw, digest_pin, device_raw, device_pin)
    roster = {(s, t) for s, t in anc._rows(split_raw, split_pin, anc.SPLIT_HEADER, anc.NODE_CAP)}
    digests = {(s, t): d for s, t, d in pr._validated_rows(digest_raw)}
    devices = {(s, t): (ns, dev) for s, t, ns, dev in pr._validated_rows(device_raw)}
    if roster != digests.keys() or roster != devices.keys():
        raise ValueError("declaration rosters must exactly equal pinned scored roster")
    memberships, reverse = defaultdict(list), defaultdict(list)
    count = 0

    def add(trace, g):
        nonlocal count
        count += 1
        if count > MAX_MEMBERSHIPS:
            raise ValueError("fused graph exceeds membership budget")
        memberships[g].append(trace)
        reverse[trace].append(g)

    scored = []
    for s, t in sorted(roster):
        scored.append(t)
        add(t, ("digest", digests[s, t]))
        add(t, ("device", *devices[s, t]))
    for t, root in fused._root_groups(graph_raw, graph_pin, scored):
        add(t, root)
    training = sorted(t for s, t in roster if s == training_split)
    held = sorted(t for s, t in roster if s == held_split)
    original = fused._routes(memberships, reverse, held)
    exposed = [t for t in training if t in original]
    costs = _costs(costs_raw, costs_pin, memberships)
    cost, selected = minimum_cut(memberships, training, held, costs)
    if cost is not None:
        remaining = {g: traces for g, traces in memberships.items() if g not in selected}
        reverse_remaining = {t: [g for g in reverse[t] if g in remaining] for t in scored}
        replay = fused._routes(remaining, reverse_remaining, held)
        if any(t in replay for t in training):
            raise ValueError("internal cut witness fails independent reachability replay")
    return {
        "scope": "DECLARED_EVIDENCE_WITHDRAWAL_COUNTERFACTUAL_NOT_RESTORED_BLINDNESS",
        "manifest_sha256": {"splits": split_pin, "ancestry": graph_pin,
                            "digests": digest_pin, "devices": device_pin, "costs": costs_pin},
        "training_split": training_split, "held_split": held_split,
        "scored_traces_by_split": split_sizes,
        "original_exposed_training_trace_ids": exposed,
        "revocable_group_count": len(costs),
        "minimum_withdrawal_cost": cost,
        "one_tied_minimizer_or_empty": [{"kind": g[0], "key_parts": g[1:], "cost": costs[g]}
                                        for g in selected],
        "decision": ("ORIGINAL_DISJOINT" if not exposed else
                     "IMMUTABLE_EVIDENCE_CONNECTS" if cost is None else "FINITE_COUNTERFACTUAL_CUT"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("splits", "ancestry", "digests", "devices", "costs")
    for k in names:
        parser.add_argument(f"--{k}", required=True, type=Path)
        parser.add_argument(f"--{k}-sha256", required=True)
    parser.add_argument("--training-split", required=True)
    parser.add_argument("--held-split", required=True)
    opt = parser.parse_args(argv)
    try:
        inputs = [v for k in names
                  for v in (fused.read_bounded(getattr(opt, k)), getattr(opt, k + "_sha256"))]
        report = audit(*inputs, opt.training_split, opt.held_split)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"fused evidence withdrawal unavailable: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return int(bool(report["original_exposed_training_trace_ids"]))


if __name__ == "__main__":
    raise SystemExit(main())
