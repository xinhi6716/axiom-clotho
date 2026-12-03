#!/usr/bin/env python3
"""Quantify trace reassignment pressure from two pinned, declared manifests.

Scored traces are adjacent when they share a declared root; chains of such
links also bind their split. This is a count-only counterfactual: it ignores
split size and nonempty constraints and never changes the split, recommends
using held data or verifies physical independence.
"""
import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from pathlib import Path

if __package__:
    from . import audit_trace_split_ancestry as ancestry
    from .audit_trace_split_digests import read_bounded
else:
    import audit_trace_split_ancestry as ancestry
    from audit_trace_split_digests import read_bounded


def audit(split_raw, split_pin, graph_raw, graph_pin):
    verified = ancestry.audit(split_raw, split_pin, graph_raw, graph_pin)
    roster = dict((trace, split) for split, trace in ancestry._rows(
        split_raw, split_pin, ancestry.SPLIT_HEADER, ancestry.NODE_CAP))
    parents = defaultdict(list)
    children = defaultdict(list)
    for trace, parent in ancestry._rows(
            graph_raw, graph_pin, ancestry.GRAPH_HEADER, ancestry.EDGE_ROW_CAP):
        nodes = parents[trace]
        if parent:
            nodes.append(parent)
            children[parent].append(trace)

    roots = sorted(trace for trace, sources in parents.items() if not sources)
    support = dict.fromkeys(parents, 0)
    needs = {trace: len(sources) for trace, sources in parents.items()}
    queue = deque(roots)
    for i, root in enumerate(roots):
        support[root] = 1 << i
    while queue:
        trace = queue.popleft()
        for child in children[trace]:
            support[child] |= support[trace]
            needs[child] -= 1
            if not needs[child]:
                queue.append(child)

    # Union only scored descendants: an unused branch fed by two roots does
    # not join independently scored traces from those roots.
    leader = {trace: trace for trace in roster}
    size = dict.fromkeys(roster, 1)

    def find(trace):
        while leader[trace] != trace:
            leader[trace] = leader[leader[trace]]
            trace = leader[trace]
        return trace

    first = {}
    for trace in sorted(roster):
        mask = support[trace]
        while mask:
            bit = mask & -mask
            mask ^= bit
            a, b = find(trace), find(first.setdefault(bit, trace))
            if a != b:
                if size[a] < size[b]:
                    a, b = b, a
                leader[b] = a
                size[a] += size[b]

    groups = defaultdict(list)
    for trace in sorted(roster):
        groups[find(trace)].append(trace)
    mixed, changes = [], 0
    for traces in sorted(groups.values()):
        counts = Counter(roster[t] for t in traces)
        if len(counts) == 1:
            continue
        largest = max(counts.values())
        tied = sorted(split for split, count in counts.items() if count == largest)
        cost = len(traces) - largest
        changes += cost
        mixed.append({
            "trace_ids": traces,
            "trace_counts_by_original_split": dict(sorted(counts.items())),
            "minimum_trace_split_reassignments": cost,
            "equally_nearest_original_splits": tied,
            "lexical_tie_witness_split": tied[0],
        })
    return {
        "scope": "PINNED_DECLARED_ROOT_COMPONENTS_UNCONSTRAINED_COUNTERFACTUAL_ONLY",
        "split_manifest_sha256": split_pin,
        "ancestry_manifest_sha256": graph_pin,
        "scored_trace_count": len(roster),
        "declared_cross_split_root_count": verified["cross_split_root_count"],
        "component_count": len(groups),
        "mixed_component_count": len(mixed),
        "minimum_trace_split_reassignments": changes,
        "mixed_components": mixed,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("splits", "ancestry"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(read_bounded(args.splits), args.splits_sha256,
                       read_bounded(args.ancestry), args.ancestry_sha256)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"split component audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["mixed_component_count"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
