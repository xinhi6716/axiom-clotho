#!/usr/bin/env python3
"""Read-only minimum training quarantine under fixed split memberships.

Each training trace sharing any declared root with the protected held split
must be removed. Removing scored membership does not delete ancestry nodes
or change the declared roots of remaining traces. Other splits are not
repaired. This cannot verify underlying bytes, physical lineage or omitted
edges, and cannot make already-exposed held data blind again.
"""
import argparse
from collections import defaultdict, deque
import csv
import json
from pathlib import Path

if __package__:
    from . import audit_trace_split_ancestry as ancestry
    from .audit_trace_split_digests import read_bounded
else:
    import audit_trace_split_ancestry as ancestry
    from audit_trace_split_digests import read_bounded


def audit(split_raw, split_pin, graph_raw, graph_pin, training_split, held_split):
    original = ancestry.audit(split_raw, split_pin, graph_raw, graph_pin)
    sizes = original["scored_traces_by_split"]
    if (not isinstance(training_split, str) or not isinstance(held_split, str)
            or training_split == held_split or training_split not in sizes
            or held_split not in sizes):
        raise ValueError("require two distinct nonempty declared training and protected splits")

    training = sorted(trace for split, trace in ancestry._rows(
        split_raw, split_pin, ancestry.SPLIT_HEADER, ancestry.NODE_CAP)
        if split == training_split)
    # The existing verifier already validated both pins and the entire DAG.
    roots = []
    children = defaultdict(list)
    indegree = {}
    for node, parent in ancestry._rows(graph_raw, graph_pin, ancestry.GRAPH_HEADER,
                                      ancestry.EDGE_ROW_CAP):
        if parent:
            children[parent].append(node)
            indegree[node] = indegree.get(node, 0) + 1
        else:
            roots.append(node)
            indegree[node] = 0
    overlap = [
        row for row in original["cross_split_roots"]
        if {training_split, held_split} <= row["witness_trace_by_split"].keys()
    ]
    # Propagate only roots proved shared by the original declarations.
    support = dict.fromkeys(indegree, 0)
    for idx, row in enumerate(overlap):
        support[row["root_trace_id"]] = 1 << idx
    queue = deque(roots)
    while queue:
        node = queue.popleft()
        for child in children[node]:
            support[child] |= support[node]
            indegree[child] -= 1
            if not indegree[child]:
                queue.append(child)

    quarantine = []
    for trace in training:
        bits = support[trace]
        if bits:
            row = overlap[(bits & -bits).bit_length() - 1]
            quarantine.append({
                "training_trace_id": trace,
                "shared_root_count": bits.bit_count(),
                "declared_root_witness": row["root_trace_id"],
                "protected_trace_witness": row["witness_trace_by_split"][held_split],
            })
    remaining = len(training) - len(quarantine)
    return {
        "scope": "PINNED_DECLARED_TRAIN_HELD_ROOT_QUARANTINE_PLAN_ONLY",
        "split_manifest_sha256": split_pin,
        "ancestry_manifest_sha256": graph_pin,
        "training_split": training_split,
        "protected_split": held_split,
        "training_trace_count": len(training),
        "protected_trace_count": sizes[held_split],
        "original_pair_shared_roots": overlap,
        "minimum_training_quarantine_count": len(quarantine),
        "training_quarantine": quarantine,
        "hypothetical_training_retained_count": remaining,
        "hypothetical_training_is_empty": remaining == 0,
        "original_pair_root_disjoint": not quarantine,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("splits", "ancestry"):
        parser.add_argument("--" + role, type=Path, required=True)
        parser.add_argument("--" + role + "-sha256", required=True)
    parser.add_argument("--training-split", required=True)
    parser.add_argument("--protected-split", required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(read_bounded(args.splits), args.splits_sha256,
                       read_bounded(args.ancestry), args.ancestry_sha256,
                       args.training_split, args.protected_split)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"training quarantine unavailable: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return int(not report["original_pair_root_disjoint"])


if __name__ == "__main__":
    raise SystemExit(main())
