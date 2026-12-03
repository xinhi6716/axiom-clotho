#!/usr/bin/env python3
"""Read-only exposure reachability over declared digest, device and root groups.

A shortest route can need multiple evidence layers and intermediate scored
traces. Route length counts group traversals, never evidential likelihood.
The manifests express declared dependencies, not verified physical identity,
actual data access, or the existence or absence of all dependencies.
"""
import argparse
from collections import defaultdict, deque
import csv
import json
from pathlib import Path

if __package__:
    from . import audit_trace_split_ancestry as ancestry
    from . import audit_trace_split_provenance as provenance
    from .audit_trace_split_digests import read_bounded
else:
    import audit_trace_split_ancestry as ancestry
    import audit_trace_split_provenance as provenance
    from audit_trace_split_digests import read_bounded

LAYERS = ("digest", "device", "root")


def _root_groups(graph, pin, scored):
    # The caller has already verified the DAG. Propagate saturated root sets
    # as integers rather than expanding every root-to-trace path.
    children = defaultdict(list)
    needs = defaultdict(int)
    roots = []
    for child, parent in ancestry._rows(graph, pin, ancestry.GRAPH_HEADER, ancestry.EDGE_ROW_CAP):
        if parent:
            children[parent].append(child)
            needs[child] += 1
        else:
            roots.append(child)
    roots.sort()
    pending = deque(roots)
    bits = defaultdict(int, {root: 1 << i for i, root in enumerate(roots)})
    while pending:
        node = pending.popleft()
        for child in children[node]:
            bits[child] |= bits[node]
            needs[child] -= 1
            if not needs[child]:
                pending.append(child)
    for trace in scored:
        remaining = bits[trace]
        while remaining:
            bit = remaining & -remaining
            yield trace, ("root", roots[bit.bit_length() - 1])
            remaining ^= bit


def _routes(by_group, by_trace, held, layer=None):
    """Multi-source BFS on a hypergraph; expand each group at most once."""
    found = {trace: (0, None, None) for trace in held}
    pending = deque(held)
    expanded = set()
    while pending:
        trace = pending.popleft()
        distance = found[trace][0]
        for group in by_trace[trace]:
            if (layer is not None and group[0] != layer) or group in expanded:
                continue
            expanded.add(group)
            for other in by_group[group]:
                if other not in found:
                    found[other] = (distance + 1, trace, group)
                    pending.append(other)
    return found


def audit(split_raw, split_pin, graph_raw, graph_pin, digest_raw, digest_pin,
          device_raw, device_pin, training_split, held_split):
    graph_report = ancestry.audit(split_raw, split_pin, graph_raw, graph_pin)
    split_sizes = graph_report["scored_traces_by_split"]
    if not (isinstance(training_split, str) and isinstance(held_split, str)
            and training_split != held_split and training_split in split_sizes
            and held_split in split_sizes):
        raise ValueError("select distinct declared training and held split names")
    declared = provenance.audit(digest_raw, digest_pin, device_raw, device_pin)
    roster = {(split, trace) for split, trace in ancestry._rows(
        split_raw, split_pin, ancestry.SPLIT_HEADER, ancestry.NODE_CAP)}
    digest_at = {(split, trace): digest
                 for split, trace, digest in provenance._validated_rows(digest_raw)}
    device_at = {(split, trace): (ns, dev)
                 for split, trace, ns, dev in provenance._validated_rows(device_raw)}
    if roster != digest_at.keys() or roster != device_at.keys():
        raise ValueError("all declarations must match the exact scored (split, trace_id) roster")

    split_at = {trace: split for split, trace in roster}
    scored = sorted(split_at)
    held = [trace for trace in scored if split_at[trace] == held_split]
    training = [trace for trace in scored if split_at[trace] == training_split]
    by_trace = defaultdict(list)
    by_group = defaultdict(list)

    def add(trace, group):
        by_trace[trace].append(group)
        by_group[group].append(trace)

    for trace in scored:
        key = (split_at[trace], trace)
        add(trace, ("digest", digest_at[key]))
        add(trace, ("device", *device_at[key]))
    for trace, group in _root_groups(graph_raw, graph_pin, scored):
        add(trace, group)

    routes = _routes(by_group, by_trace, held)
    layer_seen = {layer: set(_routes(by_group, by_trace, held, layer))
                  for layer in LAYERS}
    reached = [trace for trace in training if trace in routes]
    multilayer = [trace for trace in reached
                  if not any(trace in layer_seen[layer] for layer in LAYERS)]
    # A compact shared predecessor forest suffices to reconstruct paths from
    # every reached training trace without emitting many copies of long routes.
    necessary = set()
    for trace in reached:
        while trace is not None and trace not in necessary:
            necessary.add(trace)
            trace = routes[trace][1]
    witnesses = []
    for trace in sorted(necessary):
        distance, toward, group = routes[trace]
        witnesses.append({
            "trace_id": trace, "split": split_at[trace], "distance_to_held": distance,
            "next_trace_id": toward,
            "evidence": {"kind": group[0], "key_parts": group[1:]} if group else None,
        })
    return {
        "scope": "PINNED_DECLARED_DEPENDENCY_REACHABILITY_NOT_PHYSICAL_PROVENANCE_OR_ACCESS_HISTORY",
        "manifest_sha256": {"splits": split_pin, "ancestry": graph_pin,
                            "digests": digest_pin, "devices": device_pin},
        "training_split": training_split, "held_split": held_split,
        "scored_traces_by_split": split_sizes,
        "training_reached_by_one_layer": {
            layer: [trace for trace in training if trace in layer_seen[layer]]
            for layer in LAYERS},
        "training_reached_in_fused_graph": reached,
        "training_requiring_multiple_layers": multilayer,
        "paired_splits_declared_disjoint_under_fusion": not reached,
        "global_multi_device_digest_group_count": len(
            declared["digest_groups_with_multiple_declared_device_keys"]),
        "shortest_witness_forest": witnesses,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("splits", "ancestry", "digests", "devices"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--training-split", required=True)
    parser.add_argument("--held-split", required=True)
    args = parser.parse_args(argv)
    try:
        inputs = [item for name in ("splits", "ancestry", "digests", "devices")
                  for item in (read_bounded(getattr(args, name)), getattr(args, name + "_sha256"))]
        report = audit(*inputs, args.training_split, args.held_split)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"fused trace exposure audit unavailable: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return int(not report["paired_splits_declared_disjoint_under_fusion"])


if __name__ == "__main__":
    raise SystemExit(main())
