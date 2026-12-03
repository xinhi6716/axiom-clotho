#!/usr/bin/env python3
"""Find inclusion-minimal evidence-layer explanations for train-to-held reach.

Paths may traverse any scored split. Sufficiency is relative to the pinned
graph and uses any held trace as the destination: different minimal layer
sets may connect to different held traces. Layer omission is a diagnostic,
not a deletion, decontamination, or verification of physical identity.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

if __package__:
    from . import audit_trace_fused_exposure as fused
else:
    import audit_trace_fused_exposure as fused

LAYERS = fused.LAYERS
MASKS = tuple(sorted(range(1 << len(LAYERS)), key=lambda k: (k.bit_count(), k)))
LAYER_BIT = {layer: 1 << i for i, layer in enumerate(LAYERS)}
FULL = (1 << len(LAYERS)) - 1
MAX_MEMBERSHIPS = 20_000


def _layer_names(mask):
    return [name for name in LAYERS if mask & LAYER_BIT[name]]


def layer_sufficiency(scored, training, held, by_group):
    """Run eight disjoint-set passes over observed hyperedge memberships."""
    hits = {t: [] for t in training}
    counts = []
    for mask in MASKS:
        parent = {t: t for t in scored}
        size = dict.fromkeys(scored, 1)

        def find(t):
            while t != parent[t]:
                parent[t] = parent[parent[t]]
                t = parent[t]
            return t

        for group, members in by_group.items():
            if len(members) < 2 or not (LAYER_BIT[group[0]] & mask):
                continue
            first = members[0]
            for t in members[1:]:
                a, b = find(first), find(t)
                if a == b:
                    continue
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]
        roots = {find(t) for t in held}
        count = 0
        for t in training:
            if find(t) in roots:
                hits[t].append(mask)
                count += 1
        counts.append({"layers": _layer_names(mask), "reached_training_trace_count": count})
    out = []
    for t in training:
        sufficient = hits[t]
        minima = []
        for mask in sufficient:
            if not any(low & mask == low for low in minima):
                minima.append(mask)
        necessary = FULL if minima else 0
        for mask in minima:
            necessary &= mask
        out.append({
            "trace_id": t,
            "reached_in_full_graph": FULL in sufficient,
            "minimal_sufficient_layer_sets": [_layer_names(m) for m in minima],
            "necessary_layers_across_all_routes_to_any_held_trace": _layer_names(necessary),
        })
    return counts, out


def audit(split_raw, split_pin, graph_raw, graph_pin, digest_raw, digest_pin,
          device_raw, device_pin, training_split, held_split):
    anc, pr = fused.ancestry, fused.provenance
    summary = anc.audit(split_raw, split_pin, graph_raw, graph_pin)
    split_sizes = summary["scored_traces_by_split"]
    if (not isinstance(training_split, str) or not isinstance(held_split, str)
            or training_split == held_split or training_split not in split_sizes
            or held_split not in split_sizes):
        raise ValueError("select distinct declared training and held split names")
    pr.audit(digest_raw, digest_pin, device_raw, device_pin)
    roster = {(s, t) for s, t in anc._rows(split_raw, split_pin, anc.SPLIT_HEADER, anc.NODE_CAP)}
    digests = {(s, t): d for s, t, d in pr._validated_rows(digest_raw)}
    devices = {(s, t): (ns, dev) for s, t, ns, dev in pr._validated_rows(device_raw)}
    if roster != digests.keys() or roster != devices.keys():
        raise ValueError("all declarations must match the exact scored (split, trace_id) roster")
    memberships = defaultdict(list)
    count = 0

    def add(trace, group):
        nonlocal count
        count += 1
        if count > MAX_MEMBERSHIPS:
            raise ValueError("fused graph exceeds membership budget")
        memberships[group].append(trace)

    scored = sorted(t for _, t in roster)
    training = sorted(t for s, t in roster if s == training_split)
    held = sorted(t for s, t in roster if s == held_split)
    for s, t in sorted(roster):
        add(t, ("digest", digests[s, t]))
        add(t, ("device", *devices[s, t]))
    for t, root in fused._root_groups(graph_raw, graph_pin, scored):
        add(t, root)
    subsets, traces = layer_sufficiency(scored, training, held, memberships)
    return {
        "scope": "DECLARED_LAYER_SUFFICIENCY_TO_ANY_HELD_TRACE_NOT_PHYSICAL_PROVENANCE_OR_ACCESS_HISTORY",
        "manifest_sha256": {"splits": split_pin, "ancestry": graph_pin,
                            "digests": digest_pin, "devices": device_pin},
        "training_split": training_split,
        "held_split": held_split,
        "scored_traces_by_split": split_sizes,
        "paired_splits_declared_disjoint_under_fusion": not subsets[-1]["reached_training_trace_count"],
        "layer_subset_summary": subsets,
        "training_traces": traces,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("splits", "ancestry", "digests", "devices")
    for name in names:
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--training-split", required=True)
    parser.add_argument("--held-split", required=True)
    args = parser.parse_args(argv)
    try:
        inputs = [item for name in names
                  for item in (fused.read_bounded(getattr(args, name)), getattr(args, name + "_sha256"))]
        report = audit(*inputs, args.training_split, args.held_split)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"trace layer sufficiency audit unavailable: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return int(not report["paired_splits_declared_disjoint_under_fusion"])


if __name__ == "__main__":
    raise SystemExit(main())
