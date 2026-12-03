#!/usr/bin/env python3
"""Find trace roots shared by splits from two externally pinned v1 manifests.

Split CSV: split,trace_id (each scored trace has exactly one split).
Ancestry CSV: trace_id,parent_trace_id (empty parent explicitly declares a
root, otherwise each row declares one edge; no implied roots). Trace IDs
are logical keys, never opened. A clean result cannot verify provenance,
raw-byte identity, independent devices, or omitted edges.
"""
import argparse
from collections import Counter, defaultdict, deque
import csv
import hashlib
import io
import json
from pathlib import Path

if __package__:
    from .audit_trace_split_digests import HEX, MAX_BYTES, SPLIT, read_bounded, valid_key
else:
    from audit_trace_split_digests import HEX, MAX_BYTES, SPLIT, read_bounded, valid_key


SPLIT_HEADER = ["split", "trace_id"]
GRAPH_HEADER = ["trace_id", "parent_trace_id"]
NODE_CAP = 2048
EDGE_ROW_CAP = 8192
SPLIT_CAP = 32


def _rows(raw, pin, header, cap):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("expected bounded manifest bytes")
    if not isinstance(pin, str) or not HEX.fullmatch(pin):
        raise ValueError("external manifest pin must be lowercase SHA-256")
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("manifest SHA-256 does not match external pin")
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(rows, None) != header:
        raise ValueError("expected header: " + ",".join(header))
    for i, row in enumerate(rows):
        if i >= cap or len(row) != len(header):
            raise ValueError("invalid manifest row width or cap exceeded")
        yield row


def audit(split_raw, split_pin, graph_raw, graph_pin):
    roster = {}
    for split, trace in _rows(split_raw, split_pin, SPLIT_HEADER, NODE_CAP):
        if not SPLIT.fullmatch(split) or not valid_key(trace) or trace in roster:
            raise ValueError("invalid split/key or trace assigned more than once")
        roster[trace] = split
    sizes = Counter(roster.values())
    if not 2 <= len(sizes) <= SPLIT_CAP:
        raise ValueError("require two to 32 nonempty splits")

    parent_sets = {}
    for trace, parent in _rows(graph_raw, graph_pin, GRAPH_HEADER, EDGE_ROW_CAP):
        if not valid_key(trace) or (parent and not valid_key(parent)):
            raise ValueError("invalid ancestry key")
        parents = parent_sets.setdefault(trace, set())
        if len(parent_sets) > NODE_CAP or parent in parents or (parents and (not parent or "" in parents)):
            raise ValueError("ancestry node cap, duplicate edge, or mixed root and parents")
        parents.add(parent)
    if not roster.keys() <= parent_sets.keys():
        raise ValueError("scored trace missing an ancestry declaration")
    roots = sorted(trace for trace, parents in parent_sets.items() if parents == {""})
    support = dict.fromkeys(parent_sets, 0)
    children = defaultdict(list)
    needs = {}
    for trace, parents in parent_sets.items():
        needs[trace] = 0 if parents == {""} else len(parents)
        for parent in parents - {""}:
            if parent not in parent_sets:
                raise ValueError("parent trace missing an ancestry declaration")
            children[parent].append(trace)
    for i, trace in enumerate(roots):
        support[trace] = 1 << i
    pending = deque(roots)
    visited = 0
    while pending:
        trace = pending.popleft()
        visited += 1
        for child in children[trace]:
            support[child] |= support[trace]
            needs[child] -= 1
            if needs[child] == 0:
                pending.append(child)
    if visited != len(parent_sets):
        raise ValueError("ancestry contains a cycle, possibly disconnected from scored traces")

    # For each root and split record only the lexically first scored witness.
    # Each root bit contributes at most once per split, even for diamond DAGs.
    used_in_split = defaultdict(int)
    witnesses = defaultdict(dict)
    for trace, split in sorted(roster.items()):
        unseen = support[trace] & ~used_in_split[split]
        used_in_split[split] |= unseen
        while unseen:
            bit = unseen & -unseen
            witnesses[bit.bit_length() - 1][split] = trace
            unseen ^= bit
    shared = [{"root_trace_id": roots[i], "witness_trace_by_split": dict(sorted(roles.items()))}
              for i, roles in sorted(witnesses.items()) if len(roles) > 1]
    return {
        "scope": "PINNED_DECLARED_ROOT_OVERLAP_NOT_PHYSICAL_PROVENANCE",
        "split_manifest_sha256": split_pin,
        "ancestry_manifest_sha256": graph_pin,
        "scored_traces_by_split": dict(sorted(sizes.items())),
        "declared_ancestry_nodes": len(parent_sets),
        "declared_roots": len(roots),
        "used_roots": len(witnesses),
        "cross_split_root_count": len(shared),
        "cross_split_roots": shared,
        "declared_ancestry_disjoint": not shared,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("splits", "ancestry"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(read_bounded(args.splits), args.splits_sha256,
                       read_bounded(args.ancestry), args.ancestry_sha256)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"split ancestry audit unavailable: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return 0 if report["declared_ancestry_disjoint"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
