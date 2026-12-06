#!/usr/bin/env python3
"""Classify the first observed A/B marks under independently pinned row order.

The plan assigns row identities to ordered bin ordinals. Strict order between
different bins is an external assumption, not inferred from exported times.
An optional row_epochs map makes bin ordinals local to each epoch. No order
between different epochs is implied; cross-epoch edges may only come from
bridge_edges under an independently pinned receipt and matching frozen bridge
source. A bridge orders its endpoints and consequences, not a whole epoch.
The observation lists marker bits by row identity; the separate precedence
receipt supplies declared before/after edges. This checks bytes and declared
scope, not physical clock alignment, sample completeness, edge authenticity,
or time of a physical transition. SAME_ROW is not physical simultaneity.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields


MAX_BYTES = 4_000_000
MAX_ROWS = 20_000
MAX_EDGES = 80_000
SHA = re.compile(r"[a-f0-9]{64}\Z")
ROW_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}\Z")
LABEL = {1: "A_FIRST", 2: "B_FIRST", 3: "SAME_ROW"}


def _schema(value, fields):
    if type(value) is not dict or value.keys() != set(fields.split()):
        raise ValueError("unexpected marker plan or receipt fields")


def _digest(value):
    if type(value) is not str or SHA.fullmatch(value) is None:
        raise ValueError("expected lowercase SHA-256")
    return value


def _open(raw, digest):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("invalid bounded marker input")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("marker input does not match externally pinned SHA-256")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def audit(plan_raw, plan_sha, markers_raw, markers_sha, precedence_raw, precedence_sha):
    pins = {_digest(p) for p in (plan_sha, markers_sha, precedence_sha)}
    if len(pins) != 3:
        raise ValueError("plan, markers and precedence need independent byte identities")
    plan, markers, order = (_open(raw, sha) for raw, sha in (
        (plan_raw, plan_sha), (markers_raw, markers_sha), (precedence_raw, precedence_sha)))
    epochs_mode = type(plan) is dict and "row_epochs" in plan
    bridge_mode = type(plan) is dict and "epoch_bridge_source_sha256" in plan
    if bridge_mode and not epochs_mode:
        raise ValueError("a bridge source requires explicit row epochs")
    _schema(plan, "context_sha256 precedence_source_sha256 strictly_ordered_bins row_bins"
            + (" row_epochs" if epochs_mode else "")
            + (" epoch_bridge_source_sha256" if bridge_mode else ""))
    _schema(markers, "context_sha256 marker_bits")
    _schema(order, "context_sha256 precedence_source_sha256 edges"
            + (" epoch_bridge_source_sha256 bridge_edges" if bridge_mode else ""))
    scope = _digest(plan["context_sha256"])
    source = _digest(plan["precedence_source_sha256"])
    bridge_source = _digest(plan["epoch_bridge_source_sha256"]) if bridge_mode else None
    if bridge_mode and bridge_source in pins | {scope, source}:
        raise ValueError("bridge source must be a distinct declared identity")
    if len(pins | {scope, source}) != 5:
        raise ValueError("context and precedence source must be distinct declared identities")
    if plan["strictly_ordered_bins"] is not True:
        raise ValueError("strict between-bin order must be explicitly declared")
    rows, bits, edges = plan["row_bins"], markers["marker_bits"], order["edges"]
    if type(rows) is not dict or not 0 < len(rows) <= MAX_ROWS:
        raise ValueError("invalid bounded row roster")
    if type(bits) is not dict or len(bits) > MAX_ROWS:
        raise ValueError("invalid bounded marker roster")
    epochs = plan.get("row_epochs") if epochs_mode else dict.fromkeys(rows, "")
    if epochs_mode and (type(epochs) is not dict or len(epochs) > MAX_ROWS or not all(
            ROW_ID.fullmatch(k) and type(v) is str and ROW_ID.fullmatch(v)
            for k, v in epochs.items())):
        raise ValueError("invalid bounded row epoch roster")
    bridges = order["bridge_edges"] if bridge_mode else []
    if type(edges) is not list or type(bridges) is not list or len(edges) + len(bridges) > MAX_EDGES:
        raise ValueError("invalid bounded edge roster")
    if not all(ROW_ID.fullmatch(k) and type(v) is int and 0 <= v <= 2**31-1
               for k, v in rows.items()):
        raise ValueError("invalid row identity or bin ordinal")
    if not all(ROW_ID.fullmatch(k) and type(v) is int and 0 <= v <= 3 for k, v in bits.items()):
        raise ValueError("invalid marker bits")
    def pairs_from(records):
        pairs = set()
        for edge in records:
            if type(edge) is not list or len(edge) != 2 or not all(
                    type(k) is str and ROW_ID.fullmatch(k) for k in edge):
                raise ValueError("invalid precedence endpoint")
            pair = tuple(edge)
            if pair in pairs:
                raise ValueError("duplicate precedence edge")
            pairs.add(pair)
        return pairs

    pairs, bridge_pairs = pairs_from(edges), pairs_from(bridges)
    if pairs & bridge_pairs:
        raise ValueError("duplicate precedence edge across anchor roles")
    report = {"scope": "FIRST_OBSERVED_MARKERS_ONLY", "context_sha256": scope,
              "precedence_source_sha256": source, "plan_sha256": plan_sha,
              "markers_sha256": markers_sha, "precedence_sha256": precedence_sha,
              "rows": len(rows), "declared_edges": len(edges)}
    if epochs_mode:
        report.update(bin_order_scope="WITHIN_DECLARED_EPOCH_ONLY",
                      epochs=len(set(epochs.values())), declared_bridge_edges=len(bridges))
    if bridge_mode:
        report["epoch_bridge_source_sha256"] = bridge_source
        if _digest(order["epoch_bridge_source_sha256"]) != bridge_source:
            return {**report, "status": "HOLD", "reason": "FROZEN_BRIDGE_SOURCE_MISMATCH"}
    if (_digest(markers["context_sha256"]) != scope or
            _digest(order["context_sha256"]) != scope or
            _digest(order["precedence_source_sha256"]) != source):
        return {**report, "status": "HOLD", "reason": "FROZEN_CONTEXT_OR_SOURCE_MISMATCH"}
    if rows.keys() != bits.keys() or rows.keys() != epochs.keys() or any(
            a not in rows or b not in rows for a, b in pairs | bridge_pairs):
        return {**report, "status": "HOLD", "reason": "FROZEN_ROW_ROSTER_MISMATCH"}
    if any(epochs[a] != epochs[b] for a, b in pairs) or any(
            epochs[a] == epochs[b] for a, b in bridge_pairs):
        return {**report, "status": "HOLD", "reason": "PRECEDENCE_EDGE_ROLE_MISMATCH"}
    if any(rows[a] > rows[b] for a, b in pairs):
        return {**report, "status": "HOLD", "reason": "CONTRADICTS_STRICT_BIN_ORDER"}

    # Add only linear-size barriers for strict bin order: all rows of one
    # occupied bin precede a barrier, which precedes all rows of the next.
    # Barriers are unmarked and keys cannot collide with original row IDs.
    children = {k: [] for k in rows}
    indegree = dict.fromkeys(rows, 0)
    graph_bits = dict(bits)

    def connect(a, b):
        children[a].append(b)
        indegree[b] += 1

    groups = {}
    for k, epoch in epochs.items():
        groups.setdefault(epoch, {}).setdefault(rows[k], []).append(k)
    for epoch, bins in groups.items():
        ordered = sorted(bins)
        for low, high in zip(ordered, ordered[1:]):
            barrier = (epoch, low)
            children[barrier], indegree[barrier], graph_bits[barrier] = [], 0, 0
            for k in bins[low]:
                connect(k, barrier)
            for k in bins[high]:
                connect(barrier, k)

    for a, b in pairs:
        if rows[a] == rows[b]:
            connect(a, b)
    for a, b in bridge_pairs:
        connect(a, b)
    queue = [k for k in indegree if indegree[k] == 0]
    seen_mark = dict.fromkeys(indegree, False)
    mask = 0
    earliest = None
    for k, b in bits.items():
        mask |= b
        if b and not epochs_mode:
            earliest = rows[k] if earliest is None else min(earliest, rows[k])
    witnesses = {}
    visited = 0
    while queue:
        k = queue.pop()
        visited += 1
        mark = graph_bits[k]
        if mark and not seen_mark[k]:
            label = LABEL[mark]
            witnesses[label] = min(k, witnesses.get(label, k))
        for nxt in children[k]:
            seen_mark[nxt] |= bool(mark) or seen_mark[k]
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if visited != len(indegree):
        return {**report, "status": "HOLD", "reason": "CYCLIC_PRECEDENCE"}
    if mask != 3:
        return {**report, "status": "HOLD", "reason": "MISSING_MARKER",
                "observed_mask": mask}
    support = sorted(witnesses)
    if not epochs_mode:
        report["earliest_marked_bin"] = earliest
    return {**report, "status": "PASS" if len(support) == 1 else "HOLD",
            "reason": "OBSERVED_CLASS_INVARIANT" if len(support) == 1 else "AMBIGUOUS_PRECEDENCE",
            "possible_classes": support,
            "certified_class": support[0] if len(support) == 1 else None,
            "possible_first_row_witness": witnesses}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    roles = ("plan", "markers", "precedence")
    for role in roles:
        parser.add_argument(role, type=Path)
        parser.add_argument("--" + role + "-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        entries = []
        for role in roles:
            with getattr(args, role).open("rb") as stream:
                entries.extend((stream.read(MAX_BYTES+1), getattr(args, role + "_sha256")))
        result = audit(*entries)
    except (ValueError, OSError, RecursionError) as exc:
        print("invalid marker precedence input: " + str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
