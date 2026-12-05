#!/usr/bin/env python3
"""Compare two pinned declared ancestry DAGs against an unchanged scored roster.

A clean candidate after a dirty baseline is a change in the declaration,
not a recovery of blind status or evidence that the new declarations are
physically correct. No underlying trace files are opened. A trace's own roots
can stay constant while its declared cross-split shared roots change, so the
two changes are reported independently.
"""
import argparse
from collections import defaultdict, deque
import csv
from itertools import combinations
import json
from pathlib import Path

if __package__:
    from . import audit_trace_split_ancestry as ancestry
    from .audit_trace_split_digests import read_bounded
else:
    import audit_trace_split_ancestry as ancestry
    from audit_trace_split_digests import read_bounded


def _declarations(raw, pin):
    return {tuple(x) for x in ancestry._rows(raw, pin, ancestry.GRAPH_HEADER,
                                              ancestry.EDGE_ROW_CAP)}


def _support(rows, root_index):
    """Topologically propagate shared-index root bitsets over validated rows."""
    children = defaultdict(list)
    needs = {}
    q = deque()
    for child, parent in rows:
        needs.setdefault(child, 0)
        if parent:
            children[parent].append(child)
            needs[child] += 1
        else:
            q.append(child)
    support = dict.fromkeys(needs, 0)
    for root in q:
        support[root] = 1 << root_index[root]
    while q:
        node = q.popleft()
        for child in children[node]:
            support[child] |= support[node]
            needs[child] -= 1
            if needs[child] == 0:
                q.append(child)
    return support


def audit(split_raw, split_pin, baseline_raw, baseline_pin, candidate_raw, candidate_pin):
    baseline = ancestry.audit(split_raw, split_pin, baseline_raw, baseline_pin)
    candidate = ancestry.audit(split_raw, split_pin, candidate_raw, candidate_pin)
    roster = sorted(ancestry._rows(split_raw, split_pin, ancestry.SPLIT_HEADER,
                                   ancestry.NODE_CAP))
    old = _declarations(baseline_raw, baseline_pin)
    new = _declarations(candidate_raw, candidate_pin)
    roots = sorted({node for node, parent in old | new if not parent})
    root_index = {root: i for i, root in enumerate(roots)}
    before, after = _support(old, root_index), _support(new, root_index)
    old_split_mask, new_split_mask = defaultdict(int), defaultdict(int)
    changed = []
    for split, trace in roster:
        a, b = before[trace], after[trace]
        old_split_mask[split] |= a
        new_split_mask[split] |= b
        if a != b:
            removed, added = a & ~b, b & ~a
            changed.append({
                "split": split, "trace_id": trace,
                "removed_root_count": removed.bit_count(),
                "added_root_count": added.bit_count(),
                "first_removed_root": roots[(removed & -removed).bit_length() - 1] if removed else None,
                "first_added_root": roots[(added & -added).bit_length() - 1] if added else None,
            })

    def other_split_masks(split_masks):
        splits = sorted(split_masks)
        prefixes = [0]
        for split in splits:
            prefixes.append(prefixes[-1] | split_masks[split])
        other = {}
        suffix = 0
        for i in range(len(splits) - 1, -1, -1):
            split = splits[i]
            other[split] = prefixes[i] | suffix
            suffix |= split_masks[split]
        return other

    old_other, new_other = map(other_split_masks, (old_split_mask, new_split_mask))
    exposure_changes = []
    for split, trace in roster:
        a = before[trace] & old_other[split]
        b = after[trace] & new_other[split]
        if a != b:
            removed, added = a & ~b, b & ~a
            exposure_changes.append({
                "split": split, "trace_id": trace,
                "baseline_shared_root_count": a.bit_count(),
                "candidate_shared_root_count": b.bit_count(),
                "removed_root_count": removed.bit_count(),
                "added_root_count": added.bit_count(),
                "first_removed_root": roots[(removed & -removed).bit_length() - 1] if removed else None,
                "first_added_root": roots[(added & -added).bit_length() - 1] if added else None,
            })

    pairs = []
    for left, right in combinations(sorted(old_split_mask), 2):
        a = old_split_mask[left] & old_split_mask[right]
        b = new_split_mask[left] & new_split_mask[right]
        removed, added = a & ~b, b & ~a
        if removed or added:
            pairs.append({"splits": [left, right], "removed_root_count": removed.bit_count(),
                          "added_root_count": added.bit_count(),
                          "unchanged_root_count": (a & b).bit_count(),
                          "first_removed_root": roots[(removed & -removed).bit_length() - 1] if removed else None,
                          "first_added_root": roots[(added & -added).bit_length() - 1] if added else None})

    def declarations(rows):
        return [{"trace_id": t, "parent_trace_id": p or None} for t, p in sorted(rows)]

    return {
        "scope": "PINNED_DECLARED_ANCESTRY_REVISION_NOT_PHYSICAL_PROVENANCE",
        "split_manifest_sha256": split_pin,
        "baseline_manifest_sha256": baseline_pin,
        "candidate_manifest_sha256": candidate_pin,
        "scored_traces_by_split": baseline["scored_traces_by_split"],
        "baseline_cross_split_roots": baseline["cross_split_roots"],
        "candidate_cross_split_roots": candidate["cross_split_roots"],
        "baseline_declared_disjoint": baseline["declared_ancestry_disjoint"],
        "candidate_declared_disjoint": candidate["declared_ancestry_disjoint"],
        "removed_declarations": declarations(old - new),
        "added_declarations": declarations(new - old),
        "scored_traces_with_changed_root_support": changed,
        "split_pairs_with_changed_shared_roots": pairs,
        "scored_traces_with_changed_cross_split_shared_roots": exposure_changes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("splits", "baseline", "candidate"):
        parser.add_argument("--" + role, type=Path, required=True)
        parser.add_argument("--" + role + "-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(read_bounded(args.splits), args.splits_sha256,
                       read_bounded(args.baseline), args.baseline_sha256,
                       read_bounded(args.candidate), args.candidate_sha256)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"lineage revision unavailable: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    # A candidate with zero declared overlap still does not erase the old flag.
    return int(not (report["baseline_declared_disjoint"] and report["candidate_declared_disjoint"]))


if __name__ == "__main__":
    raise SystemExit(main())
