#!/usr/bin/env python3
"""Reconcile declared inference calls with an externally pinned prediction roster.

Plan: {"format":"prediction-roster-v1","groups":[{"group_id":"device-01",
"row_ids":["row-01","row-02"]}]}. Receipt: {"format":"inference-calls-v1",
"roster_sha256":"...","batches":[{"batch_id":"call-01","row_ids":["row-01","row-02"]}]}.

Use globally unique row IDs, one roster group per physical group, and one
receipt batch per actual inference call. Freeze the plan before outcomes are
known; slots without observations still belong in it. No features, targets,
or scores are accepted in either file. This checks declared membership, not
lineage, feature availability, freeze time, or proof that inference ran.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, PIN, match, pinned
else:
    from predict_curve_from_saved_ridge import IDENT, PIN, match, pinned

MAX_BUCKETS = 4096
MAX_ROWS = 50000
ROSTER_FORMAT = "prediction-roster-v1"
RECEIPT_FORMAT = "inference-calls-v1"


def require_fields(obj, expected, where):
    if type(obj) is not dict or obj.keys() != expected:
        raise ValueError(f"unexpected fields in {where}")


def read_rows(buckets, key, *, allow_empty):
    if type(buckets) is not list or not int(not allow_empty) <= len(buckets) <= MAX_BUCKETS:
        raise ValueError(f"invalid number of {key} entries")
    by_id = {}
    total = 0
    for bucket in buckets:
        require_fields(bucket, {key, "row_ids"}, key)
        ident, rows = bucket[key], bucket["row_ids"]
        if not match(ident, IDENT) or ident in by_id:
            raise ValueError(f"invalid or duplicate {key}")
        if type(rows) is not list or not rows or total + len(rows) > MAX_ROWS:
            raise ValueError(f"invalid row array or total row budget exceeded in {key}")
        if not all(match(row, IDENT) for row in rows):
            raise ValueError("invalid row ID")
        by_id[ident] = rows
        total += len(rows)
    return by_id


def audit(plan, receipt, roster_sha256):
    require_fields(plan, {"format", "groups"}, "prediction roster")
    require_fields(receipt, {"format", "roster_sha256", "batches"}, "inference receipt")
    if plan["format"] != ROSTER_FORMAT or receipt["format"] != RECEIPT_FORMAT:
        raise ValueError("unsupported format")
    if not match(roster_sha256, PIN) or receipt["roster_sha256"] != roster_sha256:
        raise ValueError("receipt does not reference the pinned roster")
    groups = read_rows(plan["groups"], "group_id", allow_empty=False)
    batches = read_rows(receipt["batches"], "batch_id", allow_empty=True)
    owner = {}
    for group, rows in groups.items():
        for row in rows:
            if row in owner:
                raise ValueError("duplicate row ID in frozen prediction roster")
            owner[row] = group

    submitted = Counter()
    group_batches = defaultdict(set)
    for batch, rows in batches.items():
        submitted.update(rows)
        for row in rows:
            if row in owner:
                group_batches[owner[row]].add(batch)

    missing = sorted(owner.keys() - submitted.keys())
    unexpected = sorted(submitted.keys() - owner.keys())
    duplicate = sorted(row for row, count in submitted.items() if count > 1)
    split = sorted(group for group, calls in group_batches.items() if len(calls) > 1)
    return {
        "scope": "DECLARED_PREDICTION_ROSTER_AND_GROUP_BATCH_MEMBERSHIP_ONLY",
        "status": "HOLD" if missing or unexpected or duplicate or split else "COMPLETE",
        "roster_sha256": roster_sha256,
        "planned_rows": len(owner),
        "planned_groups": len(groups),
        "submitted_rows": sum(submitted.values()),
        "submitted_batches": len(batches),
        "missing_row_ids": missing,
        "unexpected_row_ids": unexpected,
        "duplicate_row_ids": duplicate,
        "split_group_ids": split,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "receipt"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        plan = pinned(args.roster, args.expected_roster_sha256)
        receipt = pinned(args.receipt, args.expected_receipt_sha256)
        result = audit(plan, receipt, args.expected_roster_sha256)
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"prediction roster audit unavailable: {exc}\n")
    result["receipt_sha256"] = args.expected_receipt_sha256
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0 if result["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
