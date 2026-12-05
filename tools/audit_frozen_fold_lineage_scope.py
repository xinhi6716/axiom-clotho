#!/usr/bin/env python3
"""Reconcile per-row physical ownership and exposure across paired folds.

A pinned plan declares arm IDs and rows (fold_id, role, row_id, device_id,
exposure_id). Both TRAIN and TEST are required in every fold. An independently
pinned receipt adds arm_id to each actual row. Its device_id or exposure_id may
be explicitly null when the loader cannot identify it. An exposure ID names a
canonical planned physical condition/protocol, not a model-specific feature.

The check verifies exact logical declarations, not identity or exposure
provenance, availability at prediction time, or train/test independence.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .audit_trace_split_digests import read_bounded
    from .audit_switch_baseline_holdout import _load
    from .audit_benchmark_hierarchy_holdout import _identifier
else:
    from audit_trace_split_digests import read_bounded
    from audit_switch_baseline_holdout import _load
    from audit_benchmark_hierarchy_holdout import _identifier


KEYS = ("fold_id", "role", "row_id")
MEANING = ("device_id", "exposure_id")
ROLES = {"TRAIN", "TEST"}
MAX_ROWS = 20_000


def _list(value, low, high):
    if type(value) is not list or not low <= len(value) <= high:
        raise ValueError("invalid roster size")
    return value


def _row(row, *, receipt):
    fields = set(KEYS + MEANING + (("arm_id",) if receipt else ()))
    if type(row) is not dict or row.keys() != fields:
        raise ValueError("unexpected row fields")
    role = row["role"]
    if type(role) is not str or role not in ROLES:
        raise ValueError("role must be TRAIN or TEST")
    key = (_identifier(row["fold_id"], "fold ID"), role,
           _identifier(row["row_id"], "row ID"))
    value = tuple(
        None if receipt and row[field] is None else _identifier(row[field], field)
        for field in MEANING
    )
    return key, value


def _label(arm, key):
    return {"arm_id": arm, **dict(zip(KEYS, key))}


def audit(plan_raw, receipt_raw, expected_plan_sha256, expected_receipt_sha256):
    plan = _load(plan_raw, expected_plan_sha256, {"arms", "rows"}, "planned parity")
    receipt = _load(receipt_raw, expected_receipt_sha256, {"rows"}, "observed parity")
    arm_list = [_identifier(a, "arm ID") for a in _list(plan["arms"], 2, 64)]
    arms = set(arm_list)
    if len(arms) != len(arm_list):
        raise ValueError("duplicate planned arm")
    expected, folds, planned_rows_by_fold = {}, {}, set()
    for row in _list(plan["rows"], 2, MAX_ROWS // len(arms)):
        key, value = _row(row, receipt=False)
        fold, role, row_id = key
        if (fold, row_id) in planned_rows_by_fold:
            raise ValueError("row occurs more than once in a planned fold")
        planned_rows_by_fold.add((fold, row_id))
        expected[key] = value
        folds.setdefault(fold, set()).add(role)
    if any(roles != ROLES for roles in folds.values()):
        raise ValueError("every planned fold requires TRAIN and TEST")

    seen, actual_rows_by_fold, extra, unknown, mismatched = set(), set(), [], [], []
    for row in _list(receipt["rows"], 0, MAX_ROWS):
        key, value = _row(row, receipt=True)
        arm = _identifier(row["arm_id"], "arm ID")
        fold, _, row_id = key
        if (arm, fold, row_id) in actual_rows_by_fold:
            raise ValueError("row occurs more than once in an actual arm-fold")
        actual_rows_by_fold.add((arm, fold, row_id))
        seen.add((arm, key))
        if arm not in arms or key not in expected:
            extra.append(_label(arm, key))
            continue
        for field, want, got in zip(MEANING, expected[key], value):
            evidence = {**_label(arm, key), "field": field, "expected": want}
            if got is None:
                unknown.append(evidence)
            elif got != want:
                mismatched.append({**evidence, "observed": got})
    missing = [_label(arm, key) for arm in sorted(arms) for key in sorted(expected)
               if (arm, key) not in seen]
    def ordered(rows):
        return sorted(rows, key=lambda row: tuple(row.get(k, "") for k in ("arm_id", *KEYS, "field")))

    return {
        "scope": "DECLARED_ROW_OWNER_EXPOSURE_PARITY_NOT_PHYSICAL_ATTESTATION",
        "plan_sha256": expected_plan_sha256,
        "receipt_sha256": expected_receipt_sha256,
        "required_arm_rows": len(arms) * len(expected),
        "missing_arm_rows": missing,
        "extra_arm_rows": ordered(extra),
        "unresolved_fields": ordered(unknown),
        "contradicted_fields": ordered(mismatched),
        "status": ("CONTRADICTED" if extra or mismatched else
                   "HOLD_INCOMPLETE" if unknown or missing else "MATCH"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-receipt-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(read_bounded(args.plan), read_bounded(args.receipt),
                       args.expected_plan_sha256, args.expected_receipt_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"fold row parity unavailable: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(result["status"] != "MATCH")


if __name__ == "__main__":
    raise SystemExit(main())
