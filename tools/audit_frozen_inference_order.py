#!/usr/bin/env python3
"""Check relative slot order within each group of a pinned inference roster.

Use the same inputs as audit_prediction_only_roster. The order of each group's
row_ids must be canonical and frozen before held outcomes. Receipt batches must
record row_ids in actual model-call input order. Whole groups may be interleaved
or reordered, but cannot be split. Order-sensitive features such as a group's
last valid value can change even without a membership change. This verifies
declared order only, not numeric invariance, origin time, or execution.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

if __package__:
    from .audit_prediction_only_roster import audit as audit_membership, pinned
else:
    from audit_prediction_only_roster import audit as audit_membership, pinned


def audit(plan, receipt, roster_sha256):
    membership = audit_membership(plan, receipt, roster_sha256)
    expected = {group["group_id"]: group["row_ids"] for group in plan["groups"]}
    owner = {row: group for group, rows in expected.items() for row in rows}
    observed = defaultdict(dict)
    for batch in receipt["batches"]:
        for pos, row in enumerate(batch["row_ids"], start=1):
            if row in owner:
                observed[owner[row]].setdefault(batch["batch_id"], []).append((pos, row))

    uncheckable = []
    mismatches = []
    for group, rows in sorted(expected.items()):
        calls = observed[group]
        if len(calls) != 1:
            uncheckable.append(group)
            continue
        batch_id, recorded = next(iter(calls.items()))
        if len(rows) != len(recorded) or set(rows) != {row for _, row in recorded}:
            uncheckable.append(group)
            continue
        for slot, (target, (pos, actual)) in enumerate(zip(rows, recorded), start=1):
            if target != actual:
                mismatches.append({
                    "group_id": group,
                    "batch_id": batch_id,
                    "first_mismatch_group_slot_1based": slot,
                    "actual_call_row_1based": pos,
                    "expected_row_id": target,
                    "actual_row_id": actual,
                })
                break
    return {
        "scope": "DECLARED_RELATIVE_WITHIN_GROUP_INFERENCE_ORDER_NOT_NUMERIC_ATTESTATION",
        "status": "MATCH" if membership["status"] == "COMPLETE" and not mismatches else "HOLD",
        "membership": membership,
        "order_mismatches": mismatches,
        "order_uncheckable_group_ids": uncheckable,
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
        parser.exit(2, f"inference order audit unavailable: {exc}\n")
    print(json.dumps({**result, "receipt_sha256": args.expected_receipt_sha256}, sort_keys=True))
    return int(result["status"] != "MATCH")


if __name__ == "__main__":
    raise SystemExit(main())
