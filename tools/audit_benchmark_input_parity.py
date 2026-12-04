#!/usr/bin/env python3
"""Audit a frozen common-input contract before model-specific transformations.

Collect the observed digests at each arm's actual loader boundary. They cover the
input observations (including ordering and missingness), feature definitions
(including units and as-of rules), and target/mask semantics. Per-arm
implementation digests are retained without requiring identical implementations.
A PASS reconciles receipts, not proof that the collectors saw all model inputs.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_trace_split_digests import read_bounded
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_trace_split_digests import read_bounded
    from audit_paired_current_dwell import unique_fields

IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
HEX = re.compile(r"[0-9a-f]{64}")
DIGESTS = ("observation_sha256", "feature_contract_sha256", "target_contract_sha256")
COMMON = {"fit_id", "budget", *DIGESTS}
MAX_PAIRS = 10_000
MAX_ROWS = 2**31 - 1


def fields(obj, expected):
    if type(obj) is not dict or obj.keys() != expected:
        raise ValueError("unexpected parity manifest fields")


def token(value, fmt):
    if type(value) is not str or not fmt.fullmatch(value):
        raise ValueError("invalid logical ID or lowercase SHA-256")
    return value


def entries(value, low=1, high=MAX_PAIRS):
    if type(value) is not list or not low <= len(value) <= high:
        raise ValueError("invalid parity array size")
    return value


def common(row):
    ident = token(row["fit_id"], IDENT)
    data = {field: token(row[field], HEX) for field in DIGESTS}
    budget = row["budget"]
    fields(budget, {"training_rows", "held_rows"})
    if any(type(v) is not int or not 1 <= v <= MAX_ROWS for v in budget.values()):
        raise ValueError("invalid common-input row budget")
    return ident, {**data, "budget": dict(budget)}


def audit(plan, receipt):
    fields(plan, {"arms", "fits"})
    fields(receipt, {"fits"})
    arm_list = entries(plan["arms"], 2, 64)
    arms = {token(x, IDENT) for x in arm_list}
    if len(arms) != len(arm_list):
        raise ValueError("duplicate model arm")
    expected = {}
    for row in entries(plan["fits"]):
        fields(row, COMMON)
        fit, data = common(row)
        if fit in expected:
            raise ValueError("duplicate planned fit")
        expected[fit] = data
    if len(arms) * len(expected) > MAX_PAIRS:
        raise ValueError("planned arm-fit budget exceeded")

    seen, mismatches, extra, implementations = set(), [], [], []
    for row in entries(receipt["fits"], 0):
        fields(row, COMMON | {"arm", "implementation_sha256"})
        fit, data = common(row)
        arm = token(row["arm"], IDENT)
        impl = token(row["implementation_sha256"], HEX)
        key = (arm, fit)
        if key in seen:
            raise ValueError("duplicate actual arm-fit")
        seen.add(key)
        label = {"arm": arm, "fit_id": fit}
        if arm not in arms or fit not in expected:
            extra.append(label)
            continue
        implementations.append({**label, "implementation_sha256": impl})
        bad = [name for name in DIGESTS if data[name] != expected[fit][name]]
        bad += [name for name in ("training_rows", "held_rows")
                if data["budget"][name] != expected[fit]["budget"][name]]
        if bad:
            mismatches.append({**label, "fields": bad})
    missing = [{"arm": arm, "fit_id": fit} for arm in sorted(arms) for fit in sorted(expected)
               if (arm, fit) not in seen]
    order = lambda row: (row["arm"], row["fit_id"])
    return {"status": "HOLD" if missing or extra or mismatches else "PASS",
            "scope": "RECONCILE_DECLARED_COMMON_INPUT_BOUNDARY_NOT_TRAINING_ATTESTATION",
            "planned_arm_fits": len(arms) * len(expected), "actual_arm_fits": len(seen),
            "missing": missing, "extra": sorted(extra, key=order),
            "mismatches": sorted(mismatches, key=order),
            "implementation_digests": sorted(implementations, key=order)}


def pinned(path, expected):
    raw = read_bounded(path)
    if sha256(raw).hexdigest() != token(expected, HEX):
        raise ValueError("external SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-receipt-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = {**audit(pinned(args.plan, args.expected_plan_sha256),
                          pinned(args.receipt, args.expected_receipt_sha256)),
                  "plan_sha256": args.expected_plan_sha256, "receipt_sha256": args.expected_receipt_sha256}
    except (OSError, ValueError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
