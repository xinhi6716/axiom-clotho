#!/usr/bin/env python3
"""Audit as-of predictions under a declared future-suffix perturbation.

Freeze each pair's horizon, known-prefix, context, model and fitted transform,
and two distinct suffix digests before scoring. Context should include feature
schema, units, inference options, and RNG realization. Receipts are declarations:
this audit neither constructs the prefix/suffix nor attests that inference ran.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, PIN, exact, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, PIN, exact, items, match, pinned, query_number


BOUND = 4096
CONTEXT = {"horizon_tick", "prefix_sha256", "context_sha256", "model_sha256", "transform_sha256"}
PAIR = CONTEXT | {"pair_id", "suffix_a_sha256", "suffix_b_sha256", "atol"}
REPLAY = CONTEXT | {"pair_id", "side", "suffix_sha256", "prediction"}


def validate(row, keys):
    if type(row) is not dict or row.keys() != keys:
        raise ValueError("unexpected as-of prediction fields")
    if not match(row["pair_id"], IDENT):
        raise ValueError("invalid pair ID")
    tick = row["horizon_tick"]
    if type(tick) is not int or abs(tick) >= 2**63:
        raise ValueError("invalid signed horizon tick")
    for name in keys:
        if name.endswith("_sha256") and not match(row[name], PIN):
            raise ValueError("invalid digest: " + name)


def audit(plan, receipt):
    if type(plan) is not dict or plan.keys() != {"pairs"}:
        raise ValueError("expected frozen pairs")
    if type(receipt) is not dict or receipt.keys() != {"rows"}:
        raise ValueError("expected replay rows")
    pairs = {}
    for row in items(plan["pairs"], 1, BOUND):
        validate(row, PAIR)
        pair = row["pair_id"]
        if pair in pairs:
            raise ValueError("duplicate planned pair")
        tol = exact(query_number(row["atol"]))
        if tol < 0 or row["suffix_a_sha256"] == row["suffix_b_sha256"]:
            raise ValueError("expected nonnegative tolerance and distinct planned suffixes")
        pairs[pair] = row, tol
    seen = {}
    for row in items(receipt["rows"], 0, 2 * BOUND):
        validate(row, REPLAY)
        side = row["side"]
        if side not in ("a", "b"):
            raise ValueError("invalid replay side")
        key = row["pair_id"], side
        if key in seen:
            raise ValueError("duplicate replay side")
        value = row["prediction"]
        seen[key] = row, None if value is None else exact(query_number(value))

    extra = [{"pair_id": pair, "side": side} for pair, side in sorted(seen) if pair not in pairs]
    results = []
    reasons = dict.fromkeys(("INVARIANT", "DIFFERENT", "INCOMPARABLE", "MISSING"), 0)
    for pair, (row, tol) in sorted(pairs.items()):
        diff = {}
        missing = []
        values = []
        for side in ("a", "b"):
            entry = seen.get((pair, side))
            if entry is None:
                missing.append(side)
                continue
            replay, pred = entry
            fields = [k for k in sorted(CONTEXT) if replay[k] != row[k]]
            if replay["suffix_sha256"] != row[f"suffix_{side}_sha256"]:
                fields.append("suffix_sha256")
            if fields:
                diff[side] = fields
            if pred is None:
                missing.append(side)
            else:
                values.append(pred)
        delta = None
        if diff:
            status = "INCOMPARABLE"
        elif missing:
            status = "MISSING"
        else:
            delta = exact(values[1] - values[0])
            status = "DIFFERENT" if abs(delta) > tol else "INVARIANT"
        reasons[status] += 1
        results.append({"pair_id": pair, "status": status, "atol": str(tol),
                        "delta_b_minus_a": None if delta is None else str(delta),
                        "missing_prediction_sides": missing, "context_mismatches": diff})
    return {"status": "PASS" if reasons["INVARIANT"] == len(pairs) and not extra else "HOLD",
            "scope": "DECLARED_MATCHED_PREFIX_SUFFIX_CONTROL_NOT_RUNTIME_ATTESTATION",
            "counts": reasons, "unplanned": extra, "pairs": results}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--receipt-sha256", required=True)
    a = p.parse_args(argv)
    try:
        result = audit(pinned(a.plan, a.plan_sha256), pinned(a.receipt, a.receipt_sha256))
    except (ValueError, OSError, ArithmeticError, RecursionError) as exc:
        p.exit(2, f"prefix replay audit unavailable: {exc}\n")
    print(json.dumps({**result, "plan_sha256": a.plan_sha256,
                      "receipt_sha256": a.receipt_sha256}, sort_keys=True))
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
