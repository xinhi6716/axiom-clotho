#!/usr/bin/env python3
"""Bound a macro-device paired MAE margin under declared prediction uncertainty.

Truth is fixed; model A and B may each move within its own radius on each
anchor. The resulting box may be conservative for correlated layout effects.
An invariant point estimate or tolerable numeric error need not preserve the
ranking. Incomplete locked rosters never produce a margin.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import exact, fields, items, pinned, query_number
    from .audit_benchmark_input_parity import IDENT, token
else:
    from predict_curve_from_saved_ridge import exact, fields, items, pinned, query_number
    from audit_benchmark_input_parity import IDENT, token

MAX_ANCHORS = 10_000


def audit(plan, receipt):
    def key(row):
        return tuple(token(row[k], IDENT) for k in ("owner", "anchor"))

    fields(plan, {"anchors"})
    fields(receipt, {"anchors"})
    locks, actual = {}, {}
    for row in items(plan["anchors"], 1, MAX_ANCHORS):
        fields(row, {"owner", "anchor", "radius_a", "radius_b"})
        k = key(row)
        if k in locks:
            raise ValueError("duplicate planned anchor")
        radii = query_number(row["radius_a"]), query_number(row["radius_b"])
        if min(radii) < 0:
            raise ValueError("prediction radii must be nonnegative")
        locks[k] = radii
    for row in items(receipt["anchors"], 0, MAX_ANCHORS):
        fields(row, {"owner", "anchor", "actual", "a", "b"})
        k = key(row)
        if k in actual:
            raise ValueError("duplicate observed anchor")
        actual[k] = tuple(None if row[c] is None else query_number(row[c])
                          for c in ("actual", "a", "b"))

    missing = sorted(locks.keys() - actual.keys())
    extra = sorted(actual.keys() - locks.keys())
    unknown = sorted(k for k in locks.keys() & actual.keys() if None in actual[k])
    result = {"scope": "FIXED_TRUTH_INDEPENDENT_DECLARED_PREDICTION_PERTURBATION_BOX",
              "anchor_count": len(locks), "missing": missing, "unexpected": extra,
              "unknown": unknown, "mae_a_minus_b": None, "nominal": None}
    if missing or extra or unknown:
        return {**result, "status": "HOLD_INCOMPLETE_OR_MISMATCHED_ROSTER"}

    owners = {}
    for k, (ra, rb) in locks.items():
        y, a, b = actual[k]
        da, db = exact(abs(a - y)), exact(abs(b - y))
        la, lb = max(0, exact(da - ra)), max(0, exact(db - rb))
        ua, ub = exact(da + ra), exact(db + rb)
        lo, hi, d = exact(la - ub), exact(ua - lb), exact(da - db)
        x, z, n, ct = owners.get(k[0], (Fraction(0), Fraction(0), Fraction(0), 0))
        owners[k[0]] = exact(x + lo), exact(z + hi), exact(n + d), ct + 1

    def macro(index):
        acc = Fraction(0)
        for row in owners.values():
            acc = exact(acc + exact(row[index] / row[3]))
        return exact(acc / len(owners))

    lo, hi, d = (macro(i) for i in range(3))
    status = ("A_STRICTLY_BETTER_THROUGHOUT_BOX" if hi < 0 else
              "B_STRICTLY_BETTER_THROUGHOUT_BOX" if lo > 0 else
              "NO_STRICT_ORDER_CERTIFIED")
    return {**result, "status": status, "mae_a_minus_b": [str(lo), str(hi)],
            "nominal": str(d), "owner_count": len(owners)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt"):
        p.add_argument(name, type=Path)
        p.add_argument(f"--expected-{name}-sha256", required=True)
    a = p.parse_args()
    try:
        result = audit(pinned(a.plan, a.expected_plan_sha256), pinned(a.receipt, a.expected_receipt_sha256))
    except (ValueError, ArithmeticError, OSError, RecursionError) as exc:
        p.exit(2, f"paired tolerance audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["mae_a_minus_b"] is None)


if __name__ == "__main__":
    raise SystemExit(main())
