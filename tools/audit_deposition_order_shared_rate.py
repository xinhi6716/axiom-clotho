#!/usr/bin/env python3
"""Bound A minus B thickness in a declared constant-rate deposition model.

Thickness is rate × max(0, recipe_time - shutter_lag), not a measurement.
Shared mode assumes the same rate AND lag, not just the same time unit or
a similar-looking recipe. Independent-box mode is a Cartesian outer model
and does not claim statistical independence. Times are seconds and rates
are nm/s; independently established calibration and model fit remain external.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .audit_benchmark_input_parity import IDENT, token
    from .audit_joint_route_difference import interval
    from .predict_curve_from_saved_ridge import exact, fields, pinned, query_number
else:
    from audit_benchmark_input_parity import IDENT, token
    from audit_joint_route_difference import interval
    from predict_curve_from_saved_ridge import exact, fields, pinned, query_number


def _read_arm(row):
    fields(row, {"time_s", "calibration_scope", "rate_nm_per_s", "lag_s"})
    time = query_number(row["time_s"])
    scope = None if row["calibration_scope"] is None else token(row["calibration_scope"], IDENT)
    rate = None if row["rate_nm_per_s"] is None else interval(row["rate_nm_per_s"])
    lag = None if row["lag_s"] is None else interval(row["lag_s"])
    if time < 0 or (rate is not None and rate[0] <= 0) or (lag is not None and lag[0] < 0):
        raise ValueError("nonnegative time/lag and strictly positive rates required")
    return time, scope, rate, lag


def _thickness(time, rate, lag):
    return exact(rate * max(0, exact(time - lag)))


def _row(a, b, ra, rb, da, db):
    x, y = _thickness(a, ra, da), _thickness(b, rb, db)
    return (exact(x - y), ra, rb, da, db, x, y)


def _witness(row):
    return {key: str(value) for key, value in zip(
        ("a_minus_b_nm", "rate_a_nm_per_s", "rate_b_nm_per_s", "lag_a_s", "lag_b_s",
         "thickness_a_nm", "thickness_b_nm"), row)}


def audit(plan):
    fields(plan, {"mode", "a", "b"})
    mode = plan["mode"]
    if mode not in ("SHARED_RATE_AND_LAG", "INDEPENDENT_OUTER_BOX", "UNKNOWN"):
        raise ValueError("unsupported dependence mode")
    a, sa, ar, ad = _read_arm(plan["a"])
    b, sb, br, bd = _read_arm(plan["b"])
    out = {"scope": "DECLARED_DEPOSITION_MODEL_A_MINUS_B_NOT_MEASUREMENT",
           "mode": mode, "difference_nm": None, "min_witness": None, "max_witness": None}
    if mode == "UNKNOWN" or None in (sa, sb, ar, ad, br, bd):
        return {**out, "status": "HOLD_UNRESOLVED_CALIBRATION_OR_DEPENDENCE"}
    if mode == "SHARED_RATE_AND_LAG":
        if sa != sb:
            return {**out, "status": "HOLD_SHARED_CALIBRATION_SCOPE_MISMATCH"}
        rl, rh = max(ar[0], br[0]), min(ar[1], br[1])
        dl, dh = max(ad[0], bd[0]), min(ad[1], bd[1])
        if rl > rh or dl > dh:
            return {**out, "status": "HOLD_EMPTY_SHARED_CALIBRATION"}
        # For a fixed rate the contrast is piecewise affine in shared lag;
        # for fixed lag it is linear in the rate. All extrema are attained.
        knots = {dl, dh} | {x for x in (a, b) if dl <= x <= dh}
        candidates = [_row(a, b, r, r, d, d) for r in (rl, rh) for d in knots]
    else:
        # Each separate model increases with rate and decreases with lag.
        candidates = [_row(a, b, ar[0], br[1], ad[1], bd[0]),
                      _row(a, b, ar[1], br[0], ad[0], bd[1])]
    lower, upper = min(candidates), max(candidates)
    direction = ("A_STRICTLY_THICKER" if lower[0] > 0 else
                 "B_STRICTLY_THICKER" if upper[0] < 0 else
                 "ALWAYS_EQUAL" if lower[0] == upper[0] == 0 else
                 "NO_STRICT_ORDER")
    return {**out, "status": "BOUNDED_UNDER_DECLARED_MODEL", "direction": direction,
            "difference_nm": [str(lower[0]), str(upper[0])],
            "min_witness": _witness(lower), "max_witness": _witness(upper)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    args = parser.parse_args()
    try:
        report = audit(pinned(args.plan, args.expected_plan_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"deposition order unavailable: {exc}\n")
    print(json.dumps({**report, "plan_sha256": args.expected_plan_sha256}, sort_keys=True))
    return int(report["difference_nm"] is None)


if __name__ == "__main__":
    raise SystemExit(main())
