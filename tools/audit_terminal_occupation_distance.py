#!/usr/bin/env python3
"""Compare declared voltage–time occupations under a Lipschitz hazard model.

Each input segment explicitly declares a piecewise-constant terminal voltage
(volts) and duration (seconds); point samples are not durations. A numerical
bound is conditional on a controlled, at-risk terminal path at the same
reference plane and on the stated hazard regularity, not instrument or model
attestation. Never use an observed post-switch compliance path as the
counterfactual at-risk exposure.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number


def audit(plan):
    fields(plan, {"horizon_s", "lipschitz_per_s_per_v", "reference_plane", "a", "b"})
    horizon, cap = map(query_number, (plan["horizon_s"], plan["lipschitz_per_s_per_v"]))
    if horizon <= 0 or cap < 0 or not match(plan["reference_plane"], IDENT):
        raise ValueError("expected a positive horizon, nonnegative cap and named reference plane")

    def arm(obj):
        if obj is None:
            return None, "MISSING_TRACE"
        fields(obj, {"path", "segments"})
        mode = obj["path"]
        if mode not in ("AT_RISK_CONTROLLED", "DOWNSTREAM_FEEDBACK", "UNRESOLVED"):
            raise ValueError("unsupported declared path")
        mass = defaultdict(Fraction)
        incomplete = obj["segments"] is None
        for segment in ([] if incomplete else items(obj["segments"], 0, 2048)):
            fields(segment, {"voltage_v", "duration_s"})
            v, t = (None if segment[k] is None else query_number(segment[k])
                    for k in ("voltage_v", "duration_s"))
            if t is not None and t <= 0:
                raise ValueError("each known segment duration must be positive")
            if v is None or t is None:
                incomplete = True
            else:
                mass[v] = exact(mass[v] + t)
        if mode == "DOWNSTREAM_FEEDBACK":
            return None, mode
        if mode == "UNRESOLVED":
            return None, "UNVERIFIED_AT_RISK_PATH"
        if incomplete or not mass:
            return None, "MISSING_VOLTAGE_OR_DURATION"
        total = Fraction(0)
        for cell in mass.values():
            total = exact(total + cell)
        if total != horizon:
            return None, "HORIZON_MISMATCH"
        return mass, None

    a, reason_a = arm(plan["a"])
    b, reason_b = arm(plan["b"])
    reasons = {name: reason for name, reason in (("a", reason_a), ("b", reason_b)) if reason}
    output = {"status": "HOLD" if reasons else "COMPARABLE",
              "scope": "DECLARED_PIECEWISE_CONSTANT_AT_RISK_EXPOSURE_NOT_ATTESTATION",
              "reference_plane": plan["reference_plane"], "horizon_s": str(horizon),
              "lipschitz_per_s_per_v": str(cap), "hold_reasons": reasons, "w1_v": None,
              "unnormalized_w1_v_s": None, "integrated_hazard_difference_bound": None,
              "first_hit_risk_difference_bound": None}
    if reasons:
        return output

    cumulative = area = Fraction(0)
    points = sorted(a.keys() | b.keys())
    for left, right in zip(points, points[1:]):
        cumulative = exact(cumulative + a[left] - b[left])
        area = exact(area + exact(abs(cumulative) * exact(right - left)))
    bound = exact(cap * area)
    return {**output, "w1_v": str(exact(area / horizon)), "unnormalized_w1_v_s": str(area),
            "integrated_hazard_difference_bound": str(bound),
            "first_hit_risk_difference_bound": str(min(1, bound))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    args = parser.parse_args()
    try:
        result = audit(pinned(args.plan, args.expected_plan_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"terminal occupation audit unavailable: {exc}\n")
    print(json.dumps({**result, "plan_sha256": args.expected_plan_sha256}, sort_keys=True))
    return int(result["status"] != "COMPARABLE")


if __name__ == "__main__":
    raise SystemExit(main())
