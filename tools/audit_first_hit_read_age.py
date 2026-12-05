#!/usr/bin/env python3
"""Check whether an endpoint aperture lies in a calibrated age-after-event window.

Applies to an independently declared first-hit bracket and read aperture on
one unit scale, not to the mere absence of a detected event. The signed clock
correction is read minus hit. Shared same-route constant offsets cancel.
Explicit disjoint correction modes remain disjoint in the age support.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .audit_joint_route_difference import interval
    from .audit_shared_epoch_route_residuals import normalize, serial
    from .predict_curve_from_saved_ridge import exact, fields, items, pinned
else:
    from audit_joint_route_difference import interval
    from audit_shared_epoch_route_residuals import normalize, serial
    from predict_curve_from_saved_ridge import exact, fields, items, pinned


def audit(plan):
    fields(plan, {"hit", "aperture", "valid_age", "clock", "read_minus_hit_clock"})
    target = interval(plan["valid_age"])
    if target[0] < 0:
        raise ValueError("valid post-hit age must be nonnegative")
    h = None if plan["hit"] is None else interval(plan["hit"])
    r = None if plan["aperture"] is None else interval(plan["aperture"])
    mode, claimed = plan["clock"], plan["read_minus_hit_clock"]
    if mode == "SHARED_CONSTANT_SAME_ROUTE":
        if claimed is not None:
            raise ValueError("shared same-route constant already cancels")
        shifts = [interval([0, 0])]
    elif mode == "DECLARED_DIFFERENTIAL_SUPPORT":
        shifts = list(map(interval, items(claimed, 1, 16)))
    elif mode == "UNKNOWN":
        if claimed is not None:
            raise ValueError("unknown clock cannot also supply a correction")
        shifts = None
    else:
        raise ValueError("unrecognized clock mode")
    out = {"scope": "DECLARED_POST_HIT_APERTURE_AGE_NOT_DETECTION_ATTESTATION",
           "valid_age": list(map(str, target)), "age_support": None}
    missing = [x for x,v in (("FIRST_HIT_BRACKET",h),("READ_APERTURE",r),("CLOCK_RELATION",shifts)) if v is None]
    if missing:
        return {**out, "status": "HOLD_MISSING_EVIDENCE", "missing": missing}
    base_l, base_h = exact(r[0] - h[1]), exact(r[1] - h[0])
    support = normalize((exact(base_l + a), exact(base_h + b)) for a,b in shifts)
    good_lo, good_hi = target
    inside = all(good_lo <= a <= b <= good_hi for a,b in support)
    possible = any(max(a, good_lo) <= min(b, good_hi) for a,b in support)
    return {**out, "status": ("ALL_AGES_ADMITTED" if inside else
                              "SOME_AGES_ADMITTED" if possible else "NO_AGE_ADMITTED"),
            "possibly_pre_hit": any(a < 0 for a,b in support), "age_support": serial(support)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    a = p.parse_args()
    try:
        out = audit(pinned(a.plan, a.expected_plan_sha256))
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        p.exit(2, f"read age audit unavailable: {exc}\n")
    print(json.dumps(out, sort_keys=True))
    return int(out["status"] != "ALL_AGES_ADMITTED")


if __name__ == "__main__":
    raise SystemExit(main())
