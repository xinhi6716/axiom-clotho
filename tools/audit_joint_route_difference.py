#!/usr/bin/env python3
"""Audit the sharp B-minus-A correction span under one shared constant epoch.

Both routes have their own additive residual, bounded independently by closed
intervals. These are declared constraints, not evidence that the timing model
holds, that residuals are statistically independent, or that every point in
an outer calibration box is physically possible. Inputs use one common time
unit and epoch; they do not represent alternative wiring or drift modes.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import exact, fields, items, pinned, query_number
else:
    from predict_curve_from_saved_ridge import exact, fields, items, pinned, query_number


def interval(raw):
    lo, hi = map(query_number, items(raw, 2, 2))
    if lo > hi:
        raise ValueError("inverted closed interval")
    return lo, hi


def audit(plan):
    fields(plan, {"epoch", "route_a", "route_b"})
    lo, hi = interval(plan["epoch"])
    routes = []
    for key in ("route_a", "route_b"):
        route = plan[key]
        fields(route, {"residual", "total"})
        dl, dh = interval(route["residual"])
        cl, ch = interval(route["total"])
        lo = max(lo, exact(cl - dh))
        hi = min(hi, exact(ch - dl))
        routes.append((dl, dh, cl, ch))
    out = {"scope": "DECLARED_TWO_ROUTE_CONSTANT_EPOCH_B_MINUS_A",
           "status": "HOLD_INFEASIBLE_DECLARED_CONSTRAINTS", "feasible_epoch": None,
           "difference": None, "min_witness": None, "max_witness": None}
    if lo > hi:
        return out

    knots = {lo, hi}
    for dl, dh, cl, ch in routes:
        knots.update(k for k in (exact(cl - dl), exact(ch - dh)) if lo < k < hi)

    def bounds(epoch, route):
        dl, dh, cl, ch = route
        return max(cl, exact(epoch + dl)), min(ch, exact(epoch + dh))

    low, high = [], []
    # Between successive knots both route envelopes are affine; hence the
    # difference extrema occur at knots. The feasible joint polytope is
    # convex, so its linear projection includes every value in this interval.
    for epoch in sorted(knots):
        al, ah = bounds(epoch, routes[0])
        bl, bh = bounds(epoch, routes[1])
        low.append((exact(bl - ah), epoch, ah, bl))
        high.append((exact(bh - al), epoch, al, bh))
    minimum, maximum = min(low), max(high)

    def witness(row):
        _, epoch, a, b = row
        return {"epoch": str(epoch), "total_a": str(a), "total_b": str(b),
                "residual_a": str(exact(a - epoch)), "residual_b": str(exact(b - epoch))}

    out.update(status="BOUNDED_UNDER_DECLARED_CONSTRAINTS", feasible_epoch=[str(lo), str(hi)],
               difference=[str(minimum[0]), str(maximum[0])],
               min_witness=witness(minimum), max_witness=witness(maximum))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    args = p.parse_args()
    try:
        report = audit(pinned(args.plan, args.expected_plan_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        p.exit(2, f"joint route difference unavailable: {exc}\n")
    print(json.dumps({**report, "plan_sha256": args.expected_plan_sha256}, sort_keys=True))
    return int(report["difference"] is None)


if __name__ == "__main__":
    raise SystemExit(main())
