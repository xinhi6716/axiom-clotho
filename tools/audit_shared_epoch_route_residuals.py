#!/usr/bin/env python3
"""Audit a frozen common constant epoch with independent bounded route residuals.

In each shared mode, route i constrains its effective offset e_i=b+delta_i
to a union F_i of closed intervals. All marker constraints on that same route
must already be intersected in F_i. The route residual delta_i is fixed across
those markers, independent in the sense of hard Cartesian support across routes
(not statistical independence), and bounded by an independently attested
calibration interval D_i. The common constant b can additionally be restricted
by an external epoch interval. No calibration or attestation is validated here.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, exact, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, exact, items, match, pinned, query_number


def require_fields(obj, keys, context):
    if type(obj) is not dict or obj.keys() != keys:
        raise ValueError(f"{context}: unexpected fields")


def interval(values):
    lo, hi = map(query_number, items(values, 2, 2))
    if lo > hi:
        raise ValueError("reversed closed interval")
    return lo, hi


def normalize(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1] = out[-1][0], max(out[-1][1], hi)
        else:
            out.append((lo, hi))
    return out


def intersect(a, b):
    """Intersect sorted closed unions with distinct components."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo <= hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def translate(intervals, shift):
    return normalize((exact(lo + shift[0]), exact(hi + shift[1])) for lo, hi in intervals)


def serial(intervals):
    return [[str(lo), str(hi)] for lo, hi in intervals]


def audit(plan):
    require_fields(plan, {"coupling", "epoch_id", "epoch_bound", "modes", "routes"}, "plan")
    if plan["coupling"] != "SHARED_CONSTANT_EPOCH_INDEPENDENT_ROUTE_RESIDUALS":
        raise ValueError("explicit independent hard route residuals required")
    if not match(plan["epoch_id"], IDENT):
        raise ValueError("invalid epoch identifier")
    modes = items(plan["modes"], 1, 4)
    if any(not match(m, IDENT) for m in modes) or len(set(modes)) != len(modes):
        raise ValueError("unique valid mode identifiers required")
    bound = None if plan["epoch_bound"] is None else [interval(plan["epoch_bound"])]
    routes = {}
    for row in items(plan["routes"], 1, 16):
        require_fields(row, {"route_id", "residual", "mode_feasible"}, "route")
        route_id = row["route_id"]
        if not match(route_id, IDENT) or route_id in routes:
            raise ValueError("unique valid route identifiers required")
        require_fields(row["mode_feasible"], set(modes), "effective route supports")
        routes[route_id] = (
            interval(row["residual"]),
            {m: normalize(map(interval, items(row["mode_feasible"][m], 0, 16))) for m in modes},
        )

    results = {}
    for m in sorted(modes):
        common = bound
        for route_id in sorted(routes):
            (dl, du), feasible = routes[route_id]
            b_possible = translate(feasible[m], (-du, -dl))
            common = b_possible if common is None else intersect(common, b_possible)
        results[m] = {"epoch_support": serial(common)}
        if not common:
            continue
        b = common[0][0]
        projections = {}
        residual_witness = {}
        for route_id, (residual, feasible) in sorted(routes.items()):
            # These are per-route projections only, not jointly recombinable.
            projections[route_id] = serial(intersect(feasible[m], translate(common, residual)))
            e = intersect(feasible[m], translate([(b, b)], residual))[0][0]
            residual_witness[route_id] = str(exact(e - b))
        results[m].update(route_effective_offset_marginals=projections,
                          witness={"epoch_offset": str(b), "route_residuals": residual_witness})

    return {
        "scope": "DECLARED_EXACT_HARD_SUPPORT_NOT_PHYSICAL_CALIBRATION",
        "epoch_id": plan["epoch_id"],
        "status": "FEASIBLE" if any(r["epoch_support"] for r in results.values()) else
                  "HOLD_NO_JOINT_MODE",
        "modes": results,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    a = p.parse_args(argv)
    try:
        result = audit(pinned(a.plan, a.expected_plan_sha256))
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        p.exit(2, f"route residual audit unavailable: {exc}\n")
    print(json.dumps({**result, "plan_sha256": a.expected_plan_sha256}, sort_keys=True))
    return int(result["status"] != "FEASIBLE")


if __name__ == "__main__":
    raise SystemExit(main())
