#!/usr/bin/env python3
"""Project a fit-only affine trigger clock onto independently held timing gates.

Each mode has its own t = intercept + slope * tag, positive bounded slope,
and independently bounded reference markers. A held pass requires containment
of the entire fit-compatible interval, not merely an overlapping solution.
This deterministic calculation does not establish a timebase or fit physical data.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number


def interval(value):
    lo, hi = map(query_number, items(value, 2, 2))
    if lo > hi:
        raise ValueError("inverted timing interval")
    return lo, hi


def markers(rows, bound, ids, tags, minimum):
    result = []
    for row in items(rows, minimum, 32):
        fields(row, {"id", "tag", bound})
        key, tag = row["id"], query_number(row["tag"])
        if not match(key, IDENT) or key in ids or tag in tags:
            raise ValueError("duplicate trigger ID/tag within timing mode or invalid ID")
        ids.add(key)
        tags.add(tag)
        result.append((key, tag, *interval(row[bound])))
    return sorted(result)


def fit_vertices(fit, slope_lo, slope_hi):
    """Fit support from pair inequalities and breakpoints of both envelopes."""
    for _, x, lo, _ in fit:
        for _, y, _, hi in fit:
            delta = x - y
            if delta > 0:
                slope_lo = max(slope_lo, exact((lo - hi) / delta))
            elif delta < 0:
                slope_hi = min(slope_hi, exact((lo - hi) / delta))
            elif lo > hi:
                return []
    if slope_lo > slope_hi:
        return []
    knots = {slope_lo, slope_hi}
    for i, (_, x, lo, hi) in enumerate(fit):
        for _, y, low, high in fit[:i]:
            for a, b in ((lo, low), (hi, high)):
                k = exact((a - b) / (x - y))
                if slope_lo < k < slope_hi:
                    knots.add(k)
    # Between any consecutive knots the lower and upper intercept envelopes
    # are affine, so a held linear projection needs only their endpoints.
    return [(k, max(exact(lo - k * x) for _, x, lo, _ in fit),
                min(exact(hi - k * x) for _, x, _, hi in fit)) for k in sorted(knots)]


def audit(plan):
    fields(plan, {"modes"})
    modes = {}
    for row in items(plan["modes"], 1, 16):
        fields(row, {"mode", "slope", "fit", "held"})
        mode = row["mode"]
        if not match(mode, IDENT) or mode in modes:
            raise ValueError("duplicate or invalid timing mode")
        lo, hi = interval(row["slope"])
        if lo <= 0:
            raise ValueError("clock slope bounds must be strictly positive")
        ids, tags = set(), set()
        fit = markers(row["fit"], "reference", ids, tags, 2)
        held = markers(row["held"], "target", ids, tags, 1)
        vertices = fit_vertices(fit, lo, hi)
        reports = []
        for marker, tag, target_lo, target_hi in held:
            output = {"id": marker, "tag": str(tag), "target": [str(target_lo), str(target_hi)],
                      "predicted": None, "min_clock": None, "max_clock": None,
                      "status": "HOLD_INFEASIBLE_FIT"}
            if vertices:
                a, k_min, b_min = min((exact(a + k * tag), k, a) for k, a, _ in vertices)
                z, k_max, b_max = max((exact(z + k * tag), k, z) for k, _, z in vertices)
                status = ("PASS_CONTAINED" if target_lo <= a <= z <= target_hi else
                          "FAIL_DISJOINT" if z < target_lo or a > target_hi else
                          "HOLD_PARTIAL_OVERLAP")
                output.update(predicted=[str(a), str(z)], status=status,
                              min_clock={"slope": str(k_min), "intercept": str(b_min)},
                              max_clock={"slope": str(k_max), "intercept": str(b_max)})
            reports.append(output)
        modes[mode] = {"mode": mode, "fit_marker_ids": [r[0] for r in fit],
                       "fit_slope": [str(vertices[0][0]), str(vertices[-1][0])] if vertices else None,
                       "held": reports}
    return {"scope": "FIT_ONLY_AFFINE_CLOCK_HELD_CONTAINMENT",
            "status": "PASS" if all(h["status"] == "PASS_CONTAINED" for m in modes.values()
                                    for h in m["held"]) else "HOLD",
            "modes": [modes[k] for k in sorted(modes)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    args = p.parse_args()
    try:
        report = audit(pinned(args.plan, args.expected_plan_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        p.exit(2, f"held trigger affine clock unavailable: {exc}\n")
    print(json.dumps({**report, "plan_sha256": args.expected_plan_sha256}, sort_keys=True))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
