#!/usr/bin/env python3
"""Check whether calibrated voltage apertures map unambiguously to a frozen grid.

Plan: {"branches": {branch_id: [increasing voltage edges]}, "rows": {row_id: branch_id}}.
Receipt: {"rows": [[row_id, voltage_lower, voltage_upper], ...]}.
A missing row or a pair of null limits is MISSING. Inputs are volts, encoded
as exact decimals/rationals or integers; supplied intervals are closed. Cells
are disjoint: left closed, right open, except the last includes the final edge.
An interior boundary point therefore belongs only to the cell on its right.

Only CERTIFIED rows may count as occupying an individual cell. AMBIGUOUS
means more than one cell is possible or that some of the interval is outside
the grid. OUTSIDE means none of the interval intersects the grid. A row may
increase diagnostic possible counts in several cells, but those counts must
not be added as independent evidence. This function checks supplied ranges,
not calibration validity, physical identity, interpolation, or event timing.
"""
import argparse
from bisect import bisect_right
import json
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _id, _keys, _num, _pinned
else:
    from evaluate_curve_population_contrast import _id, _keys, _num, _pinned

MAX_BRANCHES = 64
MAX_CELLS = 4096
MAX_ROWS = 4096
MAX_MEMBERSHIPS = 262_144
STATUSES = ("CERTIFIED", "AMBIGUOUS", "OUTSIDE", "MISSING")
SCOPE = "SUPPLIED_CLOSED_VOLTAGE_APERTURES_ON_FROZEN_DISJOINT_CELLS"


def audit(plan, measured):
    _keys(plan, ("branches", "rows"))
    _keys(measured, ("rows",))
    branches = plan["branches"]
    if type(branches) is not dict or not 1 <= len(branches) <= MAX_BRANCHES:
        raise ValueError("expected a nonempty bounded branch map")
    grids = {}
    ncells = 0
    for branch, edges in branches.items():
        _id(branch)
        if type(edges) is not list or not 2 <= len(edges) <= MAX_CELLS + 1:
            raise ValueError("expected at least two bounded grid edges")
        ncells += len(edges) - 1
        if ncells > MAX_CELLS:
            raise ValueError("aggregate grid cell limit exceeded")
        vals = [_num(edge) for edge in edges]
        if any(a >= b for a, b in zip(vals, vals[1:])):
            raise ValueError("grid edges must strictly increase")
        grids[branch] = vals

    roster = plan["rows"]
    if type(roster) is not dict or not 1 <= len(roster) <= MAX_ROWS:
        raise ValueError("expected a nonempty bounded row roster")
    for row_id, branch_id in roster.items():
        _id(row_id)
        if _id(branch_id) not in grids:
            raise ValueError("row points to an unknown branch")

    intervals = {}
    raw = measured["rows"]
    if type(raw) is not list or len(raw) > len(roster):
        raise ValueError("invalid aperture receipt rows")
    for row in raw:
        if type(row) is not list or len(row) != 3:
            raise ValueError("expected [row_id, lower_voltage, upper_voltage]")
        name, lo, hi = row
        if _id(name) not in roster or name in intervals:
            raise ValueError("unrostered or repeated row")
        if lo is None or hi is None:
            if lo is not None or hi is not None:
                raise ValueError("partly missing aperture")
            intervals[name] = None
        else:
            lo, hi = _num(lo), _num(hi)
            if lo > hi:
                raise ValueError("reversed aperture")
            intervals[name] = lo, hi

    by_branch = {
        branch: [
            {"left_v": str(lo), "right_v": str(hi),
             "right_closed": i == len(edges) - 2,
             "certified_count": 0, "possible_count": 0}
            for i, (lo, hi) in enumerate(zip(edges, edges[1:]))
        ]
        for branch, edges in sorted(grids.items())
    }
    rows = {}
    counts = dict.fromkeys(STATUSES, 0)
    memberships = 0
    for row_id, branch in sorted(roster.items()):
        aperture = intervals.get(row_id)
        possible = []
        possibly_outside = None
        if aperture is None:
            status = "MISSING"
        else:
            lo, hi = aperture
            edges = grids[branch]
            possibly_outside = lo < edges[0] or hi > edges[-1]
            if hi < edges[0] or lo > edges[-1]:
                status = "OUTSIDE"
            else:
                # The cell index is monotonically nondecreasing in voltage.
                # Taking the closed interval's extrema therefore finds every
                # possible cell. Clamp the final included endpoint separately.
                last = len(edges) - 2
                start = min(last, bisect_right(edges, max(lo, edges[0])) - 1)
                end = min(last, bisect_right(edges, min(hi, edges[-1])) - 1)
                memberships += end - start + 1
                if memberships > MAX_MEMBERSHIPS:
                    raise ValueError("possible cell membership limit exceeded")
                possible = list(range(start, end + 1))
                status = "CERTIFIED" if start == end and not possibly_outside else "AMBIGUOUS"
                if status == "CERTIFIED":
                    by_branch[branch][start]["certified_count"] += 1
                for i in possible:
                    by_branch[branch][i]["possible_count"] += 1
        counts[status] += 1
        rows[row_id] = {
            "branch": branch,
            "status": status,
            "aperture_v": list(map(str, aperture)) if aperture is not None else None,
            "possible_cells": possible,
            "possibly_outside": possibly_outside,
        }
    return {"scope": SCOPE, "status": "PASS" if counts["CERTIFIED"] == len(roster) else "HOLD",
            "planned_rows": len(roster), "counts": counts, "rows": rows,
            "branches": by_branch}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "measured"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(_pinned(args.plan, args.expected_plan_sha256),
                       _pinned(args.measured, args.expected_measured_sha256))
        result.update(plan_sha256=args.expected_plan_sha256,
                      measured_sha256=args.expected_measured_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
