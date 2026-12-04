#!/usr/bin/env python3
"""Audit exact aperture support without assuming a timestamp convention.

A positive, fixed aperture and one offset interval pertain to each capture.
Reference bounds, if present, must independently constrain physical aperture
start in the same units; the settled window is solely a test, never evidence
to eliminate modes. This is conditional arithmetic, not clock calibration.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number

FRACTIONS = {"START": Fraction(0), "MIDPOINT": Fraction(1, 2), "END": Fraction(1)}


def interval(value):
    lo, hi = map(query_number, items(value, 2, 2))
    if lo > hi:
        raise ValueError("invalid timing interval")
    return lo, hi


def union(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(hi, out[-1][1])
        else:
            out.append([lo, hi])
    return [[str(x) for x in bounds] for bounds in out]


def capture(row):
    fields(row, {"capture_id", "tag", "aperture", "offset", "settled", "modes", "reference_start"})
    ident = row["capture_id"]
    if not match(ident, IDENT):
        raise ValueError("invalid capture identifier")
    tag, length = map(query_number, (row["tag"], row["aperture"]))
    offset = interval(row["offset"])
    settled = interval(row["settled"])
    reference = None if row["reference_start"] is None else interval(row["reference_start"])
    modes = items(row["modes"], 1, 3)
    if (length <= 0 or any(type(m) is not str or m not in FRACTIONS for m in modes)
        or len(set(modes)) != len(modes)):
        raise ValueError("positive aperture and unique known frozen modes required")
    mode_reports, occupied = [], []
    all_contained = True
    for mode in sorted(modes):
        origin = exact(tag - FRACTIONS[mode] * length)
        lo, hi = (exact(origin + off) for off in offset)
        possible = {"mode": mode, "unconstrained_start": [str(lo), str(hi)],
                    "status": "EXCLUDED_BY_START_REFERENCE", "compatible_start": None,
                    "occupied": None, "outside_witness": None}
        if reference:
            lo, hi = max(lo, reference[0]), min(hi, reference[1])
        if lo <= hi:
            end = exact(hi + length)
            occupied.append((lo, end))
            possible.update(compatible_start=[str(lo), str(hi)], occupied=[str(lo), str(end)])
            if settled[0] <= lo and end <= settled[1]:
                possible["status"] = "CONTAINED"
            else:
                all_contained = False
                start = lo if lo < settled[0] else hi
                possible.update(status="OUTSIDE_POSSIBLE", outside_witness={
                    "offset": str(exact(start - origin)), "aperture": [str(start), str(exact(start + length))]})
        mode_reports.append(possible)
    status = ("HOLD_NO_COMPATIBLE_MODE" if not occupied else
              "PASS_ALL_COMPATIBLE" if all_contained else "HOLD_APERTURE_MAY_ESCAPE")
    return {"capture_id": ident, "status": status, "possible_aperture_union": union(occupied),
            "modes": mode_reports}


def audit(plan):
    fields(plan, {"captures"})
    output = {}
    for row in items(plan["captures"], 1, 1024):
        report = capture(row)
        ident = report["capture_id"]
        if ident in output:
            raise ValueError("duplicate capture identifier")
        output[ident] = report
    return {"scope": "FROZEN_APERTURE_MODE_UNION_NOT_PHYSICAL_CLOCK_CALIBRATION",
            "status": "PASS" if all(r["status"] == "PASS_ALL_COMPATIBLE" for r in output.values()) else "HOLD",
            "captures": [output[ident] for ident in sorted(output)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    a = parser.parse_args()
    try:
        result = audit(pinned(a.plan, a.expected_plan_sha256))
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"aperture timestamp mode audit unavailable: {exc}\n")
    print(json.dumps({**result, "plan_sha256": a.expected_plan_sha256}, sort_keys=True))
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
