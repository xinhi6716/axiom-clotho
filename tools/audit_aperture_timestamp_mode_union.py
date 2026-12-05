#!/usr/bin/env python3
"""Audit exact aperture support without assuming a timestamp convention.

A positive, fixed aperture and one offset interval pertain to each capture.
Reference bounds, if present, must independently constrain physical aperture
start in the same units; the settled window is solely a test, never evidence
to eliminate modes. Optionally, mode_coupling="SHARED_MODE" asserts that
all captures in this frozen plan use one independently justified convention;
offsets still vary independently. With SHARED_MODE, a separate declaration
offset_coupling="SHARED_CONSTANT_OFFSET" attests that every listed capture
uses the same constant residual offset in one independently justified epoch.
Only offset bounds and independent start references constrain that offset.
No resets, drift calibration, or physical verification are inferred.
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


def capture(row, coupled_offsets=None):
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
    mode_reports = []
    for mode in sorted(modes):
        origin = exact(tag - FRACTIONS[mode] * length)
        lo, hi = (exact(origin + off) for off in offset)
        possible = {"mode": mode, "unconstrained_start": [str(lo), str(hi)],
                    "status": "EXCLUDED_BY_START_REFERENCE", "compatible_start": None,
                    "occupied": None, "outside_witness": None}
        if reference:
            lo, hi = max(lo, reference[0]), min(hi, reference[1])
        if lo <= hi:
            if coupled_offsets is not None:
                joint = coupled_offsets.get(mode)
                if joint is None:
                    possible["status"] = "EXCLUDED_BY_SHARED_OFFSET"
                    mode_reports.append(possible)
                    continue
                lo, hi = (exact(origin + off) for off in joint)
            end = exact(hi + length)
            possible.update(compatible_start=[str(lo), str(hi)], occupied=[str(lo), str(end)])
            if settled[0] <= lo and end <= settled[1]:
                possible["status"] = "CONTAINED"
            else:
                start = lo if lo < settled[0] else hi
                possible.update(status="OUTSIDE_POSSIBLE", outside_witness={
                    "offset": str(exact(start - origin)), "aperture": [str(start), str(exact(start + length))]})
        mode_reports.append(possible)
    return summarise(ident, mode_reports)


def summarise(ident, reports, shared=None):
    occupied = []
    all_contained = True
    for r in reports:
        if r["occupied"] is None:
            continue
        if shared is not None and r["mode"] not in shared:
            r.update(status="EXCLUDED_BY_SHARED_MODE", compatible_start=None,
                     occupied=None, outside_witness=None)
            continue
        occupied.append(tuple(map(Fraction, r["occupied"])))
        all_contained &= r["status"] == "CONTAINED"
    status = ("HOLD_NO_COMPATIBLE_MODE" if not occupied else
              "PASS_ALL_COMPATIBLE" if all_contained else "HOLD_APERTURE_MAY_ESCAPE")
    return {"capture_id": ident, "status": status, "possible_aperture_union": union(occupied),
            "modes": reports}


def audit(plan):
    shared = isinstance(plan, dict) and "mode_coupling" in plan
    shared_offset = isinstance(plan, dict) and "offset_coupling" in plan
    keys = {"captures"} | ({"mode_coupling"} if shared else set()) | (
        {"offset_coupling"} if shared_offset else set())
    fields(plan, keys)
    if shared and plan["mode_coupling"] != "SHARED_MODE":
        raise ValueError("mode_coupling must be SHARED_MODE if supplied")
    if shared_offset and (not shared or plan["offset_coupling"] != "SHARED_CONSTANT_OFFSET"):
        raise ValueError("SHARED_CONSTANT_OFFSET requires explicit SHARED_MODE")
    rows = items(plan["captures"], 1, 1024)
    output = {}
    for row in rows:
        report = capture(row)
        ident = report["capture_id"]
        if ident in output:
            raise ValueError("duplicate capture identifier")
        output[ident] = report
    result = {"scope": "FROZEN_APERTURE_MODE_UNION_NOT_PHYSICAL_CLOCK_CALIBRATION"}
    if shared:
        compatible = set(FRACTIONS)
        for r in output.values():
            compatible.intersection_update(e["mode"] for e in r["modes"]
                                           if e["compatible_start"] is not None)
        if shared_offset:
            # Offset coordinates differ from physical start coordinates by
            # the mode-specific origin. Do not intersect raw start times.
            joint_offsets = {}
            for row in rows:
                tag, length = map(query_number, (row["tag"], row["aperture"]))
                for entry in output[row["capture_id"]]["modes"]:
                    mode = entry["mode"]
                    if mode not in compatible:
                        continue
                    origin = exact(tag - FRACTIONS[mode] * length)
                    lo, hi = (exact(Fraction(t) - origin) for t in entry["compatible_start"])
                    if mode in joint_offsets:
                        a, b = joint_offsets[mode]
                        lo, hi = max(lo, a), min(hi, b)
                    joint_offsets[mode] = lo, hi
            joint_offsets = {m: bounds for m, bounds in joint_offsets.items()
                             if bounds[0] <= bounds[1]}
            compatible = set(joint_offsets)
            result.update(offset_coupling="SHARED_CONSTANT_OFFSET",
                          jointly_compatible_offsets={mode: list(map(str, joint_offsets[mode]))
                                                      for mode in sorted(compatible)})
            output = {row["capture_id"]: capture(row, joint_offsets) for row in rows}
        else:
            for ident, r in output.items():
                output[ident] = summarise(ident, r["modes"], compatible)
        result.update(mode_coupling="SHARED_MODE", jointly_compatible_modes=sorted(compatible))
    result.update(status="PASS" if all(r["status"] == "PASS_ALL_COMPATIBLE"
                                      for r in output.values()) else "HOLD",
                  captures=[output[ident] for ident in sorted(output)])
    return result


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
