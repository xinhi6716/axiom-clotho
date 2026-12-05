#!/usr/bin/env python3
"""Audit distortion caused solely by reconstructing a frozen voltage grid.

Accepts the same independently pinned plan and raw trace as
prepare_branch_curve_grid, including bounded scientific notation for raw V/I.
Interpolate the raw signed currents at grid nodes,
then connect adjacent grid nodes only if their entire edge is covered by one
continuous eligible raw support run. The raw gap cap qualifies RAW edges,
not the coarse grid step size. No unsupported interval is bridged.

Report exact L-infinity and integrated absolute difference on the reconstructed
subset, with a witness in scan order. PASS means all eligible raw voltage
support was covered, NOT that the distortion was acceptable. Missing raw
regions or unsampled physical excursions cannot be assessed.
"""
import argparse
from bisect import bisect_right
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .evaluate_masked_curve_integral import area, eligible_width, interpolate
    from .prepare_branch_curve_grid import number, pinned, prepare, raw_number
    from .audit_wafer_paired_randomization import _enforce_budget
else:
    from evaluate_masked_curve_integral import area, eligible_width, interpolate
    from prepare_branch_curve_grid import number, pinned, prepare, raw_number
    from audit_wafer_paired_randomization import _enforce_budget


def _branch(aligned, raw):
    sign = 1 if aligned["direction"] == "UP" else -1
    cap = number(aligned["max_gap_v"])
    raw_v = [] if raw is None else raw["voltage_v"]
    raw_i = [] if raw is None else raw["current_a"]
    raw_nodes = [(sign * raw_number(v), None if i is None else raw_number(i))
                 for v, i in zip(raw_v, raw_i, strict=True)]
    fine = [(a, b) for a, b in zip(raw_nodes, raw_nodes[1:])
            if a[1] is not None and b[1] is not None and b[0] - a[0] <= cap]
    runs = []
    for a, b in fine:
        if runs and runs[-1][1] == a[0]:
            runs[-1] = runs[-1][0], b[0]
        else:
            runs.append((a[0], b[0]))
    starts = [a for a, _ in runs]

    grid = [(sign * number(v), None if i is None else Fraction(i))
            for v, i in zip(aligned["voltage_v"], aligned["current_a_exact"], strict=True)]
    coarse = []
    refused = {"UNSUPPORTED_GRID_ENDPOINT": 0, "NO_CONTINUOUS_RAW_SUPPORT": 0}
    for a, b in zip(grid, grid[1:]):
        if a[1] is None or b[1] is None:
            refused["UNSUPPORTED_GRID_ENDPOINT"] += 1
            continue
        ix = bisect_right(starts, a[0]) - 1
        if ix < 0 or b[0] > runs[ix][1]:
            refused["NO_CONTINUOUS_RAW_SUPPORT"] += 1
            continue
        coarse.append((a, b))

    raw_width, coarse_width = eligible_width(fine), eligible_width(coarse)
    total = Fraction()
    largest = None
    witness = None
    covered = Fraction()
    i = j = 0
    while i < len(fine) and j < len(coarse):
        fseg, cseg = fine[i], coarse[j]
        lo, hi = max(fseg[0][0], cseg[0][0]), min(fseg[1][0], cseg[1][0])
        if lo < hi:
            fine_lo, fine_hi = interpolate(fseg, lo), interpolate(fseg, hi)
            coarse_lo, coarse_hi = interpolate(cseg, lo), interpolate(cseg, hi)
            dl, dh = fine_lo - coarse_lo, fine_hi - coarse_hi
            covered = _enforce_budget(covered + hi - lo)
            total = _enforce_budget(total + area(dl, dh, hi - lo))
            # The absolute difference is convex on one common affine interval.
            for v, fi, ci, delta in ((lo, fine_lo, coarse_lo, dl), (hi, fine_hi, coarse_hi, dh)):
                if largest is None or abs(delta) > largest:
                    largest = abs(delta)
                    witness = {"voltage_v": str(sign * v), "raw_pwl_current_a": str(fi),
                               "reconstructed_current_a": str(ci), "raw_minus_reconstructed_a": str(delta)}
        if fseg[1][0] <= cseg[1][0]:
            i += 1
        if cseg[1][0] <= fseg[1][0]:
            j += 1

    if covered != coarse_width:
        raise ValueError("reconstructed edge violates raw support")
    reason = ("NO_ELIGIBLE_RAW_SEGMENTS" if not raw_width else
              "NO_RECONSTRUCTED_SUPPORT" if not covered else
              "PARTIAL_RAW_SUPPORT" if covered < raw_width else None)
    return {"branch": aligned["branch"], "direction": aligned["direction"],
            "status": "HOLD" if reason else "PASS", "reason": reason,
            "raw_eligible_width_v": str(raw_width), "reconstructed_width_v": str(covered),
            "coverage_fraction": str(covered / raw_width) if raw_width else None,
            "max_absolute_distortion_a": str(largest) if largest is not None else None,
            "max_absolute_distortion_witness": witness,
            "integrated_absolute_distortion_a_v": str(total) if covered else None,
            "average_absolute_distortion_a": str(_enforce_budget(total / covered)) if covered else None,
            "grid_edges_refused": refused}


def audit(plan, trace):
    aligned = prepare(plan, trace)
    reports = [_branch(b, trace["branches"][b["branch"]]) for b in aligned["branches"]]
    return {"scope": "OBSERVED_RAW_PWL_VS_FROZEN_GRID_RECONSTRUCTION",
            "status": "PASS" if all(r["status"] == "PASS" for r in reports) else "HOLD",
            "branches": reports}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    p.add_argument("--expected-trace-sha256", required=True)
    a = p.parse_args(argv)
    try:
        report = audit(pinned(a.plan, a.expected_plan_sha256), pinned(a.trace, a.expected_trace_sha256))
        report.update(plan_sha256=a.expected_plan_sha256, trace_sha256=a.expected_trace_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        report = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
