#!/usr/bin/env python3
"""Audit one-sided Fisher sharp constant-shift hypotheses on a frozen grid.

Only for externally verified independent fair matched-wafer swaps, fixed
endpoints, no interference, and an additive shift on every wafer endpoint.
Rejected grid values are not a continuous interval or an ATE confidence set.
Greater oriented endpoint is favorable to candidate; the one-sided statistic
is the sum of observed candidate minus baseline wafer means minus the shift.
"""
import argparse
from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from . import audit_wafer_paired_randomization as wafer
else:
    import audit_wafer_paired_randomization as wafer

MAX_PAIRS = 14
MAX_GRID = 256


def audit(design_raw, outcomes_raw, grid_raw, *, expected_design_sha256,
          expected_outcomes_sha256, expected_grid_sha256):
    grid = wafer._parse(grid_raw)
    if sha256(grid_raw).hexdigest() != expected_grid_sha256:
        raise ValueError("grid differs from the external SHA-256")
    wafer._fields(grid, {"constant_shifts"})
    spec = grid["constant_shifts"]
    if type(spec) is not list or not 1 <= len(spec) <= MAX_GRID:
        raise ValueError("require 1 to 256 fixed sharp shifts")
    shifts = [wafer.number(x) for x in spec]
    if any(b <= a for a, b in zip(shifts, shifts[1:])):
        raise ValueError("shifts must be strictly increasing exact values")
    design = wafer._parse(design_raw)
    if sha256(design_raw).hexdigest() != expected_design_sha256:
        raise ValueError("design differs from the external SHA-256")
    alpha, pairs, _ = wafer._design(design)
    if len(pairs) > MAX_PAIRS:
        raise ValueError("sharp shift inversion supports up to 14 pairs")
    if type(outcomes_raw) is not bytes or not 0 < len(outcomes_raw) <= wafer.MAX_BYTES:
        raise ValueError("require a nonempty bounded outcomes receipt")
    if sha256(outcomes_raw).hexdigest() != expected_outcomes_sha256:
        raise ValueError("outcomes differ from the external SHA-256")
    checked = wafer.audit(design_raw, outcomes_raw, expected_design_sha256=expected_design_sha256)
    deltas = [Fraction(row["candidate_minus_baseline"]) for row in checked["pairs"]]
    observed = Fraction(checked["observed_sum"])
    # A flip subset S is in the inclusive upper tail exactly when
    # sum(d_i - shift for i in S) <= 0. The empty subset is always tied.
    # Sort nonempty subset means once and query with bisect_right (ties included).
    tuples = [(Fraction(0), 0)]
    for delta in deltas:
        tuples += [(wafer._enforce_budget(total + delta), n + 1) for total, n in tuples]
    cutpoints = sorted(wafer._enforce_budget(total/n) for total, n in tuples if n)
    assignments = len(tuples)
    rows = []
    for shift in shifts:
        tail = 1 + bisect_right(cutpoints, shift)
        p = Fraction(tail, assignments)
        rows.append({
            "sharp_shift": str(shift),
            "observed_adjusted_sum": str(wafer._enforce_budget(observed - len(deltas)*shift)),
            "inclusive_upper_tail_assignments": tail,
            "p_value": str(p),
            "rejected": p <= alpha,
        })
    return {
        "scope": "FROZEN_GRID_OF_ONE_SIDED_FISHER_SHARP_CONSTANT_WAFER_SHIFT_TESTS",
        "direction": "GREATER_CANDIDATE_ENDPOINT_AFTER_SUBTRACTING_SHARP_SHIFT",
        "assignment_unit": "PHYSICAL_WAFER",
        "design_sha256": expected_design_sha256,
        "outcomes_sha256": expected_outcomes_sha256,
        "grid_sha256": expected_grid_sha256,
        "alpha": str(alpha),
        "assignment_count": assignments,
        "theoretical_lower_p_bound_by_assignment_count": str(Fraction(1, assignments)),
        "hypotheses": rows,
        "nonrejected_grid_values": [row["sharp_shift"] for row in rows if not row["rejected"]],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("design", "outcomes", "grid"):
        parser.add_argument(key, type=Path)
        parser.add_argument(f"--expected-{key}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        blobs = []
        for key in ("design", "outcomes", "grid"):
            with getattr(args, key).open("rb") as handle:
                blobs.append(handle.read(wafer.MAX_BYTES + 1))
        result = audit(*blobs, expected_design_sha256=args.expected_design_sha256,
                       expected_outcomes_sha256=args.expected_outcomes_sha256,
                       expected_grid_sha256=args.expected_grid_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"sharp wafer shift inversion unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
