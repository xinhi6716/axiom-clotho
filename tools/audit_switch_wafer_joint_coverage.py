#!/usr/bin/env python3
"""Audit simultaneous held-wafer set coverage under interval censoring.

Each registered held cell has one frozen subset of a common finite time grid
and one inclusive interval, with null endpoint(s) unbounded. An explicitly
null observation leaves every grid point plausible. A null, one-sided, or
off-grid endpoint is never rounded to make an impossible interval admissible.

The whole-wafer lower bound counts wafers whose every registered cell is
certainly covered. The upper bound also counts ambiguous wafers. These are
sharp empirical bounds without additional compatibility restrictions between
latent cell outcomes, not population confidence limits. The plan seal must
be pinned independently of held outcomes; the program cannot attest physical
identity, interval validity, acquisition chronology or exchangeability.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import MAX_BYTES, number
    from .audit_switch_baseline_holdout import _id, _load
else:
    from audit_paired_current_dwell import MAX_BYTES, number
    from audit_switch_baseline_holdout import _id, _load


MAX_GRID = 1024
MAX_ROSTER = 4096
KEY = {"wafer_id", "cell_id"}
PLAN = {"grid", "training_wafer_ids", "calibration_wafer_ids", "roster", "predictions"}
CERTAIN_COVER = "CERTAIN_COVER"
CERTAIN_FAIL = "CERTAIN_FAIL"
AMBIGUOUS = "AMBIGUOUS"


def plan_sha256(plan):
    """Canonical JSON bytes signed by the external holder of the frozen plan."""
    return sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _index_rows(rows, payload, label):
    if type(rows) is not list or not 1 <= len(rows) <= MAX_ROSTER:
        raise ValueError(f"missing or excessive {label} rows")
    fields = KEY | ({payload} if payload else set())
    result, cells = {}, set()
    for row in rows:
        if type(row) is not dict or row.keys() != fields:
            raise ValueError(f"invalid {label} row fields")
        wafer, cell = map(_id, (row["wafer_id"], row["cell_id"]))
        if cell in cells:
            raise ValueError(f"duplicate physical cell in {label}")
        cells.add(cell)
        result[wafer, cell] = row[payload] if payload else None
    return result


def _wafer_ids(rows):
    if type(rows) is not list or not 1 <= len(rows) <= MAX_ROSTER:
        raise ValueError("missing or excessive split wafer IDs")
    values = set(map(_id, rows))
    if len(values) != len(rows):
        raise ValueError("duplicate split wafer ID")
    return values


def _plausible(grid, interval):
    if interval is None:
        return 0, len(grid), True
    if type(interval) is not list or len(interval) != 2:
        raise ValueError("expected inclusive [lower, upper] or explicit null")
    lo, hi = [number(x) if x is not None else None for x in interval]
    if lo is not None and hi is not None and lo > hi:
        raise ValueError("reversed observation interval")
    a = 0 if lo is None else bisect_left(grid, lo)
    b = len(grid) if hi is None else bisect_right(grid, hi)
    if a >= b:
        raise ValueError("observation interval has no plausible point on the frozen grid")
    return a, b, False


def _coverage_bounds(verdicts):
    counts = Counter(verdicts)
    total = sum(counts.values())
    return {
        "count": total,
        "certain_cover": counts[CERTAIN_COVER],
        "certain_fail": counts[CERTAIN_FAIL],
        "ambiguous": counts[AMBIGUOUS],
        "lower": str(Fraction(counts[CERTAIN_COVER], total)),
        "upper": str(Fraction(total - counts[CERTAIN_FAIL], total)),
    }


def audit(raw, expected_plan_sha256, expected_receipt_sha256):
    data = _load(raw, expected_receipt_sha256, PLAN | {"observations"}, "joint coverage receipt")
    plan = {k: data[k] for k in PLAN}
    if plan_sha256(plan) != expected_plan_sha256:
        raise ValueError("frozen plan SHA-256 mismatch")
    if type(plan["grid"]) is not list or not 1 <= len(plan["grid"]) <= MAX_GRID:
        raise ValueError("missing or excessive grid points")
    grid = list(map(number, plan["grid"]))
    if grid[0] < 0 or any(a >= b for a, b in zip(grid, grid[1:])):
        raise ValueError("grid must be nonnegative and strictly increasing")
    positions = {v: i for i, v in enumerate(grid)}
    train, calib = map(_wafer_ids, (plan["training_wafer_ids"], plan["calibration_wafer_ids"]))
    roster = _index_rows(plan["roster"], None, "held roster")
    predictions = _index_rows(plan["predictions"], "covered", "prediction")
    observations = _index_rows(data["observations"], "interval", "observation")
    if roster.keys() != predictions.keys() or roster.keys() != observations.keys():
        raise ValueError("predictions and observations must match the complete held roster")
    held = {w for w, _ in roster}
    if train & calib or train & held or calib & held:
        raise ValueError("wafer IDs overlap between train, calibration, and held splits")

    cell_rows = []
    by_wafer = {w: [] for w in held}
    for wafer, cell in sorted(roster):
        key = wafer, cell
        covered = predictions[key]
        if type(covered) is not list or len(covered) > len(grid):
            raise ValueError("expected a frozen subset of grid points")
        frozen = list(map(number, covered))
        if len(set(frozen)) != len(frozen) or any(x not in positions for x in frozen):
            raise ValueError("prediction must be a subset of distinct frozen grid points")
        ids = sorted(positions[x] for x in frozen)
        low, top, missing = _plausible(grid, observations[key])
        n_overlap = bisect_left(ids, top) - bisect_left(ids, low)
        plausible = top - low
        verdict = (CERTAIN_FAIL if n_overlap == 0 else
                   CERTAIN_COVER if n_overlap == plausible else AMBIGUOUS)
        row = {"wafer_id": wafer, "cell_id": cell, "verdict": verdict,
               "plausible_points": plausible, "covered_plausible_points": n_overlap,
               "missing_observation": missing}
        cell_rows.append(row)
        by_wafer[wafer].append(row)

    wafer_rows = []
    for wafer, cells in sorted(by_wafer.items()):
        counts = _coverage_bounds(x["verdict"] for x in cells)
        verdict = (CERTAIN_FAIL if counts["certain_fail"] else
                   AMBIGUOUS if counts["ambiguous"] else CERTAIN_COVER)
        wafer_rows.append({"wafer_id": wafer, "verdict": verdict,
                           "cell_coverage_bounds": counts,
                           "missing_observations": sum(x["missing_observation"] for x in cells)})

    return {"scope": "HELD_FINITE_GRID_SIMULTANEOUS_WAFER_SET_COVERAGE",
            "plan_sha256": expected_plan_sha256, "receipt_sha256": expected_receipt_sha256,
            "fits_performed": 0,
            "wafer_coverage_bounds": _coverage_bounds(x["verdict"] for x in wafer_rows),
            "cell_coverage_bounds": _coverage_bounds(x["verdict"] for x in cell_rows),
            "wafer_rows": wafer_rows, "cell_rows": cell_rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-receipt-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            raw = f.read(MAX_BYTES + 1)
        result = audit(raw, args.expected_plan_sha256, args.expected_receipt_sha256)
    except (ValueError, OSError, RecursionError) as error:
        parser.exit(2, f"joint coverage HOLD: {error}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
