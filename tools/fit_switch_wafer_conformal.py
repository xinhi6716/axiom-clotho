#!/usr/bin/env python3
"""Calibrate simultaneous finite-grid prediction sets for one future wafer.

Input JSON has alpha, grid, roster and cells. Grid is the strictly increasing
numeric support of the target (or ordered bin indices, including any terminal
bin). Roster contains wafer_id/cell_id pairs; cells repeats those pairs and
adds one exact frozen score per point and an inclusive interval [lo, hi].
An explicit null interval retains the cell with its entire grid feasible.
A null lower or upper endpoint inside an interval is unbounded in that
direction, but never adds any point beyond the supplied grid.
Forecast set for a cell is {g: score(g) <= q}, or all grid when FULL_SUPPORT.

Compute and externally save --print-frozen-sha256 before outcomes, with null
interval placeholders. The pin covers alpha, grid, identities, and scores,
not outcomes. It checks consistency, not independent generation or chronology.
For a simultaneous coverage interpretation the latent maximum scores must
be exchangeable across entire calibration and new wafers under the same
predeclared roster regime and train-frozen score procedure. The interval
must contain truth and the grid must represent it. The calibration maximum
over each feasible interval dominates the latent maximum regardless of the
coarsening process. Coverage is marginal for a new wafer, not conditional
on a particular wafer/recipe or guaranteed under distribution shift.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
else:
    from audit_paired_current_dwell import number, unique_fields


MAX_BYTES = 8_000_000
MAX_ROWS = 20_000
MAX_GRID = 129
MAX_SCORES = 500_000
ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
SCORE = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+|/[1-9][0-9]*)?\Z")
DIGEST = re.compile(r"[a-f0-9]{64}\Z")


def _number(x):
    result = number(x)
    if len(str(result)) > 48:
        raise ValueError("normalized exact number exceeds receipt precision")
    return result


def _score(x):
    if type(x) is int:
        return _number(x)
    if type(x) is str and len(x) <= 2048 and SCORE.fullmatch(x) is not None:
        score = Fraction(x)
        if len(str(score)) <= 2048:
            return score
    raise ValueError("expected bounded exact score")


def _key(row):
    key = row["wafer_id"], row["cell_id"]
    if any(type(x) is not str or ID.fullmatch(x) is None for x in key):
        raise ValueError("invalid wafer_id or cell_id")
    return key


def _frozen(doc):
    if type(doc) is not dict or doc.keys() != {"alpha", "grid", "roster", "cells"}:
        raise ValueError("expected alpha, grid, roster and cells")
    alpha = _number(doc["alpha"])
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    raw_grid, roster, cells = (doc[k] for k in ("grid", "roster", "cells"))
    if type(raw_grid) is not list or not 1 <= len(raw_grid) <= MAX_GRID:
        raise ValueError("expected a nonempty bounded support grid")
    grid = tuple(map(_number, raw_grid))
    if grid[0] < 0 or any(b <= a for a, b in zip(grid, grid[1:])):
        raise ValueError("grid must be nonnegative and strictly increasing")
    if type(roster) is not list or not 1 <= len(roster) <= MAX_ROWS:
        raise ValueError("expected a nonempty bounded calibration roster")
    if (type(cells) is not list or len(cells) != len(roster)
            or len(cells) * len(grid) > MAX_SCORES):
        raise ValueError("cell roster mismatch or unbounded score table")
    roster_keys = set()
    for row in roster:
        if type(row) is not dict or row.keys() != {"wafer_id", "cell_id"}:
            raise ValueError("expected explicit wafer/cell identifiers in roster")
        key = _key(row)
        if key in roster_keys:
            raise ValueError("duplicate calibration roster identity")
        roster_keys.add(key)
    keyed = {}
    for row in cells:
        if type(row) is not dict or row.keys() != {"wafer_id", "cell_id", "scores", "interval"}:
            raise ValueError("expected identifiers, scores and explicit interval in each cell")
        key = _key(row)
        if key in keyed or key not in roster_keys:
            raise ValueError("duplicate or unexpected outcome cell identity")
        scores = row["scores"]
        if type(scores) is not list or len(scores) != len(grid):
            raise ValueError("each score vector must cover the frozen grid")
        keyed[key] = tuple(map(_score, scores)), row["interval"]

    # The exact roster is represented by the sorted, validated score keys.
    frozen = {"alpha": str(alpha), "grid": list(map(str, grid)),
              "cells": [[*key, list(map(str, keyed[key][0]))] for key in sorted(keyed)],
              "schema": "switch_wafer_conformal_frozen_v1"}
    pin = sha256(json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return pin, alpha, grid, keyed


def frozen_sha256(doc):
    """Hash the canonical calibration design without any outcome fields."""
    return _frozen(doc)[0]


def _calibrate(doc, expected_frozen_sha256):
    if type(expected_frozen_sha256) is not str or DIGEST.fullmatch(expected_frozen_sha256) is None:
        raise ValueError("an external lowercase SHA-256 pin is required")
    pin, alpha, grid, keyed = _frozen(doc)
    if pin != expected_frozen_sha256:
        raise ValueError("frozen design SHA-256 mismatch")
    maxima = {}
    counts = defaultdict(int)
    unknown = 0
    for (wafer, _), (scores, interval) in keyed.items():
        if interval is None:
            start, stop = 0, len(grid)
            unknown += 1
        else:
            if type(interval) is not list or len(interval) != 2:
                raise ValueError("expected inclusive [lo, hi] interval or explicit null")
            lo, hi = (_number(x) if x is not None else None for x in interval)
            start = 0 if lo is None else bisect_left(grid, lo)
            stop = len(grid) if hi is None else bisect_right(grid, hi)
            unknown += int(lo is None and hi is None)
            if start >= stop:
                raise ValueError("outcome interval has no feasible point on the frozen grid")
        upper = max(scores[start:stop])
        if wafer not in maxima or upper > maxima[wafer]:
            maxima[wafer] = upper
        counts[wafer] += 1

    n = len(maxima)
    rank_target = (n + 1) * (1 - alpha)
    k = -(-rank_target.numerator // rank_target.denominator)
    q = sorted(maxima.values())[k - 1] if k <= n else None
    return {
        "schema_version": 1,
        "scope": "MARGINAL_SIMULTANEOUS_GRID_COVERAGE_ONE_NEW_EXCHANGEABLE_WAFER",
        "status": "FULL_SUPPORT" if q is None else "CALIBRATED",
        "alpha": str(alpha),
        "grid": list(map(str, grid)),
        "n_wafers": n,
        "n_cells": len(keyed),
        "unknown_interval_count": unknown,
        "k": k,
        "q": None if q is None else str(q),
        "frozen_sha256": pin,
        "wafer_maxima": [{"wafer_id": wafer, "n_cells": counts[wafer],
                          "score_upper": str(maxima[wafer])} for wafer in sorted(maxima)],
    }


def calibrate(doc, expected_frozen_sha256):
    try:
        return _calibrate(doc, expected_frozen_sha256)
    except (ValueError, RecursionError) as exc:
        return {"status": "HOLD", "q": None, "reason": str(exc)}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--print-frozen-sha256", action="store_true")
    mode.add_argument("--frozen-sha256")
    args = cli.parse_args(argv)
    try:
        with args.receipt.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
        if not 0 < len(raw) <= MAX_BYTES:
            raise ValueError("receipt byte length outside the allowed range")
        doc = json.loads(raw, object_pairs_hook=unique_fields)
        if args.print_frozen_sha256:
            print(frozen_sha256(doc))
            return 0
        result = calibrate(doc, args.frozen_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        result = {"status": "HOLD", "q": None, "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 2 if result["status"] == "HOLD" else 0


if __name__ == "__main__":
    raise SystemExit(main())
