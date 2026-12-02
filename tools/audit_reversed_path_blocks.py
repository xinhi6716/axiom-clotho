"""Check whether ordered ABBA and BAAB blocks support a common path contrast."""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import io
import json
from pathlib import Path

from audit_matched_current_chord import BYTE_CAP, exact
from audit_timed_path_block import audit


def read_block(path: Path, error: Fraction, curvature: Fraction | None) -> tuple[dict, Fraction, Fraction]:
    with path.open("rb") as f:
        data = f.read(BYTE_CAP+1)
    if len(data) > BYTE_CAP:
        raise ValueError("input exceeds 8192 byte cap")
    raw = data.decode("utf-8-sig")
    report = audit(raw, error, curvature)
    # Parse the timestamp span only after the complete block passed source admission.
    rows = list(csv.reader(io.StringIO(raw, newline=""), strict=True))
    return report, exact(rows[1][0]), exact(rows[-1][0])


def compare(first: tuple, second: tuple) -> dict:
    a, start_a, end_a = first
    b, start_b, end_b = second
    if a["sequence"] == b["sequence"]:
        raise ValueError("blocks must use opposite ABBA and BAAB orders")
    if a["current_a"] != b["current_a"]:
        raise ValueError("achieved currents must match across blocks")
    if end_a >= start_b:
        raise ValueError("blocks must be strictly chronological, disjoint and on a common clock")
    lo_a, hi_a = map(Fraction, a["conditional_interval_v"])
    lo_b, hi_b = map(Fraction, b["conditional_interval_v"])
    lo, hi = max(lo_a, lo_b), min(hi_a, hi_b)
    consistent = lo <= hi
    return {"first": a, "second": b,
            "between_blocks_gap_s": str(start_b-end_a),
            "timestamp_spans_s": [[str(start_a), str(end_a)], [str(start_b), str(end_b)]],
            "first_minus_second_interval_v": [str(lo_a-hi_b), str(hi_a-lo_b)],
            "common_contrast_interval_v": [str(lo), str(hi)] if consistent else None,
            "classification": ("common_contrast_not_falsified" if consistent
                               else "inconsistent_contrasts_under_declared_bounds")}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--voltage-error-bound-v", required=True)
    p.add_argument("--drift-curvature-bound-v-per-s2")
    args = p.parse_args()
    try:
        error = exact(args.voltage_error_bound_v)
        d = args.drift_curvature_bound_v_per_s2
        curvature = None if d is None else exact(d)
        result = compare(read_block(args.first, error, curvature), read_block(args.second, error, curvature))
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, csv.Error) as e:
        p.exit(2, f"reversed path block comparison unavailable: {e}\n")
    return 0 if result["classification"] == "common_contrast_not_falsified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
