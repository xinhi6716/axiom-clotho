"""Estimate a paired A−B path difference on an exact-clock ABBA/BAAB block."""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import io
import json
from pathlib import Path

from audit_matched_current_chord import BYTE_CAP, exact


HEADER = ["time_s", "path", "current_a", "voltage_v"]


def audit(raw: str, error: Fraction, drift_bound: Fraction | None) -> dict:
    if error < 0 or (drift_bound is not None and drift_bound < 0):
        raise ValueError("uncertainty bounds cannot be negative")
    rows = list(csv.reader(io.StringIO(raw, newline=""), strict=True))
    if len(rows) != 5 or rows[0] != HEADER or any(len(r) != 4 for r in rows[1:]):
        raise ValueError("expected the declared SI header and four observed records")
    off = rows[1:]
    sequence = "".join(r[1] for r in off)
    if sequence not in ("ABBA", "BAAB") or any(r[1] not in ("A", "B") for r in off):
        raise ValueError("path order must be ABBA or BAAB")
    ts = [exact(r[0]) for r in off]
    currents = [exact(r[2]) for r in off]
    volts = [exact(r[3]) for r in off]
    a, b, c, d = ts
    if not a < b < c < d:
        raise ValueError("actual timestamps must be strictly increasing")
    if len(set(currents)) != 1:
        raise ValueError("all measured currents must match exactly")
    lam = ((b+c)/2-a)/(d-a)
    half = Fraction(1, 2)
    sign = 1 if sequence == "ABBA" else -1
    weights = tuple(sign*w for w in (1-lam, -half, -half, lam))
    estimate = sum(w*v for w, v in zip(weights, volts))
    curvature_factor = ((b-a)*(d-b)+(c-a)*(d-c))/4
    drift_radius = 0 if drift_bound is None else drift_bound*curvature_factor
    radius = 2*error + drift_radius
    return {"sequence": sequence, "current_a": str(currents[0]),
            "record_weights_for_a_minus_b": [str(w) for w in weights],
            "estimate_a_minus_b_v": str(estimate),
            "drift_assumption": ("common_affine" if drift_bound is None else "common_curvature_bounded"),
            "declared_drift_curvature_bound_v_per_s2": None if drift_bound is None else str(drift_bound),
            "drift_curvature_factor_s2": str(curvature_factor),
            "drift_uncertainty_v": str(drift_radius),
            "voltage_uncertainty_v": str(2*error),
            "conditional_interval_v": [str(estimate-radius), str(estimate+radius)],
            "classification": ("zero_difference_not_falsified" if abs(estimate) <= radius
                               else "zero_difference_falsified_under_declared_bounds")}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--voltage-error-bound-v", required=True)
    p.add_argument("--drift-curvature-bound-v-per-s2")
    args = p.parse_args()
    try:
        with args.csv.open("rb") as f:
            data = f.read(BYTE_CAP+1)
        if len(data) > BYTE_CAP:
            raise ValueError("input exceeds 8192 byte cap")
        drift = args.drift_curvature_bound_v_per_s2
        result = audit(data.decode("utf-8-sig"), exact(args.voltage_error_bound_v),
                       None if drift is None else exact(drift))
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, csv.Error) as e:
        p.exit(2, f"timed path block unavailable: {e}\n")
    return 0 if result["classification"] == "zero_difference_not_falsified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
