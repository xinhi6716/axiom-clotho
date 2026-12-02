"""Test a necessary affine-path condition on three matched inverse I–V samples."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from fractions import Fraction
import io
import json
from pathlib import Path
import re


HEADER = ["current_a_a", "current_b_a", "voltage_a_v", "voltage_b_v"]
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
BYTE_CAP = 8192


def exact(text: str) -> Fraction:
    if len(text) > 80 or NUMBER.fullmatch(text) is None:
        raise ValueError("a bounded decimal SI value is required")
    d = Decimal(text)
    if not -300 <= d.adjusted() <= 300:
        raise ValueError("decimal SI magnitude outside the supported range")
    return Fraction(d)


def audit(raw: str, error: Fraction) -> dict:
    if error < 0:
        raise ValueError("voltage error bound cannot be negative")
    rows = list(csv.reader(io.StringIO(raw, newline=""), strict=True))
    if len(rows) != 4 or rows[0] != HEADER or any(len(x) != 4 for x in rows[1:]):
        raise ValueError("expected declared SI header and exactly three paired records")
    records = [tuple(map(exact, x)) for x in rows[1:]]
    if any(a != b for a, b, _, _ in records):
        raise ValueError("measured current coordinates do not match exactly")
    i1, i2, i3 = [r[0] for r in records]
    if not i1 < i2 < i3:
        raise ValueError("measured current coordinates must be strictly increasing")
    weights = ((i3-i2)/(i3-i1), (i2-i1)/(i3-i1))

    def chord(k: int) -> Fraction:
        return records[1][k] - weights[0]*records[0][k] - weights[1]*records[2][k]

    a, b = chord(2), chord(3)
    delta = b-a
    radius = 4*error  # L1 norm 2 per chord, with separate per-path voltage errors.
    compatible = abs(delta) <= radius
    return {"current_a": [str(x) for x in (i1, i2, i3)],
            "endpoint_weights": [str(w) for w in weights],
            "path_a_chord_v": str(a), "path_b_chord_v": str(b),
            "delta_b_minus_a_v": str(delta),
            "per_point_voltage_error_bound_v": str(error),
            "paired_delta_interval_v": [str(delta-radius), str(delta+radius)],
            "classification": ("not_falsified" if compatible else "affine_path_condition_falsified")}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--voltage-error-bound-v", required=True,
                   help="nonnegative per-voltage bound, including any upstream interpolation error")
    args = p.parse_args()
    try:
        with args.csv.open("rb") as f:
            data = f.read(BYTE_CAP + 1)
        if len(data) > BYTE_CAP:
            raise ValueError("input exceeds 8192 byte cap")
        result = audit(data.decode("utf-8-sig"), exact(args.voltage_error_bound_v))
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, csv.Error) as e:
        p.exit(2, f"matched-current chord unavailable: {e}\n")
    return 0 if result["classification"] == "not_falsified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
