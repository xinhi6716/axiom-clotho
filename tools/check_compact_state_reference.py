"""Analytic fixture and trace checker for an event-free first-order compact model."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

# Seconds and volts, finite edges with no duplicate time samples.
PWL = ((0., 0.), (1e-5, 1.), (.00101, 1.), (.00102, 0.),
       (.00202, 0.), (.00203, 1.), (.00303, 1.))
TAU = .001
G0 = .001
G1 = .001


def advance(x: float, a: float, b: float, t: float) -> float:
    """Exact response to a linear ramp, including short-edge cancellation."""
    z = t / TAU
    if z == 0:
        return x
    q = -math.expm1(-z)
    ramp = (
        z * (.5 + z * (-1/6 + z * (1/24 + z * (-1/120 + z/720))))
        if z < .01 else 1 - q / z
    )
    return x + (a - x) * q + (b - a) * ramp


def reference(t: float) -> tuple[float, float, float]:
    """Return terminal drive, internal state, and entering positive-terminal current."""
    if not math.isfinite(t) or not 0 <= t <= PWL[-1][0]:
        raise ValueError("sample outside the declared fixture time domain")
    x = 0.
    for (left, a), (right, b) in zip(PWL, PWL[1:]):
        if t <= right:
            v = a + (b - a) * ((t - left) / (right - left))
            x = advance(x, a, v, t - left)
            return v, x, v * (G0 + G1 * x)
        x = advance(x, a, b, right - left)
    raise AssertionError("internal fixture error")


def exact_time(value: str) -> Fraction:
    """Keep decimal endpoint/gap comparisons independent of binary64 rounding."""
    if len(value) > 400:
        raise ValueError("time or gap has too many characters")
    try:
        dec = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("time or gap must be a decimal number") from exc
    if not dec.is_finite() or dec < 0:
        raise ValueError("time or gap must be finite and nonnegative")
    if dec.is_zero():
        return Fraction(0)
    f = float(dec)
    if not math.isfinite(f) or f == 0:
        raise ValueError("time or gap outside analytic numerical range")
    return Fraction(dec)


def compare(path: Path, limit_v: float, limit_a: float, max_gap: Fraction,
            endpoint_roundoff: bool) -> dict:
    n = 0
    previous = None
    worst = {name: {"error": 0., "time_s": None}
             for name in ("drive_v", "state_v", "current_a")}
    names = ["time_s", *worst]
    final_time = exact_time(str(PWL[-1][0]))
    largest_gap = Fraction(0)
    endpoint_delta = Fraction(math.ulp(float(final_time))) if endpoint_roundoff else Fraction(0)
    with path.open(newline="", encoding="utf-8") as stream:
        for line, row in enumerate(csv.reader(stream, strict=True), 1):
            if line == 1:
                if row != names:
                    raise ValueError("expected exact header: " + ",".join(names))
                continue
            if len(row) != len(names):
                raise ValueError(f"row {line}: expected four numeric fields")
            time = exact_time(row[0])
            v, x, i = map(float, row[1:])
            if not all(map(math.isfinite, (v, x, i))):
                raise ValueError(f"row {line}: non-finite sample")
            if previous is None:
                if time != 0:
                    raise ValueError("trace must start at the declared fixture origin")
            else:
                gap = time - previous
                if not 0 < gap <= max_gap:
                    raise ValueError(f"row {line}: non-increasing time or gap exceeds max_gap_s")
                largest_gap = max(largest_gap, gap)
            if time > final_time + endpoint_delta or (previous is not None and previous >= final_time):
                raise ValueError(f"row {line}: sample after fixture endpoint")
            t = float(time)
            expected = reference(min(t, float(final_time)))
            for field, actual, truth in zip(worst, (v, x, i), expected):
                err = abs(actual - truth)
                if err > worst[field]["error"]:
                    worst[field] = {"error": err, "time_s": t}
            previous = time
            n += 1
    if previous is None or abs(previous - final_time) > endpoint_delta:
        raise ValueError("trace must end at the declared fixture endpoint")
    return dict(samples=n, largest_gap_s=float(largest_gap),
                endpoint_delta_s=float(previous - final_time), largest_error=worst, passed=all(
        worst[k]["error"] <= limit for k, limit in
        (("drive_v", limit_v), ("state_v", limit_v), ("current_a", limit_a))
    ))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="?", type=Path, help="normalized SPICE trace CSV")
    parser.add_argument("--max-error-v", type=float, default=1e-5)
    parser.add_argument("--max-error-a", type=float, default=1e-8)
    parser.add_argument("--max-gap-s", default="5e-6",
                        help="largest accepted consecutive trace output gap")
    parser.add_argument("--allow-binary64-endpoint-roundoff", action="store_true",
                        help="permit up to one binary64 ULP at tstop; origin and gaps stay exact")
    args = parser.parse_args()
    for key in ("max_error_v", "max_error_a"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            parser.error(key + " must be finite and positive")
    try:
        max_gap = exact_time(args.max_gap_s)
        if not max_gap:
            raise ValueError("max_gap_s must be positive")
    except ValueError as exc:
        parser.error(str(exc))
    if args.trace is None:
        out = {"tau_s": TAU, "g0_siemens": G0, "g1_siemens_per_v": G1,
               "breakpoints": [[t, *reference(t)] for t, _ in PWL],
               "columns": ["time_s", "drive_v", "state_v", "current_a"],
               "dc_checks": [[0., 0., 0.], [1., 1., .002]]}
    else:
        try:
            out = compare(args.trace, args.max_error_v, args.max_error_a, max_gap,
                          args.allow_binary64_endpoint_roundoff)
        except (OSError, UnicodeError, ValueError, csv.Error) as exc:
            print(f"invalid trace: {exc}", file=sys.stderr)
            return 2
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0 if out.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
