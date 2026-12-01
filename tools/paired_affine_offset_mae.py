#!/usr/bin/env python3
"""Compare paired MAE under one bounded offset with frozen signed slot loadings."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path

if __package__:
    from .calibrate_device_max import DIGEST, exact_decimal, keyed_rows
    from .paired_planned_mae import classify
else:
    from calibrate_device_max import DIGEST, exact_decimal, keyed_rows
    from paired_planned_mae import classify


ROSTER = ("device", "slot", "prediction_a", "prediction_b", "offset_loading")
READINGS = ("device", "slot", "reading")
BOUNDED_ROSTER = (*ROSTER, "residual_bound")


class OffsetSweep:
    """Accumulate exact weighted paired loss over affine targets."""

    def __init__(self, low, high):
        self.low, self.high = low, high
        self.at_low = self.slope = Fraction(0)
        self.jumps = defaultdict(Fraction)

    def add(self, a, b, s, z, weight):
        y = z + s * self.low
        self.at_low += weight * (abs(y - a) - abs(y - b))
        if not s:
            return
        for prediction, signed_weight in ((a, weight), (b, -weight)):
            knot = (prediction - z) / s
            magnitude = signed_weight * abs(s)
            self.slope += magnitude if knot <= self.low else -magnitude
            if self.low < knot < self.high:
                self.jumps[knot] += 2 * magnitude

    def extrema(self):
        minimum = maximum = (self.at_low, self.low)
        previous, value, slope = self.low, self.at_low, self.slope
        for knot in sorted(self.jumps) + [self.high]:
            value += slope * (knot - previous)
            if value < minimum[0]:
                minimum = value, knot
            if value > maximum[0]:
                maximum = value, knot
            slope += self.jumps.get(knot, 0)
            previous = knot
        return minimum, maximum


def audit(roster_bytes, expected_hash, readings, offset_low, offset_high, margin="0",
          *, bounded_residuals=False):
    """Exact A-minus-B equal-device MAE range and marginal box comparison."""
    if not DIGEST.fullmatch(expected_hash):
        raise ValueError("expected lowercase 64-digit roster SHA-256")
    digest = hashlib.sha256(roster_bytes).hexdigest()
    if digest != expected_hash:
        raise ValueError("roster SHA-256 mismatch")
    lo = exact_decimal(offset_low, "offset lower")
    hi = exact_decimal(offset_high, "offset upper")
    tolerance = exact_decimal(margin, "margin")
    if lo > hi or tolerance < 0:
        raise ValueError("require ordered offsets and nonnegative margin")

    raw = io.StringIO(roster_bytes.decode("utf-8-sig"), newline="")
    pending = {key: tuple(exact_decimal(value, line) for value in cells)
               for line, key, cells in keyed_rows(raw, BOUNDED_ROSTER if bounded_residuals else ROSTER, "roster")}
    if not pending:
        raise ValueError("roster has no test slots")
    slots = len(pending)
    devices = Counter(device for device, _ in pending)

    lower_sweep = OffsetSweep(lo, hi)
    upper_sweep = OffsetSweep(lo, hi) if bounded_residuals else lower_sweep
    box_lo = box_hi = Fraction(0)
    for line, key, (reading,) in keyed_rows(readings, READINGS, "readings"):
        if key not in pending:
            raise ValueError(f"{line}: reading key not in frozen roster {key!r}")
        a, b, s, *bounds = pending.pop(key)
        h = bounds[0] if bounds else 0
        if h < 0:
            raise ValueError(f"{line}: residual bound must be nonnegative")
        z = exact_decimal(reading, line)
        weight = Fraction(1, len(devices) * devices[key[0]])
        y_lo, y_hi = sorted((z + s * lo, z + s * hi))
        y_lo -= h
        y_hi += h
        dl, du = abs(y_lo - a) - abs(y_lo - b), abs(y_hi - a) - abs(y_hi - b)
        box_lo += weight * min(dl, du)
        box_hi += weight * max(dl, du)
        # For a < b, paired loss is nondecreasing in the target.
        # Given an offset, independently choose the endpoint that helps each
        # side of the fixed-roster bound; no probabilistic model is assumed.
        toward_min = -h if a <= b else h
        lower_sweep.add(a, b, s, z + toward_min, weight)
        if bounded_residuals:
            upper_sweep.add(a, b, s, z - toward_min, weight)
    if pending:
        raise ValueError(f"readings missing {len(pending)} frozen slots; first: {min(pending)!r}")

    minimum, maximum = lower_sweep.extrema()
    if bounded_residuals:
        _, maximum = upper_sweep.extrema()

    return {
        "schema_version": 1,
        "contrast": "MAE_A_minus_MAE_B",
        "weighting": "equal_device_then_equal_planned_slot",
        "assumption": ("target_equals_reading_plus_frozen_loading_times_one_common_offset"
                       + ("_plus_slotwise_bounded_residual" if bounded_residuals else "")),
        "roster_sha256": digest,
        "margin": str(tolerance),
        "offset_domain_exact": [str(lo), str(hi)],
        "slot_count": slots,
        "device_count": len(devices),
        "common_offset_bounds_exact": [str(minimum[0]), str(maximum[0])],
        "witness_offsets_exact": [str(minimum[1]), str(maximum[1])],
        "marginal_box_bounds_exact": [str(box_lo), str(box_hi)],
        "common_offset_decision": classify(minimum[0], maximum[0], tolerance),
        "marginal_box_decision": classify(box_lo, box_hi, tolerance),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path, help="frozen model predictions and signed loading per slot")
    parser.add_argument("readings", type=Path, help="one finite instrument reading per planned key")
    parser.add_argument("--roster-sha256", required=True)
    parser.add_argument("--offset-low", required=True)
    parser.add_argument("--offset-high", required=True)
    parser.add_argument("--margin", default="0", help="nonnegative strict advantage threshold")
    parser.add_argument("--bounded-residuals", action="store_true",
                        help="require an externally justified residual_bound for every frozen slot")
    args = parser.parse_args(argv)
    try:
        with args.readings.open(encoding="utf-8-sig", newline="") as stream:
            report = audit(args.roster.read_bytes(), args.roster_sha256, stream,
                           args.offset_low, args.offset_high, args.margin,
                           bounded_residuals=args.bounded_residuals)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
