#!/usr/bin/env python3
"""Bound frozen whole-device interval coverage under one common additive offset."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path

if __package__:
    from .audit_device_coverage_bounds import _radius
    from .calibrate_device_max import DIGEST, ROSTER, exact_decimal, keyed_rows
else:
    from audit_device_coverage_bounds import _radius
    from calibrate_device_max import DIGEST, ROSTER, exact_decimal, keyed_rows


READINGS = ("device", "slot", "reading")


def audit(roster_bytes, expected_digest, readings, radius, offset_low, offset_high):
    """Return sharp empirical bounds when target = reading + the same offset."""
    if not DIGEST.fullmatch(expected_digest):
        raise ValueError("expected lowercase 64-digit roster SHA-256")
    digest = hashlib.sha256(roster_bytes).hexdigest()
    if digest != expected_digest:
        raise ValueError("roster SHA-256 mismatch")
    band_radius = _radius(radius)
    low, high = exact_decimal(offset_low, "offset lower"), exact_decimal(offset_high, "offset upper")
    if low > high:
        raise ValueError("offset lower exceeds upper")
    stream = io.StringIO(roster_bytes.decode("utf-8-sig"), newline="")
    pending = {key: exact_decimal(p, line) for line, key, (p,) in
               keyed_rows(stream, ROSTER, "roster")}
    slots = len(pending)
    if not slots:
        raise ValueError("roster has no test slots")
    intervals = {}
    for line, key, (raw,) in keyed_rows(readings, READINGS, "readings"):
        if key not in pending:
            raise ValueError(f"{line}: reading key not in frozen roster {key!r}")
        center = pending.pop(key) - exact_decimal(raw, line)
        a, b = intervals.get(key[0], (low, high))
        intervals[key[0]] = max(a, center - band_radius), min(b, center + band_radius)
    if pending:
        raise ValueError(f"readings missing {len(pending)} frozen slots; first: {min(pending)!r}")

    # On a knot, both starting and ending closed intervals count. The count is
    # constant between two distinct knots, where a rational midpoint witnesses it.
    events = defaultdict(lambda: [0, 0])
    events[low]
    events[high]
    for a, b in intervals.values():
        if a <= b:
            events[a][0] += 1
            events[b][1] += 1
    knots = sorted(events)
    min_pair, max_pair = None, None
    count = 0

    def consider(n, offset):
        nonlocal min_pair, max_pair
        if min_pair is None or n < min_pair[0]:
            min_pair = n, offset
        if max_pair is None or n > max_pair[0]:
            max_pair = n, offset

    for i, offset in enumerate(knots):
        starts, ends = events[offset]
        count += starts
        consider(count, offset)
        count -= ends
        if i + 1 < len(knots):
            consider(count, (offset + knots[i + 1]) / 2)

    devices = len(intervals)
    return {
        "schema_version": 1,
        "target": "empirical_fraction_of_frozen_test_devices_covering_all_planned_slots",
        "assumption": "one_common_additive_offset_target_equals_reading_plus_offset",
        "roster_sha256": digest,
        "radius_exact": str(band_radius),
        "offset_domain_exact": [str(low), str(high)],
        "slot_count": slots,
        "device_count": devices,
        "covered_device_count_bounds": [min_pair[0], max_pair[0]],
        "coverage_bounds_exact": [str(Fraction(pair[0], devices)) for pair in (min_pair, max_pair)],
        "witness_offsets_exact": [str(pair[1]) for pair in (min_pair, max_pair)],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path, help="frozen test predictions CSV")
    parser.add_argument("readings", type=Path, help="one finite instrument reading per key")
    parser.add_argument("--roster-sha256", required=True)
    parser.add_argument("--radius", required=True)
    parser.add_argument("--offset-low", required=True)
    parser.add_argument("--offset-high", required=True)
    args = parser.parse_args(argv)
    try:
        with args.readings.open(encoding="utf-8-sig", newline="") as readings:
            report = audit(args.roster.read_bytes(), args.roster_sha256, readings, args.radius,
                           args.offset_low, args.offset_high)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
