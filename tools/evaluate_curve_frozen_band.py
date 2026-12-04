#!/usr/bin/env python3
"""Score simultaneous fixed-grid coverage of a frozen band, per held device.

Frozen: {devices: [id, ...], support: [[branch, voltage], ...],
         rows: [[device, branch, voltage, lower_A, upper_A], ...]}.
Measured: {rows: [[device, branch, voltage, current_A_or_null], ...]}.
Every frozen device × support cell must have a closed interval. A missing
measurement (omitted row or null current) is unknown, not inside or outside.
Neither interpolation nor calibration takes place. Results describe this
enrolled roster and fixed grid only, not continuous-curve or future coverage.
CLI hashes bind input bytes; timing of the freeze needs independent evidence.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _id, _keys, _num, _pinned
else:
    from evaluate_curve_population_contrast import _id, _keys, _num, _pinned


MAX_CELLS = 65536
COMPLETE_COVER = "COMPLETE_COVER"
COMPLETE_MISS = "COMPLETE_MISS"
INCOMPLETE_KNOWN_MISS = "INCOMPLETE_KNOWN_MISS"
INCOMPLETE_UNKNOWN = "INCOMPLETE_UNKNOWN"


def _rows(value, width, limit):
    if type(value) is not list or len(value) > limit:
        raise ValueError("invalid or oversized fixed-grid roster/rows")
    for row in value:
        if type(row) is not list or len(row) != width:
            raise ValueError("unexpected fixed-grid row width")
        yield row


def evaluate(frozen, measured):
    _keys(frozen, ("devices", "support", "rows"))
    _keys(measured, ("rows",))
    raw_devices = frozen["devices"]
    if type(raw_devices) is not list or not 0 < len(raw_devices) <= MAX_CELLS:
        raise ValueError("invalid enrolled devices")
    devices = [_id(value) for value in raw_devices]
    device_set = set(devices)
    if len(device_set) != len(devices):
        raise ValueError("duplicate enrolled device")

    support = []
    support_set = set()
    for branch_raw, voltage_raw in _rows(frozen["support"], 2, MAX_CELLS // len(devices)):
        point = (_id(branch_raw), _num(voltage_raw))
        if point in support_set:
            raise ValueError("duplicate fixed-grid support point")
        support.append(point)
        support_set.add(point)
    if not support:
        raise ValueError("empty fixed-grid support")
    total = len(devices) * len(support)

    def index(rows, width):
        seen = set()
        for dev, branch, voltage, *values in _rows(rows, width, total):
            device = _id(dev)
            point = (_id(branch), _num(voltage))
            key = (device, *point)
            if device not in device_set or point not in support_set:
                raise ValueError("row not in frozen roster and support")
            if key in seen:
                raise ValueError("duplicate device/branch/voltage row")
            seen.add(key)
            yield key, values

    band = {}
    for key, (lo_raw, hi_raw) in index(frozen["rows"], 5):
        lo, hi = _num(lo_raw), _num(hi_raw)
        if lo > hi:
            raise ValueError("reversed frozen interval")
        band[key] = (lo, hi)
    if len(band) != total:
        raise ValueError("incomplete frozen intervals")

    observed = {dev: 0 for dev in devices}
    outside = {dev: 0 for dev in devices}
    for key, (value,) in index(measured["rows"], 4):
        if value is None:
            continue
        current = _num(value)
        lo, hi = band[key]
        observed[key[0]] += 1
        outside[key[0]] += int(not lo <= current <= hi)

    counts = dict.fromkeys((COMPLETE_COVER, COMPLETE_MISS,
                            INCOMPLETE_KNOWN_MISS, INCOMPLETE_UNKNOWN), 0)
    device_reports = []
    for device in devices:
        missing = len(support) - observed[device]
        misses = outside[device]
        if missing:
            state = INCOMPLETE_KNOWN_MISS if misses else INCOMPLETE_UNKNOWN
        else:
            state = COMPLETE_MISS if misses else COMPLETE_COVER
        counts[state] += 1
        device_reports.append({"device": device, "status": state,
                               "observed_points": observed[device],
                               "missing_points": missing, "outside_points": misses})
    n = len(devices)
    covered = counts[COMPLETE_COVER]
    unobserved_status = counts[INCOMPLETE_UNKNOWN]
    complete = covered + counts[COMPLETE_MISS]
    return {
        "scope": "FIXED_GRID_SIMULTANEOUS_EQUAL_ENROLLED_DEVICE",
        "status": "PASS" if complete == n else "HOLD",
        "enrolled_devices": n, "complete_devices": complete,
        "points_per_device": len(support),
        "counts": counts, "devices": device_reports,
        "complete_case_coverage": str(Fraction(covered, complete)) if complete else None,
        "all_enrolled_coverage_bounds": {
            "lower": str(Fraction(covered, n)),
            "upper": str(Fraction(covered + unobserved_status, n)),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "measured"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = evaluate(_pinned(args.frozen, args.expected_frozen_sha256),
                          _pinned(args.measured, args.expected_measured_sha256))
        result.update(frozen_sha256=args.expected_frozen_sha256,
                      measured_sha256=args.expected_measured_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
