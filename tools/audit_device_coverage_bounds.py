#!/usr/bin/env python3
"""Audit sharp empirical whole-device coverage bounds on a frozen test roster."""

import argparse
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import re

try:
    from .calibrate_device_max import DIGEST, ROSTER, exact_decimal, keyed_rows
except ImportError:  # direct script invocation
    from calibrate_device_max import DIGEST, ROSTER, exact_decimal, keyed_rows


SUPPORTS = ("device", "slot", "lower", "upper")
RATIONAL = re.compile(r"-?[0-9]{1,600}/[1-9][0-9]{0,599}")


def _radius(token):
    # Accept exact fraction strings emitted by the calibration CLI.
    value = Fraction(token) if RATIONAL.fullmatch(token) else exact_decimal(token, "radius")
    if value < 0:
        raise ValueError("radius must be nonnegative")
    return value


def audit(roster_bytes, expected_digest, supports, radius):
    """Bounds over arbitrary completions of independently specified slot supports."""
    if not DIGEST.fullmatch(expected_digest):
        raise ValueError("expected lowercase 64-digit roster SHA-256")
    digest = hashlib.sha256(roster_bytes).hexdigest()
    if digest != expected_digest:
        raise ValueError("roster SHA-256 mismatch")

    radius = _radius(radius)
    roster = io.StringIO(roster_bytes.decode("utf-8-sig"), newline="")
    predictions = {
        key: exact_decimal(prediction, line)
        for line, key, (prediction,) in keyed_rows(roster, ROSTER, "roster")
    }
    if not predictions:
        raise ValueError("roster has no test slots")

    state = dict.fromkeys(predictions, 1)  # omitted support = entire real line
    for line, key, (lo, hi) in keyed_rows(supports, SUPPORTS, "supports"):
        if key not in predictions:
            raise ValueError(f"{line}: support key not in frozen roster {key!r}")
        lower = exact_decimal(lo, f"{line} lower") if lo else None
        upper = exact_decimal(hi, f"{line} upper") if hi else None
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"{line}: lower exceeds upper")
        band_lo, band_hi = predictions[key] - radius, predictions[key] + radius
        if (upper is not None and upper < band_lo) or (lower is not None and lower > band_hi):
            state[key] = 0
        elif lower is not None and upper is not None and band_lo <= lower <= upper <= band_hi:
            state[key] = 2

    devices = {}
    for (device, _), status in state.items():
        devices[device] = min(devices.get(device, 2), status)
    guaranteed = sum(value == 2 for value in devices.values())
    impossible = sum(value == 0 for value in devices.values())
    possible = len(devices) - impossible
    return {
        "schema_version": 1,
        "target": "empirical_fraction_of_frozen_test_devices_covering_all_planned_slots",
        "roster_sha256": digest,
        "radius_exact": str(radius),
        "device_count": len(devices),
        "slot_count": len(predictions),
        "guaranteed_covered": guaranteed,
        "unresolved": possible - guaranteed,
        "guaranteed_missed": impossible,
        "coverage_lower_exact": str(Fraction(guaranteed, len(devices))),
        "coverage_upper_exact": str(Fraction(possible, len(devices))),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path, help="frozen test predictions CSV")
    parser.add_argument("supports", type=Path, help="closed outcome supports CSV")
    parser.add_argument("--roster-sha256", required=True)
    parser.add_argument("--radius", required=True, help="fixed finite decimal or exact fraction")
    args = parser.parse_args(argv)
    try:
        with args.supports.open(encoding="utf-8-sig", newline="") as supports:
            result = audit(args.roster.read_bytes(), args.roster_sha256, supports, args.radius)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
