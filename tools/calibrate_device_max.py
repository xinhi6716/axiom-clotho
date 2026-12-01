#!/usr/bin/env python3
"""Calibrate a complete-device split conformal radius from frozen predictions."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import re

ROSTER = ("device", "slot", "prediction")
OUTCOMES = ("device", "slot", "status", "value")
DIGEST = re.compile(r"[a-f0-9]{64}")
IDENTITY = re.compile(r"[^\s\x00-\x1f\x7f]{1,200}")
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]{1,3}))?")


def exact_decimal(token, label):
    match = NUMBER.fullmatch(token) if len(token) <= 80 else None
    if match is None or abs(int(match.group(1) or "0")) > 400:
        raise ValueError(f"{label}: expected finite decimal with exponent in [-400, 400]")
    return Fraction(token)


def keyed_rows(stream, header, label):
    reader = csv.reader(stream, strict=True)
    if next(reader, None) != list(header):
        raise ValueError(f"{label}: expected header {','.join(header)}")
    seen = set()
    for fields in reader:
        line = f"{label} line {reader.line_num}"
        if len(fields) != len(header):
            raise ValueError(f"{line}: wrong number of fields")
        key = tuple(fields[:2])
        if not all(IDENTITY.fullmatch(value) for value in key):
            raise ValueError(f"{line}: invalid device or slot ID")
        if key in seen:
            raise ValueError(f"{line}: duplicate key {key!r}")
        seen.add(key)
        yield line, key, fields[2:]


def calibrate(roster_bytes, expected_digest, outcomes, alpha):
    """Return exact radius or an explicit unbounded result after strict roster audit."""
    if not DIGEST.fullmatch(expected_digest):
        raise ValueError("expected lowercase 64-digit roster SHA-256")
    digest = hashlib.sha256(roster_bytes).hexdigest()
    if digest != expected_digest:
        raise ValueError("roster SHA-256 mismatch")
    alpha = exact_decimal(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")

    predictions = {}
    plan = io.StringIO(roster_bytes.decode("utf-8-sig"), newline="")
    for line, key, (prediction,) in keyed_rows(plan, ROSTER, "roster"):
        predictions[key] = exact_decimal(prediction, line)
    if not predictions:
        raise ValueError("roster has no calibration slots")

    unseen = set(predictions)
    maxima = defaultdict(Fraction)
    for line, key, (status, value) in keyed_rows(outcomes, OUTCOMES, "outcomes"):
        if key not in predictions:
            raise ValueError(f"{line}: outcome key not in frozen roster {key!r}")
        if status != "observed":
            raise ValueError(f"{line}: complete-device calibration requires observed outcomes")
        residual = abs(exact_decimal(value, line) - predictions[key])
        device = key[0]
        maxima[device] = max(maxima[device], residual)
        unseen.remove(key)
    if unseen:
        raise ValueError(f"outcomes missing {len(unseen)} frozen slots; first: {min(unseen)!r}")

    n = len(maxima)
    required = (n + 1) * (1 - alpha)
    rank = -(-required.numerator // required.denominator)
    radius = sorted(maxima.values())[rank - 1] if rank <= n else None
    return {
        "schema_version": 1,
        "score": "maximum_absolute_residual_per_complete_device",
        "target": "marginal_simultaneous_slots_on_one_new_exchangeable_device",
        "roster_sha256": digest,
        "alpha_exact": str(alpha),
        "device_count": n,
        "slot_count": len(predictions),
        "corrected_rank": rank,
        "status": "FINITE_RADIUS" if radius is not None else "NO_FINITE_RADIUS",
        "radius_exact": str(radius) if radius is not None else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path, help="frozen predictions CSV")
    parser.add_argument("outcomes", type=Path, help="complete observed calibration outcomes CSV")
    parser.add_argument("--roster-sha256", required=True, help="SHA-256 saved before outcome receipt")
    parser.add_argument("--alpha", required=True, help="decimal miscoverage in (0,1), such as 0.2")
    args = parser.parse_args(argv)
    try:
        with args.outcomes.open(encoding="utf-8-sig", newline="") as outcomes:
            result = calibrate(args.roster.read_bytes(), args.roster_sha256, outcomes, args.alpha)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
