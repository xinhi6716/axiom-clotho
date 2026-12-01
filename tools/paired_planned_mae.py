#!/usr/bin/env python3
"""Report exact paired MAE-difference bounds on a SHA-256-pinned CSV roster."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import re

ROSTER = ("device", "slot", "prediction_a", "prediction_b")
TRUTH = ("device", "slot", "status", "value", "lower", "upper")
STATES = ("observed", "interval", "missing", "undefined")
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]{1,3}))?")
IDENTIFIER = re.compile(r"[^\s\x00-\x1f\x7f]{1,200}")


def rows(stream, fields, label):
    reader = csv.reader(stream, strict=True)
    if next(reader, None) != list(fields):
        raise ValueError(f"{label}: expected header {','.join(fields)}")
    for row in reader:
        context = f"{label} line {reader.line_num}"
        if len(row) != len(fields):
            raise ValueError(f"{context}: wrong number of fields")
        device, slot = row[:2]
        if not (IDENTIFIER.fullmatch(device) and IDENTIFIER.fullmatch(slot)):
            raise ValueError(f"{context}: invalid device or slot")
        yield context, (device, slot), row[2:]


def decimal(token, context):
    match = DECIMAL.fullmatch(token) if len(token) <= 80 else None
    if not match or abs(int(match.group(1) or "0")) > 400:
        raise ValueError(f"{context}: expected a finite decimal with exponent in [-400,400]")
    return Fraction(token)


def outcome(a, b, cells, context):
    state, value, lower, upper = cells
    if state == "observed" and value and not (lower or upper):
        y = decimal(value, context)
        delta = abs(a - y) - abs(b - y)
        return state, (delta, delta)
    if state == "interval" and lower and upper and not value:
        lo, hi = decimal(lower, context), decimal(upper, context)
        if lo > hi:
            raise ValueError(f"{context}: lower exceeds upper")
        endpoints = [abs(a - y) - abs(b - y) for y in (lo, hi)]
        return state, (min(endpoints), max(endpoints))
    if state == "missing" and not (value or lower or upper):
        return state, (-abs(a - b), abs(a - b))
    if state == "undefined" and not (value or lower or upper):
        return state, None
    raise ValueError(f"{context}: status and numeric fields do not agree")


def classify(lower, upper, tolerance):
    return (
        "A_BETTER" if upper < -tolerance else
        "B_BETTER" if lower > tolerance else
        "NO_CERTIFIED_ADVANTAGE"
    )


def recovery_plan(outcomes, by_device, lower, upper, tolerance):
    # For each chosen slot the best achievable tightening of either one-sided
    # bound is its entire weighted loss width. Equal costs make the descending
    # prefix optimal at each budget, with deterministic tie-breaking by key.
    widths = []
    for key, (status, pair) in outcomes.items():
        if status in {"interval", "missing"} and pair[0] < pair[1]:
            width = (pair[1] - pair[0]) / (len(by_device) * len(by_device[key[0]]))
            widths.append((width, key))
    widths.sort(key=lambda item: (-item[0], item[1]))
    minimum = {"A": None, "B": None}
    tightened = Fraction(0)
    for k in range(len(widths) + 1):
        if k:
            tightened += widths[k - 1][0]
        if minimum["A"] is None and upper - tightened < -tolerance:
            minimum["A"] = k
        if minimum["B"] is None and lower + tightened > tolerance:
            minimum["B"] = k
        if None not in minimum.values():
            break
    prefix_size = max((k for k in minimum.values() if k is not None), default=0)
    return {
        "informative_slots": len(widths),
        "minimum_favorable_reveals": minimum,
        "favorable_prefix": [
            {"device": key[0], "slot": key[1], "weighted_loss_width_exact": str(width)}
            for width, key in widths[:prefix_size]
        ],
        # A continuous paired loss maps each allowed outcome set onto its
        # entire contrast interval. Independent choices attain their sum.
        "neutral_completion_possible": lower <= tolerance and upper >= -tolerance,
    }


def analyze(roster_bytes, expected_hash, truth, margin="0", *,
            leave_one_device_out=False, exact_recovery_plan=False):
    if not re.fullmatch(r"[a-f0-9]{64}", expected_hash):
        raise ValueError("expected lowercase 64-digit SHA-256")
    digest = hashlib.sha256(roster_bytes).hexdigest()
    if digest != expected_hash:
        raise ValueError("roster SHA-256 mismatch")
    tolerance = decimal(margin, "margin")
    if tolerance < 0:
        raise ValueError("margin must be nonnegative")
    roster = {}
    stream = io.StringIO(roster_bytes.decode("utf-8-sig"), newline="")
    for context, key, (a, b) in rows(stream, ROSTER, "roster"):
        if key in roster:
            raise ValueError(f"{context}: duplicate key {key!r}")
        roster[key] = (decimal(a, context), decimal(b, context))
    if not roster:
        raise ValueError("roster must contain at least one planned slot")

    outcomes = {}
    for context, key, cells in rows(truth, TRUTH, "truth"):
        if key not in roster:
            raise ValueError(f"{context}: outcome key not in roster {key!r}")
        if key in outcomes:
            raise ValueError(f"{context}: duplicate key {key!r}")
        outcomes[key] = outcome(*roster[key], cells, context)
    if roster.keys() != outcomes.keys():
        raise ValueError(f"outcome missing for roster key {min(roster.keys() - outcomes.keys())!r}")

    by_device = defaultdict(list)
    for (device, _), result in outcomes.items():
        by_device[device].append(result)
    counts = Counter()
    lower, upper = Fraction(0), Fraction(0)
    devices = {}
    device_bounds = {}
    device_pairs = {}
    for device, entries in by_device.items():
        local = Counter(state for state, _ in entries)
        devices[device] = {"planned": len(entries), **{s: local[s] for s in STATES}}
        counts.update(local)
        if local["undefined"]:
            device_bounds[device] = None
            continue
        # Keep each device's original planned denominator. The aggregate is
        # undefined if any device is undefined, but other diagnostics remain valid.
        local_lower = sum((pair[0] for _, pair in entries), Fraction(0)) / len(entries)
        local_upper = sum((pair[1] for _, pair in entries), Fraction(0)) / len(entries)
        device_pairs[device] = (local_lower, local_upper)
        device_bounds[device] = [str(local_lower), str(local_upper)]
        lower += local_lower
        upper += local_upper
    if counts["undefined"]:
        interval, decision = None, "ESTIMAND_UNDEFINED"
    else:
        n = len(by_device)
        interval = [str(lower / n), str(upper / n)]
        decision = classify(lower / n, upper / n, tolerance)
    report = {
        "schema_version": 1,
        "contrast": "MAE_A_minus_MAE_B",
        "weighting": "equal_device_then_equal_planned_slot",
        "roster_sha256": digest,
        "margin": str(tolerance),
        "planned_slots": len(roster),
        "coverage": {s: counts[s] for s in STATES},
        "device_coverage": devices,
        "device_bounds_exact": device_bounds,
        "bounds_exact": interval,
        "decision": decision,
    }
    if leave_one_device_out:
        sensitivity = {}
        remaining = len(by_device) - 1
        undefined_devices = len(by_device) - len(device_pairs)
        for device in by_device:
            excluded = device_pairs.get(device)
            if not remaining:
                entry = {"bounds_exact": None, "decision": "EMPTY_SUBROSTER"}
            elif undefined_devices - (excluded is None):
                entry = {"bounds_exact": None, "decision": "ESTIMAND_UNDEFINED"}
            else:
                a, b = excluded or (0, 0)
                lo, hi = (lower - a) / remaining, (upper - b) / remaining
                entry = {"bounds_exact": [str(lo), str(hi)], "decision": classify(lo, hi, tolerance)}
            sensitivity[device] = {"remaining_devices": remaining, **entry}
        report["leave_one_device_out"] = sensitivity
    if exact_recovery_plan:
        report["exact_recovery_plan"] = None if counts["undefined"] else recovery_plan(
            outcomes, by_device, lower / len(by_device), upper / len(by_device), tolerance
        )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path, help="frozen paired predictions CSV")
    parser.add_argument("truth", type=Path, help="one explicit outcome status per roster key")
    parser.add_argument("--roster-sha256", required=True, help="digest recorded when freezing roster")
    parser.add_argument("--margin", default="0", help="nonnegative strict advantage threshold")
    parser.add_argument("--leave-one-device-out", action="store_true",
                        help="report sensitivity on distinct subrosters, not the primary estimand")
    parser.add_argument("--exact-recovery-plan", action="store_true",
                        help="analyze favorable exact same-slot recovery under equal costs")
    args = parser.parse_args(argv)
    try:
        with args.truth.open(encoding="utf-8-sig", newline="") as truth:
            report = analyze(args.roster.read_bytes(), args.roster_sha256, truth, args.margin,
                             leave_one_device_out=args.leave_one_device_out,
                             exact_recovery_plan=args.exact_recovery_plan)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
