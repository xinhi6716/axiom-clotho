#!/usr/bin/env python3
"""Bound frozen whole-device interval coverage under shared additive calibration offsets."""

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
    from .calibrate_device_max import DIGEST, IDENTITY, ROSTER, exact_decimal, keyed_rows
else:
    from audit_device_coverage_bounds import _radius
    from calibrate_device_max import DIGEST, IDENTITY, ROSTER, exact_decimal, keyed_rows


READINGS = ("device", "slot", "reading")


def _roster(roster_bytes, expected_digest):
    if not DIGEST.fullmatch(expected_digest):
        raise ValueError("expected lowercase 64-digit roster SHA-256")
    digest = hashlib.sha256(roster_bytes).hexdigest()
    if digest != expected_digest:
        raise ValueError("roster SHA-256 mismatch")
    stream = io.StringIO(roster_bytes.decode("utf-8-sig"), newline="")
    predictions = {key: exact_decimal(p, line) for line, key, (p,) in
                   keyed_rows(stream, ROSTER, "roster")}
    if not predictions:
        raise ValueError("roster has no test slots")
    return digest, predictions


def _domain(offset_low, offset_high):
    low, high = exact_decimal(offset_low, "offset lower"), exact_decimal(offset_high, "offset upper")
    if low > high:
        raise ValueError("offset lower exceeds upper")
    return low, high


def _residual_limits(predictions, residuals_bytes, residuals_digest):
    if residuals_bytes is None and residuals_digest is None:
        return None
    if (residuals_bytes is None or residuals_digest is None
            or not DIGEST.fullmatch(residuals_digest)
            or hashlib.sha256(residuals_bytes).hexdigest() != residuals_digest):
        raise ValueError("residuals SHA-256 mismatch")
    stream = io.StringIO(residuals_bytes.decode("utf-8-sig"), newline="")
    limits = {}
    for line, key, (raw,) in keyed_rows(stream, ("device", "slot", "residual_limit"), "residuals"):
        if key not in predictions:
            raise ValueError(f"{line}: residual key not in frozen roster {key!r}")
        limit = exact_decimal(raw, line)
        if limit < 0:
            raise ValueError(f"{line}: residual limit must be nonnegative")
        limits[key] = limit
    missing = predictions.keys() - limits.keys()
    if missing:
        raise ValueError(f"residuals missing {len(missing)} frozen slots; first: {min(missing)!r}")
    return limits


def audit(roster_bytes, expected_digest, readings, radius, offset_low, offset_high, *,
          residuals_bytes=None, residuals_digest=None):
    """Return sharp empirical bounds when target = reading + the same offset."""
    digest, predictions = _roster(roster_bytes, expected_digest)
    band_radius = _radius(radius)
    low, high = _domain(offset_low, offset_high)
    groups = dict.fromkeys((device for device, _ in predictions), None)
    limits = _residual_limits(predictions, residuals_bytes, residuals_digest)
    guaranteed, possible = _device_intervals(
        predictions, readings, band_radius, groups, {None: (low, high)}, limits)
    minimum, maximum = _coverage_extrema(guaranteed[None], possible[None], low, high)
    annotation = (_residual_annotation(residuals_digest) if limits is not None else {})
    devices = len(groups)
    return {
        "schema_version": 1,
        "target": "empirical_fraction_of_frozen_test_devices_covering_all_planned_slots",
        "assumption": ("one_common_additive_offset_target_equals_reading_plus_offset" if limits is None
                       else "one_common_additive_offset_with_cartesian_slot_residuals"),
        **annotation,
        "roster_sha256": digest,
        "radius_exact": str(band_radius),
        "offset_domain_exact": [str(low), str(high)],
        "slot_count": len(predictions),
        "device_count": devices,
        "covered_device_count_bounds": [minimum[0], maximum[0]],
        "coverage_bounds_exact": [str(Fraction(pair[0], devices)) for pair in (minimum, maximum)],
        "witness_offsets_exact": [str(pair[1]) for pair in (minimum, maximum)],
    }


def _residual_annotation(digest):
    return {
        "residuals_sha256": digest,
        "residual_assumption": "target_equals_reading_plus_offset_plus_slot_residual_cartesian_symmetric_limits",
    }


def _device_intervals(predictions, readings, band_radius, groups, domains, limits):
    pending = predictions.copy()
    guaranteed = defaultdict(dict)
    possible = defaultdict(dict) if limits is not None else guaranteed
    for line, key, (raw,) in keyed_rows(readings, READINGS, "readings"):
        if key not in pending:
            raise ValueError(f"{line}: reading key not in frozen roster {key!r}")
        center = pending.pop(key) - exact_decimal(raw, line)
        epoch = groups[key[0]]
        device = key[0]
        limit = limits[key] if limits is not None else 0
        sides = ((guaranteed[epoch], band_radius - limit),)
        if limits is not None:
            sides += ((possible[epoch], band_radius + limit),)
        for intervals, width in sides:
            a, b = intervals.get(device, domains[epoch])
            # A negative width creates an empty interval even before intersecting.
            intervals[device] = max(a, center - width), min(b, center + width)
    if pending:
        raise ValueError(f"readings missing {len(pending)} frozen slots; first: {min(pending)!r}")

    return guaranteed, possible


def _coverage_extrema(guaranteed, possible, low, high):
    minimum, maximum = _extrema(guaranteed, low, high)
    if guaranteed is not possible:
        _, maximum = _extrema(possible, low, high)
    return minimum, maximum


def _extrema(intervals, low, high):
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

    return min_pair, max_pair


def audit_epochs(roster_bytes, expected_digest, readings, radius, epochs_bytes, epochs_digest, *,
                 residuals_bytes=None, residuals_digest=None):
    """Bound coverage under a Cartesian product of closed epoch-offset ranges."""
    digest, predictions = _roster(roster_bytes, expected_digest)
    band_radius = _radius(radius)
    if not DIGEST.fullmatch(epochs_digest) or hashlib.sha256(epochs_bytes).hexdigest() != epochs_digest:
        raise ValueError("epochs SHA-256 mismatch")
    stream = io.StringIO(epochs_bytes.decode("utf-8-sig"), newline="")
    header = ("device", "slot", "epoch", "offset_lower", "offset_upper")
    groups, domains = {}, {}
    unseen = set(predictions)
    for line, key, (epoch, lo, hi) in keyed_rows(stream, header, "epochs"):
        if key not in unseen:
            raise ValueError(f"{line}: epoch key not in frozen roster {key!r}")
        if not IDENTITY.fullmatch(epoch):
            raise ValueError(f"{line}: invalid epoch identifier")
        domain = _domain(lo, hi)
        if domains.setdefault(epoch, domain) != domain:
            raise ValueError(f"{line}: inconsistent offset range for epoch {epoch!r}")
        if groups.setdefault(key[0], epoch) != epoch:
            raise ValueError(f"{line}: device {key[0]!r} spans multiple epochs")
        unseen.remove(key)
    if unseen:
        raise ValueError(f"epochs missing {len(unseen)} frozen slots; first: {min(unseen)!r}")

    limits = _residual_limits(predictions, residuals_bytes, residuals_digest)
    guaranteed, possible = _device_intervals(predictions, readings, band_radius, groups, domains, limits)
    annotation = (_residual_annotation(residuals_digest) if limits is not None else {})
    totals = [0, 0]
    per_epoch = {}
    for epoch, intervals in guaranteed.items():
        pairs = _coverage_extrema(intervals, possible[epoch], *domains[epoch])
        counts = [pair[0] for pair in pairs]
        for index, count in enumerate(counts):
            totals[index] += count
        per_epoch[epoch] = {
            "offset_domain_exact": [str(x) for x in domains[epoch]],
            "device_count": len(intervals),
            "covered_device_count_bounds": counts,
            "witness_offsets_exact": [str(pair[1]) for pair in pairs],
        }
    return {
        "schema_version": 1,
        "target": "empirical_fraction_of_frozen_test_devices_covering_all_planned_slots",
        "assumption": ("one_additive_offset_per_epoch_cartesian_product_of_epoch_ranges" if limits is None
                       else "one_additive_offset_per_epoch_cartesian_epoch_ranges_and_slot_residuals"),
        "roster_sha256": digest,
        **annotation,
        "epochs_sha256": epochs_digest,
        "radius_exact": str(band_radius),
        "slot_count": len(predictions),
        "device_count": len(groups),
        "covered_device_count_bounds": totals,
        "coverage_bounds_exact": [str(Fraction(x, len(groups))) for x in totals],
        "epochs": per_epoch,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path, help="frozen test predictions CSV")
    parser.add_argument("readings", type=Path, help="one finite instrument reading per key")
    parser.add_argument("--roster-sha256", required=True)
    parser.add_argument("--radius", required=True)
    parser.add_argument("--offset-low")
    parser.add_argument("--offset-high")
    parser.add_argument("--epochs", type=Path, help="frozen epoch assignment and offset range CSV")
    parser.add_argument("--epochs-sha256")
    parser.add_argument("--residuals", type=Path, help="frozen symmetric slot residual limits CSV")
    parser.add_argument("--residuals-sha256")
    args = parser.parse_args(argv)
    if (args.residuals is None) != (args.residuals_sha256 is None):
        parser.error("--residuals and --residuals-sha256 must be provided together")
    if args.epochs is not None:
        if args.epochs_sha256 is None or args.offset_low is not None or args.offset_high is not None:
            parser.error("--epochs requires --epochs-sha256 and replaces --offset-low/--offset-high")
    elif args.epochs_sha256 is not None or args.offset_low is None or args.offset_high is None:
        parser.error("provide either --offset-low and --offset-high or --epochs and --epochs-sha256")
    try:
        with args.readings.open(encoding="utf-8-sig", newline="") as readings:
            roster = args.roster.read_bytes()
            residuals = ({} if args.residuals is None else {
                "residuals_bytes": args.residuals.read_bytes(), "residuals_digest": args.residuals_sha256,
            })
            if args.epochs is None:
                report = audit(roster, args.roster_sha256, readings, args.radius,
                               args.offset_low, args.offset_high, **residuals)
            else:
                report = audit_epochs(roster, args.roster_sha256, readings, args.radius,
                                      args.epochs.read_bytes(), args.epochs_sha256, **residuals)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
