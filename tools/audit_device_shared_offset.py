#!/usr/bin/env python3
"""Bound frozen whole-device interval coverage under shared additive calibration offsets."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import hashlib
import io
from itertools import product
import json
from pathlib import Path

if __package__:
    from .audit_calibration_reference_support import (
        frozen_references, grouped_reference_intervals, grouped_reference_support, reference_support,
    )
    from .audit_device_coverage_bounds import _radius
    from .calibrate_device_max import DIGEST, IDENTITY, ROSTER, exact_decimal, keyed_rows
    from .epoch_linkage import read_epoch_linkage
else:
    from audit_calibration_reference_support import (
        frozen_references, grouped_reference_intervals, grouped_reference_support, reference_support,
    )
    from audit_device_coverage_bounds import _radius
    from calibrate_device_max import DIGEST, IDENTITY, ROSTER, exact_decimal, keyed_rows

    from epoch_linkage import read_epoch_linkage


READINGS = ("device", "slot", "reading")
JOINT_WORK_CAP = 1_000_000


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
          residuals_bytes=None, residuals_digest=None, witness_devices=False,
          references_bytes=None, references_digest=None, max_invalid=None,
          grouped_fault_units=False, all_reference_budgets=False):
    """Return sharp empirical bounds when target = reading + the same offset."""
    digest, predictions = _roster(roster_bytes, expected_digest)
    band_radius = _radius(radius)
    low, high = _domain(offset_low, offset_high)
    support = None
    annotation = {}
    if all_reference_budgets and max_invalid is not None:
        raise ValueError("choose max-invalid or all-reference-budgets, not both")
    if all_reference_budgets and witness_devices:
        raise ValueError("all-reference-budgets reports offset witnesses only; use a fixed budget for device IDs")
    supplied = (references_bytes is not None, references_digest is not None,
                max_invalid is not None or all_reference_budgets)
    if grouped_fault_units and not all(supplied):
        raise ValueError("grouped-fault-units requires frozen reference certificates, SHA-256 and a budget mode")
    if any(supplied):
        if not all(supplied):
            raise ValueError("references, SHA-256 and a budget mode must be provided together")
        if grouped_fault_units:
            refs, permanent = grouped_reference_intervals(references_bytes, references_digest)
            if not all_reference_budgets:
                support = grouped_reference_support((low, high), refs, permanent, max_invalid)
            annotation = {
                "fault_count_unit": "failure_unit",
                **({} if all_reference_budgets else {"max_invalid_failure_units": max_invalid}),
                "failure_unit_count": len(refs) + permanent,
                "internally_inconsistent_failure_unit_count": permanent,
            }
        else:
            refs = frozen_references(references_bytes, references_digest)
            permanent = 0
            if not all_reference_budgets:
                support = reference_support((low, high), refs, max_invalid)
                annotation = {"max_invalid_references": max_invalid}
            else:
                annotation = {"fault_count_unit": "reference", "reference_count": len(refs)}
        if not all_reference_budgets and not support:
            raise ValueError("reference certificates give empty offset support")
        annotation.update({
            "references_sha256": references_digest,
            **({} if all_reference_budgets else {
                "offset_support_exact": [[str(a), str(b)] for a, b in support],
            }),
        })
    groups = dict.fromkeys(predictions, None)
    limits = _residual_limits(predictions, residuals_bytes, residuals_digest)
    guaranteed, possible = _device_intervals(
        predictions, readings, band_radius, groups, {None: (low, high)}, limits)
    if limits is not None:
        annotation.update(_residual_annotation(residuals_digest))
    devices = len({device for device, _ in groups})
    if all_reference_budgets:
        profiles = []
        for budget, minimum, maximum in _coverage_budget_profile(
                guaranteed[None], possible[None], low, high, refs, permanent):
            row = {"max_invalid": budget, "status": "FEASIBLE" if minimum else "EMPTY_REFERENCE_SUPPORT"}
            if minimum:
                row.update(
                    covered_device_count_bounds=[minimum[0], maximum[0]],
                    coverage_bounds_exact=[str(Fraction(pair[0], devices)) for pair in (minimum, maximum)],
                    witness_offsets_exact=[str(bound[2]) for bound in (minimum, maximum)],
                    witness_fault_counts=[minimum[1], maximum[1]],
                )
            profiles.append(row)
        annotation["minimum_feasible_max_invalid"] = next(
            row["max_invalid"] for row in profiles if row["status"] == "FEASIBLE")
        annotation["reference_budget_profile"] = profiles
    else:
        minimum, maximum = _coverage_extrema(guaranteed[None], possible[None], low, high, support)
        annotation.update(
            covered_device_count_bounds=[minimum[0], maximum[0]],
            coverage_bounds_exact=[str(Fraction(pair[0], devices)) for pair in (minimum, maximum)],
            witness_offsets_exact=[str(pair[1]) for pair in (minimum, maximum)],
        )
    if witness_devices:
        annotation.update(_witness_devices(
            guaranteed, possible, (minimum[0], {None: minimum[1]}),
            (maximum[0], {None: maximum[1]})))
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
        epoch = groups[key]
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


def _witness_devices(guaranteed, possible, minimum, maximum):
    """Replay the exact offset witness over the intact devices' slot intersections."""
    def devices_at(intervals, witness):
        count, offsets = witness
        covered, failed = set(), set()
        for epoch, by_device in intervals.items():
            for device, (lower, upper) in by_device.items():
                (covered if lower <= offsets[epoch] <= upper else failed).add(device)
        selected = sorted(covered - failed)
        if len(selected) != count:
            raise ValueError("coverage witness does not reproduce the reported count")
        return selected

    return {"witness_devices": {
        "lower_covered_for_all_allowed_residuals": devices_at(guaranteed, minimum),
        "upper_covered_for_some_allowed_residuals": devices_at(possible, maximum),
    }}


def _coverage_extrema(guaranteed, possible, low, high, support=None):
    minimum, maximum = _extrema(guaranteed, low, high, support)
    if guaranteed is not possible:
        _, maximum = _extrema(possible, low, high, support)
    return minimum, maximum


def _extrema(intervals, low, high, support=None):
    # On a knot, both starting and ending closed intervals count. The count is
    # constant between two distinct knots, where a rational midpoint witnesses it.
    events = defaultdict(lambda: [0, 0, 0, 0])
    domains = ((low, high),) if support is None else support
    for a, b in domains:
        events[a][2] += 1
        events[b][3] += 1
    for a, b in intervals.values():
        if a <= b:
            events[a][0] += 1
            events[b][1] += 1
    knots = sorted(events)
    min_pair, max_pair = None, None
    count = inside = 0

    def consider(n, offset):
        nonlocal min_pair, max_pair
        if min_pair is None or n < min_pair[0]:
            min_pair = n, offset
        if max_pair is None or n > max_pair[0]:
            max_pair = n, offset

    for i, offset in enumerate(knots):
        starts, ends, support_starts, support_ends = events[offset]
        count += starts
        inside += support_starts
        if inside:
            consider(count, offset)
        count -= ends
        inside -= support_ends
        if inside and i + 1 < len(knots):
            consider(count, (offset + knots[i + 1]) / 2)

    return min_pair, max_pair


def _coverage_budget_profile(guaranteed, possible, low, high, references, permanent):
    """Exact prefix extrema over attainable closed knots and open cells."""
    events = defaultdict(lambda: [0] * 6)
    events[low]
    events[high]
    for offset, spans in enumerate((guaranteed.values(), possible.values(), references)):
        for a, b in spans:
            a, b = max(a, low), min(b, high)
            if a <= b:
                events[a][2 * offset] += 1
                events[b][2 * offset + 1] += 1
    total = len(references) + permanent
    minima, maxima = [None] * (total + 1), [None] * (total + 1)
    counts = [0, 0, 0]

    def consider(point):
        k = total - counts[2]
        # For equal coverage, prefer an offset that violates fewer certificates
        # or physical failure units; then retain the deterministic offset tie-break.
        minimum, maximum = (counts[0], k, point), (-counts[1], k, point)
        if minima[k] is None or minimum < minima[k]:
            minima[k] = minimum
        if maxima[k] is None or maximum < maxima[k]:
            maxima[k] = maximum

    knots = sorted(events)
    for i, knot in enumerate(knots):
        changes = events[knot]
        for j in range(3):
            counts[j] += changes[2 * j]
        consider(knot)
        for j in range(3):
            counts[j] -= changes[2 * j + 1]
        if i + 1 < len(knots):
            consider((knot + knots[i + 1]) / 2)

    minimum = maximum = None
    for k, (lo, hi) in enumerate(zip(minima, maxima)):
        if lo is not None:
            minimum = lo if minimum is None else min(minimum, lo)
            maximum = hi if maximum is None else min(maximum, hi)
        yield k, minimum, (-maximum[0], maximum[1], maximum[2]) if maximum is not None else None


def _joint_boxes(intervals, domains):
    boxes = defaultdict(dict)
    for epoch, by_device in intervals.items():
        for device, span in by_device.items():
            boxes[device][epoch] = span

    fixed = 0
    constrained = []
    for box in boxes.values():
        if any(a > b for a, b in box.values()):
            continue
        active = {epoch: span for epoch, span in box.items() if span != domains[epoch]}
        if active:
            constrained.append(active)
        else:
            fixed += 1

    # Components share an axis only when a box actually constrains that axis.
    # Full/empty constraints cannot couple otherwise disjoint domains.
    links = defaultdict(list)
    for i, box in enumerate(constrained):
        for epoch in box:
            links[epoch].append(i)

    seen_axes, seen_boxes = set(), set()
    jobs = []
    work = 0
    for epoch in sorted(links):
        if epoch in seen_axes:
            continue
        stack, axes, indices = [epoch], [], []
        seen_axes.add(epoch)
        while stack:
            axis = stack.pop()
            axes.append(axis)
            for i in links[axis]:
                if i in seen_boxes:
                    continue
                seen_boxes.add(i)
                indices.append(i)
                for linked in constrained[i]:
                    if linked not in seen_axes:
                        seen_axes.add(linked)
                        stack.append(linked)

        axes.sort()
        knots = {axis: set(domains[axis]) for axis in axes}
        slot_checks = 0
        for i in indices:
            for axis, span in constrained[i].items():
                knots[axis].update(span)
                slot_checks += 1
        # Charge for both creating the coordinate mapping and the worst-case
        # interval checks. Refuse a product before generating its points.
        cost = len(axes) + slot_checks
        for axis in axes:
            cost *= 2 * len(knots[axis]) - 1
            if work + cost > JOINT_WORK_CAP:
                raise ValueError("exact joint epoch enumeration exceeds work cap")
        work += cost
        jobs.append((axes, knots, indices))

    minima = dict((epoch, span[0]) for epoch, span in domains.items())
    maxima = minima.copy()
    lo = hi = fixed
    for axes, knots, indices in jobs:
        reps = []
        for axis in axes:
            ticks = sorted(knots[axis])
            reps.append(sorted(ticks + [(a + b) / 2 for a, b in zip(ticks, ticks[1:])]))
        minimum, maximum = len(indices) + 1, -1
        for point in product(*reps):
            offset = dict(zip(axes, point))
            count = sum(all(a <= offset[axis] <= b for axis, (a, b) in constrained[i].items())
                        for i in indices)
            if count < minimum:
                minimum = count
                minima.update(offset)
            if count > maximum:
                maximum = count
                maxima.update(offset)
        lo += minimum
        hi += maximum
    return (lo, minima), (hi, maxima)


def _pick_overlap(a, b):
    """Choose a rational point of two intervals with uniform endpoint inclusion."""
    low, high = max(a[0], b[0]), min(a[1], b[1])
    if low < high:
        return (low + high) / 2
    if low == high and all(x < low < y or closed and x <= low <= y
                           for x, y, closed in (a, b)):
        return low
    return None


def _linked_witness(a, b, limit):
    # A closed difference band expands B without closing previously open ends.
    x = _pick_overlap(a, (b[0] - limit, b[1] + limit, b[2]))
    if x is None:
        return None
    y = _pick_overlap(b, (x - limit, x + limit, True))
    assert y is not None
    return x, y


def _linked_boxes(intervals, domains, reference):
    boxes = defaultdict(dict)
    for axis, by_device in intervals.items():
        for device, span in by_device.items():
            boxes[device][axis] = span
    axes, limit = reference[:2], reference[2]
    active = [box for box in boxes.values() if all(a <= b for a, b in box.values())]
    knots = {axis: set(domains[axis]) for axis in axes}
    for box in active:
        for axis, span in box.items():
            knots[axis].update(span)
    if ((2 * len(knots[axes[0]]) - 1) * (2 * len(knots[axes[1]]) - 1)
            * (2 + sum(map(len, active))) > JOINT_WORK_CAP):
        raise ValueError("exact linked epoch enumeration exceeds work cap")
    cells = []
    for axis in axes:
        ticks = sorted(knots[axis])
        cells.append([(v, v, True) for v in ticks]
                     + [(a, b, False) for a, b in zip(ticks, ticks[1:])])
    minimum = maximum = None
    cartesian = [len(boxes) + 1, -1]
    for a, b in product(*cells):
        # Midpoints label cells, but are not necessarily feasible witnesses.
        offsets = dict(zip(axes, ((a[0] + a[1]) / 2, (b[0] + b[1]) / 2)))
        count = sum(all(lo <= offsets[axis] <= hi for axis, (lo, hi) in box.items())
                    for box in active)
        cartesian[0] = min(cartesian[0], count)
        cartesian[1] = max(cartesian[1], count)
        witness = _linked_witness(a, b, limit)
        if witness is None:
            continue
        pair = count, dict(zip(axes, witness))
        if minimum is None or count < minimum[0]:
            minimum = pair
        if maximum is None or count > maximum[0]:
            maximum = pair
    assert minimum is not None and maximum is not None
    return minimum, maximum, cartesian


def audit_epochs(roster_bytes, expected_digest, readings, radius, epochs_bytes, epochs_digest, *,
                 residuals_bytes=None, residuals_digest=None, joint_epochs=False,
                 links_bytes=None, links_digest=None, witness_devices=False):
    """Bound coverage over closed epoch ranges, optionally with frozen linkage."""
    if (links_bytes is None) != (links_digest is None):
        raise ValueError("provide both links and links SHA-256")
    if links_bytes is not None and not joint_epochs:
        raise ValueError("linked epochs require joint-epochs mode")
    digest, predictions = _roster(roster_bytes, expected_digest)
    band_radius = _radius(radius)
    if not DIGEST.fullmatch(epochs_digest) or hashlib.sha256(epochs_bytes).hexdigest() != epochs_digest:
        raise ValueError("epochs SHA-256 mismatch")
    stream = io.StringIO(epochs_bytes.decode("utf-8-sig"), newline="")
    header = ("device", "slot", "epoch", "offset_lower", "offset_upper")
    groups, domains, devices = {}, {}, {}
    unseen = set(predictions)
    for line, key, (epoch, lo, hi) in keyed_rows(stream, header, "epochs"):
        if key not in unseen:
            raise ValueError(f"{line}: epoch key not in frozen roster {key!r}")
        if not IDENTITY.fullmatch(epoch):
            raise ValueError(f"{line}: invalid epoch identifier")
        domain = _domain(lo, hi)
        if domains.setdefault(epoch, domain) != domain:
            raise ValueError(f"{line}: inconsistent offset range for epoch {epoch!r}")
        if devices.setdefault(key[0], epoch) != epoch and not joint_epochs:
            raise ValueError(f"{line}: device {key[0]!r} spans multiple epochs")
        groups[key] = epoch
        unseen.remove(key)
    if unseen:
        raise ValueError(f"epochs missing {len(unseen)} frozen slots; first: {min(unseen)!r}")

    limits = _residual_limits(predictions, residuals_bytes, residuals_digest)
    guaranteed, possible = _device_intervals(predictions, readings, band_radius, groups, domains, limits)
    annotation = (_residual_annotation(residuals_digest) if limits is not None else {})
    if joint_epochs:
        linkage = {}
        if links_bytes is None:
            minimum, maximum = _joint_boxes(guaranteed, domains)
            if possible is not guaranteed:
                _, maximum = _joint_boxes(possible, domains)
            assumption = "intact_devices_joint_cartesian_epoch_offset_ranges"
        else:
            reference = read_epoch_linkage(domains, links_bytes, links_digest)
            minimum, maximum, cartesian = _linked_boxes(guaranteed, domains, reference)
            if possible is not guaranteed:
                _, maximum, outer = _linked_boxes(possible, domains, reference)
                cartesian[1] = outer[1]
            assumption = "intact_devices_two_epochs_with_bounded_offset_difference"
            linkage = {
                "links_sha256": links_digest,
                "linked_epochs": list(reference[:2]),
                "max_offset_difference_exact": str(reference[2]),
                "cartesian_coverage_bounds_exact": [
                    str(Fraction(x, len(devices))) for x in cartesian],
            }
        if witness_devices:
            annotation.update(_witness_devices(guaranteed, possible, minimum, maximum))
        return {
            "schema_version": 1,
            "target": "empirical_fraction_of_frozen_test_devices_covering_all_planned_slots",
            "assumption": assumption,
            **linkage,
            "roster_sha256": digest,
            "epochs_sha256": epochs_digest,
            **annotation,
            "radius_exact": str(band_radius),
            "slot_count": len(predictions),
            "device_count": len(devices),
            "covered_device_count_bounds": [minimum[0], maximum[0]],
            "coverage_bounds_exact": [str(Fraction(pair[0], len(devices))) for pair in (minimum, maximum)],
            "offset_domains_exact": {e: list(map(str, span)) for e, span in domains.items()},
            "witness_offsets_exact": [{e: str(x) for e, x in pair[1].items()}
                                      for pair in (minimum, maximum)],
        }
    totals = [0, 0]
    per_epoch = {}
    for epoch, intervals in guaranteed.items():
        pairs = _coverage_extrema(intervals, possible[epoch], *domains[epoch])
        counts = [pair[0] for pair in pairs]
        for index, count in enumerate(counts):
            totals[index] += count
        evidence = (_witness_devices(
            {epoch: intervals}, {epoch: possible[epoch]},
            *[(n, {epoch: offset}) for n, offset in pairs]) if witness_devices else {})
        per_epoch[epoch] = {
            **evidence,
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
        "device_count": len(devices),
        "covered_device_count_bounds": totals,
        "coverage_bounds_exact": [str(Fraction(x, len(devices))) for x in totals],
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
    parser.add_argument("--references", type=Path, help="frozen scalar reference certificates")
    parser.add_argument("--references-sha256")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--max-invalid", type=int, help="externally justified invalid certificate allowance")
    budget.add_argument("--all-reference-budgets", action="store_true",
                        help="report exact scalar coverage for every invalid-certificate allowance")
    parser.add_argument("--grouped-fault-units", action="store_true",
                        help="count a frozen group as one unit that passes only if all its rows pass")
    parser.add_argument("--epochs", type=Path, help="frozen epoch assignment and offset range CSV")
    parser.add_argument("--epochs-sha256")
    parser.add_argument("--residuals", type=Path, help="frozen symmetric slot residual limits CSV")
    parser.add_argument("--residuals-sha256")
    parser.add_argument("--joint-epochs", action="store_true", help="allow intact devices spanning epochs")
    parser.add_argument("--links", type=Path, help="frozen maximum difference for exactly two epochs")
    parser.add_argument("--links-sha256")
    parser.add_argument("--witness-devices", action="store_true",
                        help="include sorted device IDs counted at each reported offset witness")
    args = parser.parse_args(argv)
    if (args.links is None) != (args.links_sha256 is None):
        parser.error("--links and --links-sha256 must be provided together")
    if args.links is not None and not args.joint_epochs:
        parser.error("--links requires --joint-epochs")
    if args.joint_epochs and args.epochs is None:
        parser.error("--joint-epochs requires --epochs")
    if (args.residuals is None) != (args.residuals_sha256 is None):
        parser.error("--residuals and --residuals-sha256 must be provided together")
    references_requested = (args.references is not None, args.references_sha256 is not None,
                            args.max_invalid is not None or args.all_reference_budgets)
    if (any(references_requested) or args.grouped_fault_units) and (
            not all(references_requested) or args.epochs is not None):
        parser.error("--references, --references-sha256 and a budget mode require scalar offsets and each other")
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
                               args.offset_low, args.offset_high,
                               witness_devices=args.witness_devices,
                               references_bytes=args.references.read_bytes() if args.references else None,
                               references_digest=args.references_sha256, max_invalid=args.max_invalid,
                               grouped_fault_units=args.grouped_fault_units,
                               all_reference_budgets=args.all_reference_budgets,
                               **residuals)
            else:
                report = audit_epochs(roster, args.roster_sha256, readings, args.radius,
                                      args.epochs.read_bytes(), args.epochs_sha256,
                                      joint_epochs=args.joint_epochs,
                                      links_bytes=args.links.read_bytes() if args.links else None,
                                      links_digest=args.links_sha256, witness_devices=args.witness_devices,
                                      **residuals)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
