#!/usr/bin/env python3
"""Compare paired MAE under one bounded offset with frozen signed slot loadings."""

import argparse
from collections import Counter, defaultdict, deque
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path

if __package__:
    from .audit_calibration_reference_support import (
        frozen_references, grouped_reference_intervals, grouped_reference_support, reference_support,
    )
    from .calibrate_device_max import DIGEST, IDENTITY, exact_decimal, keyed_rows
    from .epoch_linkage import read_epoch_linkage
    from .paired_planned_mae import classify
else:
    from audit_calibration_reference_support import (
        frozen_references, grouped_reference_intervals, grouped_reference_support, reference_support,
    )
    from calibrate_device_max import DIGEST, IDENTITY, exact_decimal, keyed_rows
    from epoch_linkage import read_epoch_linkage
    from paired_planned_mae import classify


ROSTER = ("device", "slot", "prediction_a", "prediction_b", "offset_loading")
READINGS = ("device", "slot", "reading")
BOUNDED_ROSTER = (*ROSTER, "residual_bound")
EPOCHS = ("device", "slot", "epoch", "offset_lower", "offset_upper")
MAX_LINKED_CANDIDATES = 250_000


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


    def at_points(self, points):
        """Evaluate sorted queries and slope changes in one forward pass."""
        result = {}
        prior, value, slope = self.low, self.at_low, self.slope
        change = iter(sorted(self.jumps.items()))
        event = next(change, None)
        for point in sorted(points):
            while event is not None and event[0] <= point:
                knot, jump = event
                value += slope * (knot - prior)
                prior = knot
                slope += jump
                event = next(change, None)
            result[point] = value + slope * (point - prior)
        return result


def reference_extrema(lower, upper, support):
    """Assess only component endpoints and knots within closed support."""
    points = {end for interval in support for end in interval}
    components = iter(support)
    lo, hi = next(components)
    for knot in sorted(lower.jumps.keys() | upper.jumps.keys()):
        while knot > hi:
            interval = next(components, None)
            if interval is None:
                break
            lo, hi = interval
        else:
            if lo <= knot:
                points.add(knot)
            continue
        break
    minimum = min((value, x) for x, value in lower.at_points(points).items())
    maximum = min((-value, x) for x, value in upper.at_points(points).items())
    return minimum[0], -maximum[0], {None: [str(minimum[1]), str(maximum[1])]}


def reference_budget_profile(lower, upper, refs, margin):
    """Exact nested extrema and their attaining offset endpoints by fault budget."""
    starts, ends = Counter(), Counter()
    for a, b in refs:
        a, b = max(a, lower.low), min(b, lower.high)
        if a <= b:
            starts[a] += 1
            ends[b] += 1
    # On each open cell the fault count is constant and the losses are
    # affine. Closed endpoints have at least its depth, so they suffice
    # for these continuous extrema (unlike stepwise coverage objectives).
    # If an interior point attains an extremum, either it is a knot or
    # the loss is flat throughout its cell, and both endpoints also attain it.
    knots = {lower.low, lower.high, *starts, *ends, *lower.jumps, *upper.jumps}
    lv, uv = lower.at_points(knots), upper.at_points(knots)
    minimum, maximum = [None] * (len(refs) + 1), [None] * (len(refs) + 1)
    def combine(previous, candidate):
        if previous is None or candidate[0] < previous[0]:
            return candidate
        if candidate[0] == previous[0]:
            return (previous[0], min(previous[1], candidate[1]), max(previous[2], candidate[2]))
        return previous

    depth = 0
    for x in sorted(knots):
        depth += starts[x]
        k = len(refs) - depth
        minimum[k] = combine(minimum[k], (lv[x], x, x))
        maximum[k] = combine(maximum[k], (-uv[x], x, x))
        depth -= ends[x]
    best_lo = best_hi = None
    result = []
    for k, (low, high) in enumerate(zip(minimum, maximum)):
        row = {"max_invalid": k, "status": "EMPTY_REFERENCE_SUPPORT"}
        if low is not None:
            best_lo = combine(best_lo, low)
            best_hi = combine(best_hi, high)
        if best_lo is not None:
            lo, hi = best_lo[0], -best_hi[0]
            row.update(status="FEASIBLE", bounds_exact=[str(lo), str(hi)],
                       decision=classify(lo, hi, margin),
                       witness_offsets_exact=[str(best_lo[1]), str(best_hi[1])],
                       bound_attaining_offset_endpoints_exact=[
                           [str(x) for x in best_lo[1:]],
                           [str(x) for x in best_hi[1:]],
                       ])
        result.append(row)
    return result


def linked_extrema(lower, upper, difference):
    """Extrema at feasible vertices of the clipped two-axis knot rectangles."""
    x_name, y_name = sorted(lower)
    a, b = lower[x_name], lower[y_name]
    x = sorted({a.low, a.high, *a.jumps, *upper[x_name].jumps})
    y = sorted({b.low, b.high, *b.jumps, *upper[y_name].jumps})
    if a.low > b.high + difference or b.low > a.high + difference:
        raise ValueError("linked epoch domains have no feasible offset pair")
    # At most two diagonal edges plus two deque candidates per x knot.
    # Bound linear work, not the size of a Cartesian grid never materialized.
    if 4 * len(x) + 2 * len(y) > MAX_LINKED_CANDIDATES:
        raise ValueError("linked epoch candidate work cap exceeded")
    edges = set()
    for side in {-difference, difference}:
        edges.update((u, u + side) for u in x if b.low <= u + side <= b.high)
        edges.update((v - side, v) for v in y if a.low <= v - side <= a.high)
    x_values = set(x) | {u for u, _ in edges}
    y_values = set(y) | {v for _, v in edges}
    lx, ly = a.at_points(x_values), b.at_points(y_values)
    ux, uy = upper[x_name].at_points(x_values), upper[y_name].at_points(y_values)
    minimum = min(((lx[u] + ly[v], u, v) for u, v in edges), default=None)
    maximum = min(((-ux[u] - uy[v], u, v) for u, v in edges), default=None)
    low_queue, high_queue = deque(), deque()
    next_y = 0
    for u in x:
        while next_y < len(y) and y[next_y] <= u + difference:
            v = y[next_y]
            next_y += 1
            # Retain earlier equal values for the lexicographic witness.
            while low_queue and ly[low_queue[-1]] > ly[v]:
                low_queue.pop()
            while high_queue and uy[high_queue[-1]] < uy[v]:
                high_queue.pop()
            low_queue.append(v)
            high_queue.append(v)
        while low_queue and low_queue[0] < u - difference:
            low_queue.popleft()
        while high_queue and high_queue[0] < u - difference:
            high_queue.popleft()
        if low_queue:
            v, w = low_queue[0], high_queue[0]
            low, high = (lx[u] + ly[v], u, v), (-ux[u] - uy[w], u, w)
            if minimum is None or low < minimum:
                minimum = low
            if maximum is None or high < maximum:
                maximum = high
    return minimum[0], -maximum[0], {
        x_name: [str(minimum[1]), str(maximum[1])],
        y_name: [str(minimum[2]), str(maximum[2])],
    }


def epoch_domains(raw, expected, planned):
    if not DIGEST.fullmatch(expected):
        raise ValueError("expected lowercase 64-digit epoch SHA-256")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("epoch SHA-256 mismatch")
    groups, domains = {}, {}
    stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    for line, key, (epoch, lower, upper) in keyed_rows(stream, EPOCHS, "epochs"):
        if key not in planned:
            raise ValueError(f"{line}: epoch key not in frozen roster {key!r}")
        if not IDENTITY.fullmatch(epoch):
            raise ValueError(f"{line}: invalid epoch identifier")
        lo, hi = exact_decimal(lower, line), exact_decimal(upper, line)
        if lo > hi:
            raise ValueError(f"{line}: epoch offset lower exceeds upper")
        if domains.setdefault(epoch, (lo, hi)) != (lo, hi):
            raise ValueError(f"{line}: conflicting offset domain within one epoch")
        groups[key] = epoch
    if groups.keys() != planned.keys():
        raise ValueError(f"epoch manifest missing slot {min(planned.keys() - groups.keys())!r}")
    return groups, domains


def audit(roster_bytes, expected_hash, readings, offset_low=None, offset_high=None, margin="0",
          *, bounded_residuals=False, epochs_bytes=None, epochs_digest=None,
          max_epoch_difference=None, links_bytes=None, links_digest=None,
          references_bytes=None, references_digest=None, max_invalid=None,
          all_reference_budgets=False, grouped_fault_units=False):
    """Exact A-minus-B equal-device MAE over a common or epoch-partitioned offset."""
    if not DIGEST.fullmatch(expected_hash):
        raise ValueError("expected lowercase 64-digit roster SHA-256")
    digest = hashlib.sha256(roster_bytes).hexdigest()
    if digest != expected_hash:
        raise ValueError("roster SHA-256 mismatch")
    tolerance = exact_decimal(margin, "margin")
    if tolerance < 0:
        raise ValueError("margin must be nonnegative")
    epochs = epochs_bytes is not None
    frozen_refs = references_bytes is not None
    if all_reference_budgets and max_invalid is not None:
        raise ValueError("choose max-invalid or all-reference-budgets, not both")
    if frozen_refs != (references_digest is not None) or frozen_refs != (max_invalid is not None or all_reference_budgets):
        raise ValueError("provide references manifest, its SHA-256, and max-invalid or all-reference-budgets together")
    if grouped_fault_units and not frozen_refs:
        raise ValueError("grouped fault units require a frozen references manifest")
    if frozen_refs and epochs:
        raise ValueError("frozen references require a scalar offset, not epochs")
    frozen_link = links_bytes is not None
    if frozen_link != (links_digest is not None):
        raise ValueError("provide both links manifest and its SHA-256")
    if frozen_link and (not epochs or max_epoch_difference is not None):
        raise ValueError("links manifest requires frozen epochs and replaces maximum epoch difference")
    linked = frozen_link or max_epoch_difference is not None
    if max_epoch_difference is not None:
        difference = exact_decimal(max_epoch_difference, "maximum epoch difference")
        if not epochs or difference < 0:
            raise ValueError("linked mode requires epoch manifest and nonnegative maximum difference")
    if epochs != (epochs_digest is not None):
        raise ValueError("provide both epoch manifest and its SHA-256")
    if epochs:
        if offset_low is not None or offset_high is not None:
            raise ValueError("global offsets and epoch manifest are mutually exclusive")
    elif offset_low is None or offset_high is None:
        raise ValueError("provide both global offset endpoints or a frozen epoch manifest")

    raw = io.StringIO(roster_bytes.decode("utf-8-sig"), newline="")
    pending = {key: tuple(exact_decimal(value, line) for value in cells)
               for line, key, cells in keyed_rows(raw, BOUNDED_ROSTER if bounded_residuals else ROSTER, "roster")}
    if not pending:
        raise ValueError("roster has no test slots")
    slots = len(pending)
    devices = Counter(device for device, _ in pending)

    if epochs:
        groups, domains = epoch_domains(epochs_bytes, epochs_digest, pending)
        if frozen_link:
            epoch_a, epoch_b, difference = read_epoch_linkage(domains, links_bytes, links_digest)
        if linked and len(domains) != 2:
            raise ValueError("linked mode requires exactly two epochs")
    else:
        lo = exact_decimal(offset_low, "offset lower")
        hi = exact_decimal(offset_high, "offset upper")
        if lo > hi:
            raise ValueError("offset lower exceeds upper")
        if frozen_refs:
            if grouped_fault_units:
                refs, permanent = grouped_reference_intervals(references_bytes, references_digest)
            else:
                refs, permanent = frozen_references(references_bytes, references_digest), 0
            if not all_reference_budgets:
                reference_components = (grouped_reference_support((lo, hi), refs, permanent, max_invalid)
                                        if grouped_fault_units else reference_support((lo, hi), refs, max_invalid))
                if not reference_components:
                    raise ValueError("reference constraints leave no feasible common offset")
                hard_domain = lo, hi
                lo, hi = reference_components[0][0], reference_components[-1][1]
        groups, domains = dict.fromkeys(pending), {None: (lo, hi)}
    lower_sweeps = {key: OffsetSweep(*limits) for key, limits in domains.items()}
    upper_sweeps = ({key: OffsetSweep(*limits) for key, limits in domains.items()}
                    if bounded_residuals else lower_sweeps)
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
        epoch = groups[key]
        lo, hi = domains[epoch]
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
        lower_sweeps[epoch].add(a, b, s, z + toward_min, weight)
        if bounded_residuals:
            upper_sweeps[epoch].add(a, b, s, z - toward_min, weight)
    if pending:
        raise ValueError(f"readings missing {len(pending)} frozen slots; first: {min(pending)!r}")

    if all_reference_budgets:
        profile = reference_budget_profile(lower_sweeps[None], upper_sweeps[None], refs, tolerance)
        if permanent:
            profile = ([{"max_invalid": k, "status": "EMPTY_REFERENCE_SUPPORT"} for k in range(permanent)]
                       + [dict(row, max_invalid=row["max_invalid"] + permanent) for row in profile])
        grouped_count = ({
            "failure_unit_count": len(refs) + permanent,
            "internally_inconsistent_failure_unit_count": permanent,
        } if grouped_fault_units else {})
        return {
            "schema_version": 1,
            "contrast": "MAE_A_minus_MAE_B",
            "weighting": "equal_device_then_equal_planned_slot",
            "roster_sha256": digest,
            "references_sha256": references_digest,
            "fault_unit": "failure_unit" if grouped_fault_units else "one_reference_interval_row",
            **grouped_count,
            "bounded_residuals": bounded_residuals,
            "slot_count": slots,
            "device_count": len(devices),
            "margin": str(tolerance),
            "offset_domain_exact": [str(x) for x in domains[None]],
            "minimum_feasible_max_invalid": next(r["max_invalid"] for r in profile if r["status"] == "FEASIBLE"),
            "reference_budget_profile": profile,
        }
    if linked:
        low_total, high_total, witnesses = linked_extrema(lower_sweeps, upper_sweeps, difference)
    elif frozen_refs:
        low_total, high_total, witnesses = reference_extrema(
            lower_sweeps[None], upper_sweeps[None], reference_components)
        hull_low = lower_sweeps[None].extrema()[0][0]
        hull_high = upper_sweeps[None].extrema()[1][0]
    else:
        low_total = high_total = Fraction(0)
        witnesses = {}
        for epoch in sorted(domains):
            minimum, maximum = lower_sweeps[epoch].extrema()
            if bounded_residuals:
                _, maximum = upper_sweeps[epoch].extrema()
            low_total += minimum[0]
            high_total += maximum[0]
            witnesses[epoch] = [str(minimum[1]), str(maximum[1])]
    chosen = "epoch_offset" if epochs else "common_offset"
    assumptions = ("frozen_signed_loading_times_linked_epoch_offsets" if linked else
                   "frozen_signed_loading_times_partitioned_epoch_offsets"
                   if epochs else "frozen_loading_times_one_reference_constrained_common_offset"
                   if frozen_refs else "frozen_loading_times_one_common_offset")
    report = {
        "schema_version": 1,
        "contrast": "MAE_A_minus_MAE_B",
        "weighting": "equal_device_then_equal_planned_slot",
        "assumption": ("target_equals_reading_plus_" + assumptions
                       + ("_plus_slotwise_bounded_residual" if bounded_residuals else "")),
        "roster_sha256": digest,
        "margin": str(tolerance),
        "slot_count": slots,
        "device_count": len(devices),
        f"{chosen}_bounds_exact": [str(low_total), str(high_total)],
        "marginal_box_bounds_exact": [str(box_lo), str(box_hi)],
        f"{chosen}_decision": classify(low_total, high_total, tolerance),
        "marginal_box_decision": classify(box_lo, box_hi, tolerance),
    }
    if epochs:
        report["epoch_sha256"] = epochs_digest
        report["offset_domains_exact"] = {key: list(map(str, val)) for key, val in domains.items()}
        report["epoch_witness_offsets_exact"] = witnesses
        if linked:
            report["max_epoch_difference_exact"] = str(difference)
        if frozen_link:
            report["links_sha256"] = links_digest
            report["linked_epochs"] = [epoch_a, epoch_b]
    else:
        if frozen_refs:
            report["offset_domain_exact"] = list(map(str, hard_domain))
            report["references_sha256"] = references_digest
            report["max_invalid"] = max_invalid
            if grouped_fault_units:
                report["fault_unit"] = "failure_unit"
                report["failure_unit_count"] = len(refs) + permanent
                report["internally_inconsistent_failure_unit_count"] = permanent
            report["offset_support_components_exact"] = [list(map(str, c)) for c in reference_components]
            report["offset_hull_bounds_exact"] = list(map(str, (hull_low, hull_high)))
            report["offset_hull_decision"] = classify(hull_low, hull_high, tolerance)
        else:
            report["offset_domain_exact"] = list(map(str, domains[None]))
        report["witness_offsets_exact"] = witnesses[None]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path, help="frozen model predictions and signed loading per slot")
    parser.add_argument("readings", type=Path, help="one finite instrument reading per planned key")
    parser.add_argument("--roster-sha256", required=True)
    parser.add_argument("--offset-low")
    parser.add_argument("--offset-high")
    parser.add_argument("--references", type=Path, help="frozen calibration reference intervals for scalar offset")
    parser.add_argument("--references-sha256", help="independently recorded reference manifest digest")
    parser.add_argument("--grouped-fault-units", action="store_true",
                        help="count frozen physical failure units, not individual certificate rows")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--max-invalid", type=int, help="external upper bound on invalid reference intervals")
    budget.add_argument("--all-reference-budgets", action="store_true",
                        help="report deterministic decision sensitivity from zero to all reference rows invalid")
    parser.add_argument("--epochs", type=Path, help="frozen per-slot calibration epoch assignment")
    parser.add_argument("--epochs-sha256", help="independently recorded epoch manifest digest")
    linkage = parser.add_mutually_exclusive_group()
    linkage.add_argument("--max-epoch-difference", help="external hard absolute difference for exactly two epochs")
    linkage.add_argument("--links", type=Path, help="hash-pinned hard difference bound for exactly two epochs")
    parser.add_argument("--links-sha256", help="independently recorded link manifest digest")
    parser.add_argument("--margin", default="0", help="nonnegative strict advantage threshold")
    parser.add_argument("--bounded-residuals", action="store_true",
                        help="require an externally justified residual_bound for every frozen slot")
    args = parser.parse_args(argv)
    try:
        with args.readings.open(encoding="utf-8-sig", newline="") as stream:
            report = audit(args.roster.read_bytes(), args.roster_sha256, stream,
                           args.offset_low, args.offset_high, args.margin,
                           bounded_residuals=args.bounded_residuals,
                           epochs_bytes=args.epochs.read_bytes() if args.epochs else None,
                           epochs_digest=args.epochs_sha256,
                           max_epoch_difference=args.max_epoch_difference,
                           links_bytes=args.links.read_bytes() if args.links else None,
                           links_digest=args.links_sha256,
                           references_bytes=args.references.read_bytes() if args.references else None,
                           references_digest=args.references_sha256,
                           max_invalid=args.max_invalid,
                           all_reference_budgets=args.all_reference_budgets,
                           grouped_fault_units=args.grouped_fault_units)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
