#!/usr/bin/env python3
"""Audit exact scalar calibration support under a frozen reference fault budget."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from fractions import Fraction
import hashlib
from heapq import heappush, heapreplace
import io
import json
from math import lcm
from pathlib import Path

if __package__:
    from .calibrate_device_max import DIGEST, IDENTITY, exact_decimal
else:
    from calibrate_device_max import DIGEST, IDENTITY, exact_decimal


HEADER = ["reference", "offset_lower", "offset_upper"]
GROUPED_HEADER = ["reference", "failure_unit", "offset_lower", "offset_upper"]


def _frozen_rows(raw, expected_sha256, *, grouped):
    if not isinstance(expected_sha256, str) or not DIGEST.fullmatch(expected_sha256):
        raise ValueError("expected lowercase 64-digit references SHA-256")
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("references SHA-256 mismatch")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = GROUPED_HEADER if grouped else HEADER
    if next(reader, None) != header:
        raise ValueError("references: expected header " + ",".join(header))
    seen, refs = set(), []
    for row in reader:
        label = f"references line {reader.line_num}"
        if len(row) != len(header):
            raise ValueError(f"{label}: wrong number of fields")
        key = row[0]
        unit = row[1] if grouped else key
        lo, hi = row[-2:]
        if not IDENTITY.fullmatch(key) or key in seen:
            raise ValueError(f"{label}: invalid or duplicate reference ID")
        if grouped and not IDENTITY.fullmatch(unit):
            raise ValueError(f"{label}: invalid failure unit ID")
        a, b = exact_decimal(lo, label), exact_decimal(hi, label)
        if a > b:
            raise ValueError(f"{label}: offset lower exceeds upper")
        seen.add(key)
        refs.append((unit, a, b))
    if not refs:
        raise ValueError("references must contain at least one certificate")
    return tuple(refs)


def frozen_references(raw, expected_sha256):
    """Return exact certificate intervals from hash-pinned legacy source bytes."""
    return tuple((lo, hi) for _, lo, hi in _frozen_rows(raw, expected_sha256, grouped=False))


def reference_support(domain, refs, max_invalid):
    """Return canonical closed support, or an empty tuple for conflicting evidence."""
    lo, hi = domain
    if lo > hi:
        raise ValueError("offset lower exceeds upper")
    if type(max_invalid) is not int or not 0 <= max_invalid <= len(refs):
        raise ValueError("max_invalid must be an integer between zero and the reference count")
    if any(a > b for a, b in refs):
        raise ValueError("reference offset lower exceeds upper")
    required = len(refs) - max_invalid
    if required == 0:
        return ((lo, hi),)
    starts, ends = Counter(), Counter()
    for a, b in refs:
        a, b = max(a, lo), min(b, hi)
        if a <= b:
            starts[a] += 1
            ends[b] += 1
    marks = sorted(starts.keys() | ends.keys())
    out = []

    def append(a, b):
        if out and out[-1][1] == a:
            out[-1] = out[-1][0], b
        else:
            out.append((a, b))

    depth = 0
    for i, x in enumerate(marks):
        depth += starts[x]  # Closed point includes all intervals touching it.
        if depth >= required:
            append(x, x)
        depth -= ends[x]
        if depth >= required and i + 1 < len(marks):
            append(x, marks[i + 1])  # Both endpoints satisfy the same threshold.
    return tuple(out)


def _failure_units(rows):
    units = {}
    for unit, lo, hi in rows:
        previous = units.get(unit)
        units[unit] = (max(lo, previous[0]), min(hi, previous[1])) if previous else (lo, hi)
    return units


def _split_units(units):
    good = tuple((lo, hi) for lo, hi in units.values() if lo <= hi)
    return good, len(units) - len(good)


def grouped_reference_intervals(raw, digest):
    """Return consistent interval intersections and the permanent failure count."""
    return _split_units(_failure_units(_frozen_rows(raw, digest, grouped=True)))


def grouped_reference_support(domain, good_intervals, permanently_failed_count, max_invalid):
    """Apply a hard budget over all frozen failure units, including contradictions."""
    if domain[0] > domain[1]:
        raise ValueError("offset lower exceeds upper")
    if type(max_invalid) is not int or not 0 <= max_invalid <= len(good_intervals) + permanently_failed_count:
        raise ValueError("max_invalid must be an integer between zero and the failure unit count")
    if max_invalid < permanently_failed_count:
        return ()
    return reference_support(domain, good_intervals, max_invalid - permanently_failed_count)


def fixed_cohort_centers(domain, units, max_invalid, radius, required_units=()):
    """Centers with one valid frozen cohort over the entire closed neighborhood."""
    lo, hi = domain[0] + radius, domain[1] - radius
    if lo > hi:
        return ()
    eroded = {unit: (a + radius, b - radius) for unit, (a, b) in units.items()}
    if required_units:
        lo = max(lo, *(eroded[unit][0] for unit in required_units))
        hi = min(hi, *(eroded[unit][1] for unit in required_units))
    if lo > hi:
        return ()
    good, failed = _split_units(eroded)
    return grouped_reference_support((lo, hi), good, failed, max_invalid)


def minimum_fixed_cohort_budget(domain, units, radius, required_units=()):
    """Find the least budget and every feasible center at that budget.

    Feasibility is monotone in the budget. Even the all-fail budget does
    not waive the hard domain or a mandatory reference.
    """
    return _minimum_budget(len(units), lambda budget: fixed_cohort_centers(
        domain, units, budget, radius, required_units))


def minimum_pointwise_budget(domain, units, radius, required_units=()):
    """Find a closed neighborhood of least worst-point faults; cohorts may rotate."""
    lo, hi = domain
    if required_units:
        lo = max(lo, *(units[key][0] for key in required_units))
        hi = min(hi, *(units[key][1] for key in required_units))
    if lo + radius > hi - radius:
        return None, ()
    consistent, inconsistent_count = _split_units(units)

    def centers(budget):
        support = grouped_reference_support((lo, hi), consistent, inconsistent_count, budget)
        return _neighborhood_centers(support, radius)

    return _minimum_budget(len(units), centers)


def worst_point_witness(window, units):
    """Return one actual offset of maximal failure, including gaps between endpoints."""
    lo, hi = window
    starts, ends = Counter(), Counter()
    for a, b in units.values():
        a, b = max(a, lo), min(b, hi)
        if a <= b:
            starts[a] += 1
            ends[b] += 1
    marks = sorted(starts.keys() | ends.keys() | {lo, hi})
    depth = 0
    best_depth = len(units) + 1
    witness = lo
    for index, x in enumerate(marks):
        depth += starts[x]
        if depth < best_depth:
            best_depth, witness = depth, x
        depth -= ends[x]
        if index + 1 < len(marks) and depth < best_depth:
            best_depth, witness = depth, (x + marks[index + 1]) / 2
    failed = sorted(key for key, (a, b) in units.items() if not a <= witness <= b)
    return witness, failed


def _neighborhood_centers(support, radius):
    # Erode connected components individually. Eroding the hull hides impossible offsets.
    return tuple((a + radius, b - radius) for a, b in support if b - a >= 2 * radius)


def _minimum_budget(unit_count, centers):
    lo, hi = 0, unit_count
    support = centers(hi)
    if not support:
        return None, ()
    while lo < hi:
        mid = (lo + hi) // 2
        candidate = centers(mid)
        if candidate:
            support = candidate
            hi = mid
        else:
            lo = mid + 1
    return lo, support


def widest_fixed_cohort_window(domain, units, max_invalid, required_units=()):
    """Return one widest common window, with ties broken by lower offset."""
    lo, hi = domain
    if required_units:
        lo = max(lo, *(units[key][0] for key in required_units))
        hi = min(hi, *(units[key][1] for key in required_units))
    if lo > hi:
        return None
    required = len(units) - max_invalid
    if required == 0:
        return lo, hi

    # At a candidate left endpoint, the required-th largest right
    # endpoint is the farthest any required-size cohort can extend.
    # A feasible optimum can start at the latest clipped start of its cohort.
    clipped = ((max(lo, a), min(hi, b)) for a, b in units.values())
    rights = []
    best = None
    for a, b in sorted((a, b) for a, b in clipped if a <= b):
        if len(rights) < required:
            heappush(rights, b)
        elif b > rights[0]:
            heapreplace(rights, b)
        if len(rights) == required and rights[0] >= a:
            width = rights[0] - a
            if best is None or width > best[1] - best[0]:
                best = a, rights[0]
    return best


def window_receipt(window):
    if window is None:
        return None
    a, b = window
    return {
        "window_exact": [str(a), str(b)],
        "center_exact": str((a + b) / 2),
        "radius_exact": str((b - a) / 2),
    }


def quarantine_counterfactual(domain, units, max_invalid, required_units, key, *, radius=None, probe=None):
    """Force one frozen unit to fail without dropping it from the denominator."""
    if key not in units:
        raise ValueError(f"unknown quarantine reference or failure unit ID: {key}")
    altered = dict(units)
    altered[key] = (domain[1], domain[0] - 1)  # Empty intersection, counted once.
    scalar = fixed_cohort_centers(domain, altered, max_invalid, 0, required_units)

    def serialize(intervals):
        return [list(map(str, piece)) for piece in intervals]

    def contains(intervals):
        return any(a <= probe <= b for a, b in intervals)

    report = {"quarantined_id": key, "offset_support_exact": serialize(scalar),
              "mandatory_anchor_quarantined": key in required_units}
    if probe is not None:
        report["probe_admissible"] = contains(scalar)
    if radius is not None:
        pointwise = _neighborhood_centers(scalar, radius)
        fixed = fixed_cohort_centers(domain, altered, max_invalid, radius, required_units)
        report.update({"pointwise_center_support_exact": serialize(pointwise),
                       "fixed_cohort_center_support_exact": serialize(fixed)})
        if probe is not None:
            report["probe_pointwise_admissible"] = contains(pointwise)
            report["probe_fixed_cohort_admissible"] = contains(fixed)
    return report


def robust_quarantine_centers(domain, units, max_invalid, required_units, candidates, count, radius=0):
    """Find centers admissible after every quarantine of at most count candidates."""
    if count and set(required_units).intersection(candidates):
        return ()
    lo, hi = domain[0] + radius, domain[1] - radius
    if required_units:
        lo = max(lo, *(units[key][0] + radius for key in required_units))
        hi = min(hi, *(units[key][1] - radius for key in required_units))
    if lo > hi:
        return ()
    base, ordinary = [], []
    for key, (a, b) in units.items():
        if a + radius <= b - radius:
            interval = (a + radius, b - radius)
            base.append(interval)
            if key not in candidates:
                ordinary.append(interval)
    required = len(units) - max_invalid

    def covers(intervals, threshold):
        return reference_support((lo, hi), intervals, len(intervals) - threshold) if threshold <= len(intervals) else ()

    # If o ordinary and c candidate units cover the center, worst-case
    # surviving coverage is o + max(0, c - count) = max(o, o+c-count).
    # The original denominator and required coverage remain unchanged.
    support = sorted((*covers(ordinary, required), *covers(base, required + count)))
    out = []
    for a, b in support:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return tuple(out)


def robust_quarantine_counterfactual(domain, units, max_invalid, required_units, candidates, count,
                                     *, radius=None, probe=None):
    selected = frozenset(candidates)
    if len(selected) != len(candidates):
        raise ValueError("duplicate quarantine candidate ID")
    if selected - units.keys():
        raise ValueError(f"unknown quarantine candidate ID: {min(selected - units.keys())}")
    if type(count) is not int or not 0 <= count <= len(selected):
        raise ValueError("quarantine set count must be between zero and the candidate count")

    def result(support):
        return [list(map(str, piece)) for piece in support]

    def contains(support):
        return any(a <= probe <= b for a, b in support)

    scalar = robust_quarantine_centers(domain, units, max_invalid, required_units, selected, count)
    report = {"candidate_ids": sorted(selected), "max_quarantined": count,
              "offset_support_exact": result(scalar)}
    if probe is not None:
        report["probe_admissible"] = contains(scalar)
    if radius is not None:
        pointwise = _neighborhood_centers(scalar, radius)
        fixed = robust_quarantine_centers(domain, units, max_invalid, required_units, selected, count, radius)
        report.update({"pointwise_center_support_exact": result(pointwise),
                       "fixed_cohort_center_support_exact": result(fixed)})
        if probe is not None:
            report.update({"probe_pointwise_admissible": contains(pointwise),
                           "probe_fixed_cohort_admissible": contains(fixed)})
    return report


def frozen_quarantine_scenarios(raw, expected_sha256, units):
    """Parse declared correlated alternatives, without treating them as independent."""
    if not isinstance(expected_sha256, str) or not DIGEST.fullmatch(expected_sha256):
        raise ValueError("expected lowercase 64-digit quarantine scenarios SHA-256")
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("quarantine scenarios SHA-256 mismatch")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != ["scenario", "failure_id"]:
        raise ValueError("quarantine scenarios: expected header scenario,failure_id")
    scenarios = {}
    for row in reader:
        label = f"quarantine scenarios line {reader.line_num}"
        if len(row) != 2 or not IDENTITY.fullmatch(row[0]) or row[1] not in units:
            raise ValueError(f"{label}: invalid scenario or unknown frozen failure ID")
        key, member = row
        members = scenarios.setdefault(key, set())
        if member in members:
            raise ValueError(f"{label}: duplicate scenario and failure ID pair")
        members.add(member)
    if not scenarios:
        raise ValueError("quarantine scenarios must name at least one scenario")
    return scenarios


def intersect_support(left, right):
    """Intersect two sorted, disjoint unions of closed exact intervals."""
    i = j = 0
    result = []
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if max(a, c) <= min(b, d):
            result.append((max(a, c), min(b, d)))
        i += b <= d
        j += d <= b
    return tuple(result)


def quarantine_window_witness(domain, units, max_invalid, required_units, window):
    """Certify the fault cost at a declared closed window, not an optimized center."""
    lo, hi = window
    in_domain = domain[0] <= lo <= hi <= domain[1]
    fixed_failed = sorted(key for key, (a, b) in units.items() if not a <= lo <= hi <= b)
    missing_required = sorted(set(required_units).intersection(fixed_failed))
    at, point_failed = worst_point_witness(window, units)

    def gate(failed):
        count = len(failed)
        return {
            "failed_ids": failed,
            "failure_count": count,
            # Extra allowance cannot repair a mandatory unit or a hard-domain violation.
            "additional_invalid_needed": (
                max(0, count - max_invalid) if in_domain and not missing_required else None),
            "admissible": in_domain and not missing_required and count <= max_invalid,
        }

    return {
        "in_hard_domain": in_domain,
        "failed_required_ids_over_window": missing_required,
        "pointwise_worst_point": {"offset_exact": str(at), **gate(point_failed)},
        "fixed_cohort": gate(fixed_failed),
    }


def scenario_quarantine_counterfactual(domain, units, max_invalid, required_units, scenarios,
                                       digest, *, radius=None, probe=None):
    """Find common support when each pinned block is considered one alternative."""
    scalar = (domain,)
    fixed = (domain,)
    rejected = []
    probe_cases = {}
    for name, members in sorted(scenarios.items()):
        altered = dict(units)
        for member in members:
            # A forced failure still spends the original allowance.
            altered[member] = (domain[1], domain[0] - 1)
        one = fixed_cohort_centers(domain, altered, max_invalid, 0, required_units)
        scalar = intersect_support(scalar, one)
        if probe is not None:
            if not any(a <= probe <= b for a, b in one):
                rejected.append(name)
            reach = 0 if radius is None else radius
            probe_cases[name] = quarantine_window_witness(
                domain, altered, max_invalid, required_units, (probe - reach, probe + reach))
        if radius is not None:
            one_fixed = fixed_cohort_centers(domain, altered, max_invalid, radius, required_units)
            fixed = intersect_support(fixed, one_fixed)

    def serial(pieces):
        return [list(map(str, pair)) for pair in pieces]

    result = {
        "scenarios_sha256": digest,
        "scenarios": {name: sorted(members) for name, members in sorted(scenarios.items())},
        "offset_support_exact": serial(scalar),
    }
    if probe is not None:
        result["probe_admissible"] = not rejected
        result["probe_rejected_scenarios"] = rejected
        reach = 0 if radius is None else radius
        result["probe_scenario_witness"] = {
            "window_exact": [str(probe - reach), str(probe + reach)],
            "by_scenario": probe_cases,
        }
    if radius is not None:
        pointwise = _neighborhood_centers(scalar, radius)
        result.update({"pointwise_center_support_exact": serial(pointwise),
                       "fixed_cohort_center_support_exact": serial(fixed)})
        if probe is not None:
            result.update({"probe_pointwise_admissible": any(a <= probe <= b for a, b in pointwise),
                           "probe_fixed_cohort_admissible": any(a <= probe <= b for a, b in fixed)})
    return result


def minimum_scenario_fault_budget(domain, units, required_units, scenarios, radius, max_invalid):
    """Minimax allowance at one center fixed before the scenario is known."""
    # Empty intersections preserve the original roster and consume one fault each.
    altered_rosters = [{key: ((domain[1], domain[0] - 1) if key in members else interval)
                       for key, interval in units.items()}
                       for members in scenarios.values()]
    possible = {}
    for mode in ("pointwise", "fixed_cohort"):
        def centers(budget):
            shared = (domain,)
            for altered in altered_rosters:
                if mode == "pointwise":
                    scalar = fixed_cohort_centers(domain, altered, budget, 0, required_units)
                    window_centers = _neighborhood_centers(scalar, radius)
                else:
                    window_centers = fixed_cohort_centers(domain, altered, budget, radius, required_units)
                shared = intersect_support(shared, window_centers)
                if not shared:
                    break
            return shared
        minimum, optimal = _minimum_budget(len(units), centers)
        possible[mode] = {
            "minimum_invalid": minimum,
            "additional_invalid_needed": None if minimum is None else max(0, minimum - max_invalid),
            "center_support_exact": [list(map(str, bounds)) for bounds in optimal],
        }
    return possible


def frozen_probe_grid(raw, digest):
    """Hash-pin the executable offsets; aliases of one exact offset are invalid."""
    if (not isinstance(digest, str) or not DIGEST.fullmatch(digest)
            or hashlib.sha256(raw).hexdigest() != digest):
        raise ValueError("probe grid SHA-256 invalid or mismatched")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, None)
    if header not in (["offset"], ["offset", "reservation"]):
        raise ValueError("probe grid: expected header offset or offset,reservation")
    mandatory = set()
    values = set()
    for row in reader:
        if len(row) != len(header):
            raise ValueError(f"probe grid line {reader.line_num}: wrong column count")
        if len(header) == 2 and row[1] not in ("mandatory", "optional"):
            raise ValueError(f"probe grid line {reader.line_num}: invalid reservation")
        value = exact_decimal(row[0], "probe grid offset")
        if value in values:
            raise ValueError("duplicate exact probe grid offset")
        values.add(value)
        if len(header) == 2 and row[1] == "mandatory":
            mandatory.add(value)
    if not values:
        raise ValueError("probe grid is empty")
    return sorted(values), sorted(mandatory), len(header) == 2


def minimum_probe_cover(support, grid, distance, *, admissible_support=None):
    """Minimum closed equal-radius cover, choosing only admissible probe centers."""
    admitted = support if admissible_support is None else admissible_support
    active = [x for x in sorted(grid) if any(lo <= x <= hi for lo, hi in admitted)]
    selected, stopped = _greedy_probe_cover(support, active, distance)
    return active, selected, stopped


def _greedy_probe_cover(support, active, distance):
    """Cover sorted components with sorted, pre-admitted centers."""
    selected = []
    reach = None
    for lo, hi in support:
        frontier = lo if reach is None else max(lo, reach)
        if reach is not None and reach >= hi:
            continue
        while True:
            # Exchange principle: of all intervals that contain the first
            # uncovered boundary, take the one reaching farthest right.
            i = bisect_right(active, frontier + distance) - 1
            if i < 0 or active[i] + distance < frontier or (
                    active[i] + distance == frontier and frontier < hi):
                # No interval can cover the point or advance into the component.
                return None, frontier
            x = active[i]
            selected.append(x)
            reach = x + distance
            if reach >= hi:
                break
            frontier = reach
    return selected, None


def residual_probe_support(support, mandatory, distance):
    """Closure of target minus reserved coverage; interval windows are closed."""
    windows = []
    for x in sorted(mandatory):
        lo, hi = x - distance, x + distance
        if windows and windows[-1][1] >= lo:
            windows[-1] = (windows[-1][0], hi)
        else:
            windows.append((lo, hi))
    residual = []
    for lo, hi in support:
        frontier = lo
        for a, b in windows:
            if b < frontier:
                continue
            if a > hi:
                break
            if a > frontier:
                residual.append((frontier, a))
            if b >= hi:
                frontier = None
                break
            frontier = b
        if frontier is not None:
            residual.append((frontier, hi))
    # A reserved point at radius zero splits a nondegenerate component, but
    # its closure is still the original component. Greedy allows adjacent pieces.
    return residual


def minimum_probe_distance(support, admissible, mandatory, max_total):
    """Minimax distance on a fixed union with an already filtered grid."""
    if not support or not admissible or max_total < max(1, len(mandatory)):
        return None, None
    scale = 2 * lcm(*(x.denominator for piece in support for x in piece),
                    *(x.denominator for x in admissible))
    # The nearest-probe distance achieves a maximum at an endpoint or
    # at the bisector of adjacent selected probes inside a component.
    # Twice the common denominator therefore represents every optimum.
    # Search that integer lattice, not floating tolerances or subsets.
    target = [(int(a * scale), int(b * scale)) for a, b in support]
    reserved_set = set(mandatory)
    reserved = sorted(int(x * scale) for x in reserved_set)
    optional = sorted(int(x * scale) for x in admissible if x not in reserved_set)
    anchor = reserved[0] if reserved else optional[0]
    lo, hi = -1, max(abs(x - anchor) for piece in target for x in piece)

    def plan(step):
        additions, _ = _greedy_probe_cover(
            residual_probe_support(target, reserved, step), optional, step)
        if additions is None or len(additions) + len(reserved) > max_total:
            return None
        return additions

    while hi - lo > 1:
        mid = (hi + lo) // 2
        if plan(mid) is None:
            lo = mid
        else:
            hi = mid
    return Fraction(hi, scale), [Fraction(x, scale) for x in sorted(reserved + plan(hi))]


def worst_after_single_probe_loss(support, reserved):
    """Exact maximum distance and witness for a fixed schedule after any one loss."""
    if not support or len(reserved) < 2:
        return None
    centers = sorted(map(Fraction, reserved))
    starts = [a for a, _ in support]
    candidates = {p for component in support for p in component}
    # Surviving adjacent centers were either originally adjacent or
    # separated by exactly the deleted center. Endpoints plus their
    # in-domain Voronoi boundaries contain every scenario maximum.
    for gap in (1, 2):
        for left, right in zip(centers, centers[gap:]):
            p = (left + right) / 2
            i = bisect_right(starts, p) - 1
            if i >= 0 and p <= support[i][1]:
                candidates.add(p)
    worst = None
    for p in candidates:
        pos = bisect_right(centers, p)
        near = sorted((abs(p - x), x) for x in centers[max(0, pos-2):pos+2])
        # Deleting a nearest center maximizes the distance at p. Use
        # deterministic tie breaks for both the lost center and witness.
        row = (near[1][0], p, near[0][1], near[1][1])
        if worst is None or (-row[0], *row[1:]) < (-worst[0], *worst[1:]):
            worst = row
    return worst


def frozen_probe_sources(raw, digest, mandatory):
    if (not isinstance(digest, str) or not DIGEST.fullmatch(digest)
            or hashlib.sha256(raw).hexdigest() != digest):
        raise ValueError("probe source groups SHA-256 invalid or mismatched")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != ["source_id", "offset"]:
        raise ValueError("probe source groups: expected header source_id,offset")
    group_at = {}
    required = set(mandatory)
    for row in reader:
        if len(row) != 2 or not IDENTITY.fullmatch(row[0]):
            raise ValueError(f"probe source groups line {reader.line_num}: invalid source or record")
        x = exact_decimal(row[1], "probe source offset")
        if x not in required or x in group_at:
            raise ValueError("probe source groups must map each mandatory offset exactly once")
        group_at[x] = row[0]
    missing = required - group_at.keys()
    if missing:
        raise ValueError(f"probe source groups missing mandatory offset: {min(missing)}")
    return group_at


def frozen_probe_source_costs(raw, digest, groups, *, cost_column="loss_cost"):
    """Read one strictly positive additive loss cost per declared source."""
    if (not isinstance(digest, str) or not DIGEST.fullmatch(digest)
            or hashlib.sha256(raw).hexdigest() != digest):
        raise ValueError("probe source costs SHA-256 invalid or mismatched")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != ["source_id", cost_column]:
        raise ValueError(f"probe source costs: expected header source_id,{cost_column}")
    costs = {}
    for row in reader:
        if len(row) != 2 or row[0] not in groups or row[0] in costs:
            raise ValueError(f"probe source costs line {reader.line_num}: unexpected or duplicate source")
        cost = exact_decimal(row[1], f"probe source {cost_column}")
        if cost <= 0:
            raise ValueError(f"probe source {cost_column} must be strictly positive")
        costs[row[0]] = cost
    if costs.keys() != groups:
        raise ValueError("probe source costs must list every mandatory source")
    return costs


def frozen_probe_source_outage(raw, digest, groups):
    """Read the exact declared outage; header alone explicitly replaying no loss."""
    if (not isinstance(digest, str) or not DIGEST.fullmatch(digest)
            or hashlib.sha256(raw).hexdigest() != digest):
        raise ValueError("probe source outage SHA-256 invalid or mismatched")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != ["source_id"]:
        raise ValueError("probe source outage: expected header source_id")
    failed = set()
    for row in reader:
        if len(row) != 1 or row[0] not in groups or row[0] in failed:
            raise ValueError(f"probe source outage line {reader.line_num}: unexpected or duplicate source")
        failed.add(row[0])
    return failed


def uncovered_after_named_probe_source_loss(support, group_at, distance, failed):
    """Subtract closed surviving probe neighborhoods from closed target pieces."""
    coverage = []
    for center in sorted(p for p, source in group_at.items() if source not in failed):
        lo, hi = center-distance, center+distance
        if coverage and lo <= coverage[-1][1]:
            coverage[-1] = coverage[-1][0], hi
        else:
            coverage.append((lo, hi))
    highs = [hi for _, hi in coverage]
    uncovered = []
    for lo, hi in support:
        cursor, left_closed = lo, True
        i = bisect_left(highs, lo)
        while i < len(coverage):
            a, b = coverage[i]
            if a > hi:
                break
            if a > cursor:
                uncovered.append((cursor, a, left_closed, False))
            cursor, left_closed = b, False
            if cursor >= hi:
                break
            i += 1
        if cursor < hi or (cursor == hi and left_closed):
            uncovered.append((cursor, hi, left_closed, True))
    return uncovered


def minimum_named_probe_source_restoration(support, group_at, distance, failed, costs):
    """Cheapest whole-source restoration under declared additive case costs.

    Evaluate only fixed-roster closed-radius coverage. The search is bounded and
    exact; ties use the lexicographically first sorted roster of restored IDs.
    """
    groups = set(group_at.values())
    if not failed <= groups or costs.keys() != groups or any(v <= 0 for v in costs.values()):
        raise ValueError("restoration requires known failed sources and complete positive costs")
    if len(failed) > 12 or len(group_at) > 256 or len(support) > 256:
        raise ValueError("exact restoration limited to 12 failed sources, 256 probes and 256 target pieces")
    nominal_gap = uncovered_after_named_probe_source_loss(support, group_at, distance, set())
    if nominal_gap:
        lo, hi, closed, _ = nominal_gap[0]
        return None, (), lo if closed else (lo + hi) / 2
    ordered = sorted(failed)
    best = (sum(costs[g] for g in ordered), tuple(ordered))
    for bits in range(1 << len(ordered)):
        chosen = tuple(g for i, g in enumerate(ordered) if bits & (1 << i))
        candidate = (sum((costs[g] for g in chosen), Fraction(0)), chosen)
        if candidate >= best:
            continue
        if not uncovered_after_named_probe_source_loss(support, group_at, distance, failed - set(chosen)):
            best = candidate
            if not chosen:
                break   # All declared costs strictly positive.
    return best[0], best[1], None


def worst_after_one_probe_source_loss(support, group_at):
    """Examine endpoints and possible surviving Voronoi boundaries exactly."""
    if not support or len(set(group_at.values())) < 2:
        return None
    centers = sorted(map(Fraction, group_at))
    n = len(centers)
    starts = [a for a, _ in support]
    candidates = {p for pair in support for p in map(Fraction, pair)}

    def add_midpoint(x, y):
        p = (x + y) / 2
        i = bisect_right(starts, p) - 1
        if i >= 0 and p <= support[i][1]:
            candidates.add(p)

    for j in range(n - 1):
        add_midpoint(centers[j], centers[j + 1])
    groups = [group_at[x] for x in centers]
    boundaries = [None] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and groups[j] == groups[i]:
            j += 1
        # A new adjacent surviving pair can only bridge one whole run.
        if i and j < n:
            add_midpoint(centers[i - 1], centers[j])
        boundaries[i:j] = [(i, j)] * (j - i)
        i = j

    def near(p, indices):
        return min((abs(centers[j] - p), centers[j], j) for j in indices if 0 <= j < n)

    worst = None
    for p in candidates:
        i = bisect_right(centers, p)
        _, _, nearest_i = near(p, (i - 1, i))
        first, after = boundaries[nearest_i]
        # Removing any *other* source leaves the original nearest probe.
        # The nearest different source is on either side of this run.
        distance, survivor, _ = near(p, (first - 1, after))
        row = (distance, p, groups[nearest_i], survivor)
        if worst is None or (-row[0], *row[1:]) < (-worst[0], *worst[1:]):
            worst = row
    return worst


def repair_with_independent_source(support, group_at, optional, distance):
    """Minimum additions assigned to one genuinely independent new source."""
    nominal_gap = residual_probe_support(support, group_at, distance)
    if nominal_gap:
        # A loss of the proposed source leaves precisely the old roster.
        return "NOMINAL_BASELINE_UNCOVERED", None, nominal_gap[0][0]
    deficits = []
    for group in set(group_at.values()):
        surviving = [x for x, g in group_at.items() if g != group]
        deficits.extend(residual_probe_support(support, surviving, distance))
    union = []
    for lo, hi in sorted(deficits):
        if union and union[-1][1] >= lo:
            union[-1] = (union[-1][0], max(union[-1][1], hi))
        else:
            union.append((lo, hi))
    added, frontier = _greedy_probe_cover(union, sorted(optional), distance)
    return ("NO_GRID_REPAIR", None, frontier) if added is None else (
        "REPAIR_AVAILABLE" if added else "ALREADY_REDUNDANT", added, None)


def minimum_probe_source_coverage(support, group_at, distance):
    """Exact minimum number of distinct covering sources on closed target support."""
    return _minimum_probe_source_cost(support, group_at, distance, None)


def minimum_probe_source_failure_cost(support, group_at, distance, costs):
    """Smallest additive source loss cost sufficient to break closed-distance coverage.

    Coverage holds after every loss set with total declared cost strictly below
    this threshold. Equality breaks it at the returned witness. This is a
    deterministic fault model, not a probability or evidence of independence.
    """
    if costs.keys() != set(group_at.values()) or any(cost <= 0 for cost in costs.values()):
        raise ValueError("strictly positive loss costs required for every declared source")
    return _minimum_probe_source_cost(support, group_at, distance, costs)


def _minimum_probe_source_cost(support, group_at, distance, costs):
    if not support:
        return None
    starts, ends = {}, {}
    enters, leaves = Counter(), Counter()
    for x, group in group_at.items():
        starts.setdefault(x-distance, []).append(group)
        ends.setdefault(x+distance, []).append(group)
    for lo, hi in support:
        enters[lo] += 1
        leaves[hi] += 1
    events = sorted(starts.keys() | ends.keys() | enters.keys() | leaves.keys())
    counts, open_targets, best, cost = Counter(), 0, None, 0

    def check(x):
        nonlocal best
        if open_targets and (best is None or cost < best[0]):
            best = cost, x

    for i, x in enumerate(events):
        open_targets += enters[x]
        for group in starts.get(x, ()):
            if not counts[group]:
                cost += 1 if costs is None else costs[group]
            counts[group] += 1
        check(x)
        for group in ends.get(x, ()):
            counts[group] -= 1
            if not counts[group]:
                cost -= 1 if costs is None else costs[group]
                del counts[group]
        open_targets -= leaves[x]
        if open_targets and i+1 < len(events):
            check((Fraction(x)+events[i+1])/2)
    n, witness = best
    covering = sorted({g for x, g in group_at.items() if abs(x-witness) <= distance})
    return n, witness, covering


def single_source_exposure_ledger(support, group_at, distance):
    """Exact newly uncovered offset width and isolated points per coherent outage.

    At a target location with exactly one covering source, losing that source
    exposes the location. A location with no cover is a nominal gap; locations
    with multiple sources survive any single outage. Closed probe endpoints
    and disconnected/point targets are counted before processing exits.
    """
    if distance < 0:
        raise ValueError("probe distance must be nonnegative")
    starts, ends = {}, {}
    enters, leaves = Counter(), Counter()
    for x, group in group_at.items():
        starts.setdefault(x - distance, []).append(group)
        ends.setdefault(x + distance, []).append(group)
    for lo, hi in support:
        enters[lo] += 1
        leaves[hi] += 1
    events = sorted(starts.keys() | ends.keys() | enters.keys() | leaves.keys())
    nominal = object()
    entries = {group: [0, 0, None] for group in sorted(set(group_at.values()))}
    entries[nominal] = [0, 0, None]
    counts, open_targets = Counter(), 0
    left_key, total_width = None, 0

    def category():
        if not open_targets or len(counts) > 1:
            return None
        return next(iter(counts)) if counts else nominal

    for i, x in enumerate(events):
        open_targets += enters[x]
        counts.update(starts.get(x, ()))
        point_key = category()
        for group in ends.get(x, ()):
            counts[group] -= 1
            if not counts[group]:
                del counts[group]
        open_targets -= leaves[x]
        right_key = category()
        if point_key is not None:
            entry = entries[point_key]
            if entry[2] is None:
                entry[2] = x
            if point_key != left_key and point_key != right_key:
                entry[1] += 1
        if i + 1 < len(events) and open_targets:
            y = events[i+1]
            total_width += y-x
            if right_key is not None:
                entry = entries[right_key]
                entry[0] += y-x
                if entry[2] is None:
                    entry[2] = (x+y)/2
        left_key = right_key
    return total_width, entries.pop(nominal), entries


def source_loss_exposure_envelope(support, group_at, distance, losses):
    """Exact pointwise union of gaps under up to K declared source outages.

    Return nominal gaps and newly vulnerable pieces separately. The loss set
    making a point fail may differ across points; this is not one global outage.
    Pieces carry explicit endpoint membership and can include singletons.
    """
    if distance < 0 or type(losses) is not int or losses < 0:
        raise ValueError("nonnegative probe distance and integer source loss count required")
    starts, ends = {}, {}
    enters, leaves = Counter(), Counter()
    for x, source in group_at.items():
        starts.setdefault(x-distance, []).append(source)
        ends.setdefault(x+distance, []).append(source)
    for lo, hi in support:
        enters[lo] += 1
        leaves[hi] += 1
    events = sorted(starts.keys() | ends.keys() | enters.keys() | leaves.keys())
    nominal, vulnerable = [], []
    counts, targets = Counter(), 0

    def collect(lo, hi, closed):
        if not targets or len(counts) > losses:
            return
        pieces = vulnerable if counts else nominal
        if pieces and pieces[-1][1] == lo and (pieces[-1][3] or closed):
            a, _, ac, _ = pieces[-1]
            pieces[-1] = (a, hi, ac, closed)
        else:
            pieces.append((lo, hi, closed, closed))

    for i, x in enumerate(events):
        targets += enters[x]
        counts.update(starts.get(x, ()))
        collect(x, x, True)
        for source in ends.get(x, ()):
            counts[source] -= 1
            if not counts[source]:
                del counts[source]
        targets -= leaves[x]
        if i+1 < len(events):
            collect(x, events[i+1], False)
    return nominal, vulnerable


COHERENT_WIDTH_SOURCE_CAP = 12


def worst_coherent_loss_width(support, group_at, distance, losses):
    """Maximize newly uncovered width for one shared set of <= K lost sources.

    Width is Lebesgue length, so isolated deficits do not determine the
    maximizing set. Partition by the covering-source mask, then compute every
    subset's total via a subset-sum transform. Nominal gaps are not new loss.
    """
    if distance < 0 or type(losses) is not int or losses < 0:
        raise ValueError("nonnegative probe distance and integer source loss count required")
    sources = sorted(set(group_at.values()))
    if len(sources) > COHERENT_WIDTH_SOURCE_CAP:
        raise ValueError(f"coherent loss width supports at most {COHERENT_WIDTH_SOURCE_CAP} sources")
    bit = {source: 1 << i for i, source in enumerate(sources)}
    changes, targets = {}, Counter()
    for x, source in group_at.items():
        changes.setdefault(x-distance, Counter())[source] += 1
        changes.setdefault(x+distance, Counter())[source] -= 1
    for a, b in support:
        targets[a] += 1
        targets[b] -= 1
    events = sorted(changes.keys() | targets.keys())
    widths = [0] * (1 << len(sources))
    counts = Counter()
    mask, active = 0, 0
    for x, y in zip(events, events[1:]):
        active += targets[x]
        for source, delta in changes.get(x, {}).items():
            counts[source] += delta
            if counts[source]:
                mask |= bit[source]
            else:
                mask &= ~bit[source]
        if active:
            widths[mask] += y-x
    nominal_width = widths[0]
    widths[0] = 0
    for b in bit.values():
        for m in range(len(widths)):
            if m & b:
                widths[m] += widths[m ^ b]
    winner = (0, ())
    for m, width in enumerate(widths):
        n = m.bit_count()
        if n <= losses and width >= winner[0]:
            lost = tuple(source for source in sources if m & bit[source])
            if width > winner[0] or (n, lost) < (len(winner[1]), winner[1]):
                winner = (width, lost)
    return nominal_width, *winner


def robust_radius_after_source_losses(support, group_at, losses):
    """Return exact worst nearest-survivor radius and a coherent failure witness."""
    groups = set(group_at.values())
    if not support or len(groups) <= losses:
        return None
    scale = 2*lcm(*(Fraction(p).denominator for piece in support for p in piece),
                  *(Fraction(x).denominator for x in group_at))
    scaled_support = [(int(lo*scale), int(hi*scale)) for lo, hi in support]
    scaled_points = {int(x*scale): g for x, g in group_at.items()}
    hi = max(abs(x-p) for x in (min(scaled_points), max(scaled_points))
             for p in (scaled_support[0][0], scaled_support[-1][1]))
    lo = -1
    # All scenario maxima occur at support endpoints or surviving Voronoi
    # bisectors, hence are integers on this doubled common lattice.
    while hi-lo > 1:
        mid = (lo+hi)//2
        n, _, _ = minimum_probe_source_coverage(scaled_support, scaled_points, mid)
        if n > losses:
            hi = mid
        else:
            lo = mid
    failed = [] if hi == 0 else minimum_probe_source_coverage(scaled_support, scaled_points, hi-1)[2]
    lost = set(failed)
    lost.update(sorted(groups-lost)[:losses-len(lost)])
    left = sorted(Fraction(x) for x,g in group_at.items() if g not in lost)
    starts = [a for a,_ in support]
    candidates = {p for piece in support for p in piece}
    for x,y in zip(left,left[1:]):
        p = (x+y)/2
        idx = bisect_right(starts,p)-1
        if idx >= 0 and p <= support[idx][1]:
            candidates.add(p)
    best = None
    for p in candidates:
        idx = bisect_right(left,p)
        nearest_dist, nearest = min((abs(x-p),x) for x in left[max(0,idx-1):idx+1])
        key = (-nearest_dist,p,nearest)
        if best is None or key < best:
            best = key
    return -best[0],best[1],sorted(lost),best[2]


def audit(raw, expected_sha256, offset_low, offset_high, max_invalid, *, grouped=False,
          probe_offset=None, perturbation_radius=None, required_units=(),
          fixed_perturbation_cohort=False, maximum_perturbation_radius=False,
          minimum_fixed_cohort_fault_budget=False, minimum_pointwise_fault_budget=False,
          explain_probe_neighborhood=False, quarantine_id=None,
          quarantine_set_ids=(), quarantine_set_count=None,
          quarantine_scenarios_raw=None, quarantine_scenarios_sha256=None,
          minimum_scenario_quarantine_fault_budget=False, probe_grid_raw=None,
          probe_grid_sha256=None, probe_grid_max_distance=None, probe_grid_max_total_probes=None,
          probe_grid_audit_reservations=False, probe_source_groups_raw=None,
          probe_source_groups_sha256=None, plan_independent_probe_source=False,
          audit_probe_source_loss_budget=False, probe_source_loss_radius=None,
          probe_source_costs_raw=None, probe_source_costs_sha256=None,
          probe_source_outage_raw=None, probe_source_outage_sha256=None,
          probe_source_restoration_costs_raw=None, probe_source_restoration_costs_sha256=None,
          audit_single_source_exposure=False, probe_source_exposure_losses=None,
          probe_source_worst_width_losses=None):
    if probe_source_worst_width_losses is not None and (
            type(probe_source_worst_width_losses) is not int or probe_source_worst_width_losses < 0
            or probe_source_groups_raw is None):
        raise ValueError("coherent loss width requires a nonnegative count and pinned source groups")
    if probe_source_exposure_losses is not None and (
            type(probe_source_exposure_losses) is not int or probe_source_exposure_losses < 0
            or probe_source_groups_raw is None):
        raise ValueError("source exposure envelope requires a nonnegative count and pinned source groups")
    if audit_single_source_exposure and probe_source_groups_raw is None:
        raise ValueError("single-source exposure requires pinned probe source groups")
    if (probe_source_restoration_costs_raw is None) != (probe_source_restoration_costs_sha256 is None):
        raise ValueError("source restoration costs require a file and its SHA-256")
    if probe_source_restoration_costs_raw is not None and probe_source_outage_raw is None:
        raise ValueError("source restoration costs require a pinned source outage")
    if (probe_source_outage_raw is None) != (probe_source_outage_sha256 is None):
        raise ValueError("probe source outage requires a file and its SHA-256")
    if probe_source_outage_raw is not None and probe_source_groups_raw is None:
        raise ValueError("probe source outage requires pinned source groups")
    if (probe_source_costs_raw is None) != (probe_source_costs_sha256 is None):
        raise ValueError("probe source costs require a file and its SHA-256")
    if probe_source_costs_raw is not None and probe_source_groups_raw is None:
        raise ValueError("probe source costs require pinned source groups")
    if (probe_source_groups_raw is None) != (probe_source_groups_sha256 is None):
        raise ValueError("probe source groups require a file and its SHA-256")
    if plan_independent_probe_source and probe_source_groups_raw is None:
        raise ValueError("independent probe source repair requires pinned source groups")
    if audit_probe_source_loss_budget and probe_source_groups_raw is None:
        raise ValueError("probe source loss budget requires pinned source groups")
    if probe_source_loss_radius is not None and (
            type(probe_source_loss_radius) is not int or probe_source_loss_radius < 0
            or probe_source_groups_raw is None):
        raise ValueError("probe source loss radius requires a nonnegative count and pinned source groups")
    grid_requested = probe_grid_audit_reservations or any(x is not None for x in
                         (probe_grid_raw, probe_grid_sha256, probe_grid_max_distance,
                          probe_grid_max_total_probes, probe_source_groups_raw))
    if grid_requested and any(x is None for x in
                              (probe_grid_raw, probe_grid_sha256, probe_grid_max_distance)):
        raise ValueError("probe grid planning requires a file, SHA-256 and maximum distance")
    if probe_grid_max_total_probes is not None and (
            type(probe_grid_max_total_probes) is not int or probe_grid_max_total_probes < 0):
        raise ValueError("probe grid maximum total probes must be a nonnegative integer")
    if (quarantine_scenarios_raw is None) != (quarantine_scenarios_sha256 is None):
        raise ValueError("quarantine scenarios diagnostic requires a file and its SHA-256")
    if minimum_scenario_quarantine_fault_budget and (
            quarantine_scenarios_raw is None or perturbation_radius is None):
        raise ValueError("minimum scenario quarantine fault budget requires pinned scenarios and a perturbation radius")
    if bool(quarantine_set_ids) != (quarantine_set_count is not None):
        raise ValueError("quarantine set diagnostic requires candidate IDs and a count")
    if explain_probe_neighborhood and (probe_offset is None or perturbation_radius is None):
        raise ValueError("probe neighborhood witness requires a probe offset and perturbation radius")
    if fixed_perturbation_cohort and perturbation_radius is None:
        raise ValueError("fixed perturbation cohort requires a perturbation radius")
    if minimum_fixed_cohort_fault_budget and perturbation_radius is None:
        raise ValueError("minimum fixed-cohort fault budget requires a perturbation radius")
    if minimum_pointwise_fault_budget and perturbation_radius is None:
        raise ValueError("minimum pointwise fault budget requires a perturbation radius")
    rows = _frozen_rows(raw, expected_sha256, grouped=grouped)
    domain = exact_decimal(offset_low, "offset lower"), exact_decimal(offset_high, "offset upper")
    if domain[0] > domain[1]:
        raise ValueError("offset lower exceeds upper")
    units = _failure_units(rows)
    if grouped:
        consistent, inconsistent_count = _split_units(units)
        support = grouped_reference_support(domain, consistent, inconsistent_count, max_invalid)
        counting = {
            "fault_count_unit": "failure_unit",
            "failure_unit_count": len(units),
            "internally_inconsistent_failure_unit_count": inconsistent_count,
            "required_failure_unit_count": len(units) - max_invalid,
        }
    else:
        support = reference_support(domain, tuple(units.values()), max_invalid)
        counting = {"required_reference_count": len(rows) - max_invalid}
    if len(set(required_units)) != len(required_units):
        raise ValueError("duplicate required reference or failure unit ID")
    for unit in required_units:
        if unit not in units:
            raise ValueError(f"unknown required reference or failure unit ID: {unit}")
    if required_units:
        # Requiring a unit to agree is stronger than counting its failure.
        # All units stay in the original budget; only the admissible set shrinks.
        anchor_lo = max(units[unit][0] for unit in required_units)
        anchor_hi = min(units[unit][1] for unit in required_units)
        support = tuple((max(a, anchor_lo), min(b, anchor_hi))
                        for a, b in support if max(a, anchor_lo) <= min(b, anchor_hi))
    report = {
        "schema_version": 1,
        "status": "FEASIBLE" if support else "EMPTY_REFERENCE_SUPPORT",
        "references_sha256": expected_sha256,
        "reference_count": len(rows),
        "max_invalid": max_invalid,
        **counting,
        "hard_offset_domain_exact": list(map(str, domain)),
        "offset_support_exact": [list(map(str, piece)) for piece in support],
    }
    if required_units:
        report["required_valid_ids"] = sorted(required_units)
    if probe_offset is not None:
        x = exact_decimal(probe_offset, "probe offset")
        failed = sorted(unit for unit, (a, b) in units.items() if not a <= x <= b)
        in_domain = domain[0] <= x <= domain[1]
        report["probe"] = {
            "offset_exact": str(x), "in_hard_domain": in_domain,
            "counting_unit": "failure_unit" if grouped else "reference",
            "failed_ids": failed, "failure_count": len(failed),
            "admissible": in_domain and len(failed) <= max_invalid,
        }
        if required_units:
            failed_required = sorted(set(required_units).intersection(failed))
            report["probe"]["failed_required_ids"] = failed_required
            report["probe"]["admissible"] &= not failed_required
    if maximum_perturbation_radius:
        pointwise = max(support, key=lambda p: p[1] - p[0], default=None)
        fixed = widest_fixed_cohort_window(domain, units, max_invalid, required_units)
        fixed_receipt = window_receipt(fixed)
        if fixed is not None:
            a, b = fixed
            fixed_receipt["covering_ids"] = sorted(
                key for key, (lower, upper) in units.items() if lower <= a <= b <= upper)
        report["maximum_perturbation_radius"] = {
            "pointwise": window_receipt(pointwise), "fixed_cohort": fixed_receipt,
        }
    if perturbation_radius is not None:
        radius = exact_decimal(perturbation_radius, "perturbation radius")
        if radius < 0:
            raise ValueError("perturbation radius must be nonnegative")
        centers = _neighborhood_centers(support, radius)
        neighborhood = {
            "radius_exact": str(radius),
            "center_support_exact": [list(map(str, piece)) for piece in centers],
        }
        if probe_offset is not None:
            neighborhood["probe_neighborhood_admissible"] = any(a <= x <= b for a, b in centers)
        if explain_probe_neighborhood:
            lower, upper = x - radius, x + radius
            in_domain = domain[0] <= lower and upper <= domain[1]
            # An anchor can fail even when the selected worst-count offset
            # happens to agree with it. State whole-window anchor failures.
            failed_anchors = sorted(key for key in required_units
                                    if not units[key][0] <= lower <= upper <= units[key][1])
            witness = None
            if in_domain:
                at, failed = worst_point_witness((lower, upper), units)
                witness = {"offset_exact": str(at), "failed_ids": failed,
                           "failure_count": len(failed), "exceeds_budget": len(failed) > max_invalid}
            neighborhood["probe_pointwise_witness"] = {
                "in_hard_domain": in_domain, "failed_required_ids": failed_anchors,
                "worst_point": witness,
            }
        if fixed_perturbation_cohort:
            fixed = fixed_cohort_centers(domain, units, max_invalid, radius, required_units)
            neighborhood["fixed_cohort_center_support_exact"] = [list(map(str, piece)) for piece in fixed]
            if probe_offset is not None:
                fixed_failures = sorted(unit for unit, (a, b) in units.items()
                                        if not a <= x - radius <= x + radius <= b)
                neighborhood["probe_fixed_cohort_failed_ids"] = fixed_failures
                neighborhood["probe_fixed_cohort_admissible"] = any(a <= x <= b for a, b in fixed)
        if minimum_fixed_cohort_fault_budget:
            minimum, optimal = minimum_fixed_cohort_budget(domain, units, radius, required_units)
            diagnostic = {
                "minimum_invalid": minimum,
                "additional_invalid_needed": None if minimum is None else max(0, minimum - max_invalid),
                "center_support_exact": [list(map(str, pair)) for pair in optimal],
            }
            if probe_offset is not None:
                lower, upper = x - radius, x + radius
                failed = {key for key, (start, stop) in units.items()
                          if not start <= lower <= upper <= stop}
                probe_minimum = (len(failed) if domain[0] <= lower <= upper <= domain[1]
                                 and not failed.intersection(required_units) else None)
                diagnostic["probe_minimum_invalid"] = probe_minimum
                diagnostic["probe_additional_invalid_needed"] = (
                    None if probe_minimum is None else max(0, probe_minimum - max_invalid))
            neighborhood["minimum_fixed_cohort_fault_budget"] = diagnostic
        if minimum_pointwise_fault_budget:
            minimum, optimal = minimum_pointwise_budget(domain, units, radius, required_units)
            diagnostic = {
                "minimum_invalid": minimum,
                "additional_invalid_needed": None if minimum is None else max(0, minimum - max_invalid),
                "center_support_exact": [list(map(str, pair)) for pair in optimal],
            }
            if probe_offset is not None:
                lower, upper = x - radius, x + radius
                probe_minimum = None
                if domain[0] <= lower <= upper <= domain[1]:
                    probe_minimum, _ = minimum_pointwise_budget(
                        (lower, upper), units, radius, required_units)
                diagnostic["probe_minimum_invalid"] = probe_minimum
                diagnostic["probe_additional_invalid_needed"] = (
                    None if probe_minimum is None else max(0, probe_minimum - max_invalid))
            neighborhood["minimum_pointwise_fault_budget"] = diagnostic
        report["perturbation_neighborhood"] = neighborhood
    if quarantine_id is not None:
        report["quarantine_counterfactual"] = quarantine_counterfactual(
            domain, units, max_invalid, required_units, quarantine_id,
            radius=None if perturbation_radius is None else radius,
            probe=None if probe_offset is None else x)
    if quarantine_set_count is not None:
        report["robust_quarantine_counterfactual"] = robust_quarantine_counterfactual(
            domain, units, max_invalid, required_units, quarantine_set_ids, quarantine_set_count,
            radius=None if perturbation_radius is None else radius,
            probe=None if probe_offset is None else x)
    if quarantine_scenarios_raw is not None:
        scenarios = frozen_quarantine_scenarios(quarantine_scenarios_raw, quarantine_scenarios_sha256, units)
        report["scenario_quarantine_counterfactual"] = scenario_quarantine_counterfactual(
            domain, units, max_invalid, required_units, scenarios, quarantine_scenarios_sha256,
            radius=None if perturbation_radius is None else radius,
            probe=None if probe_offset is None else x)
        if minimum_scenario_quarantine_fault_budget:
            report["scenario_quarantine_counterfactual"]["minimum_shared_center_fault_budget"] = (
                minimum_scenario_fault_budget(domain, units, required_units, scenarios, radius, max_invalid))
    if grid_requested:
        grid, mandatory, reservations = frozen_probe_grid(probe_grid_raw, probe_grid_sha256)
        distance = exact_decimal(probe_grid_max_distance, "probe grid maximum distance")
        if distance < 0:
            raise ValueError("probe grid maximum distance must be nonnegative")
        target = support
        mode = "scalar"
        if quarantine_scenarios_raw is not None:
            for members in scenarios.values():
                altered = dict(units)
                for key in members:
                    altered[key] = (domain[1], domain[0] - 1)
                target = intersect_support(target, fixed_cohort_centers(
                    domain, altered, max_invalid, 0, required_units))
        if perturbation_radius is not None:
            if fixed_perturbation_cohort:
                mode = "fixed_cohort"
                target = fixed_cohort_centers(domain, units, max_invalid, radius, required_units)
                if quarantine_scenarios_raw is not None:
                    for members in scenarios.values():
                        altered = dict(units)
                        for key in members:
                            altered[key] = (domain[1], domain[0] - 1)
                        target = intersect_support(target, fixed_cohort_centers(
                            domain, altered, max_invalid, radius, required_units))
            else:
                mode = "pointwise"
                target = _neighborhood_centers(target, radius)
        active = [x for x in grid if any(lo <= x <= hi for lo, hi in target)]
        active_set = set(active)
        invalid_reservations = [x for x in mandatory if x not in active_set]
        if invalid_reservations:
            selected, stopped, additions = None, None, None
        elif mandatory:
            residual = residual_probe_support(target, mandatory, distance)
            _, additions, stopped = minimum_probe_cover(
                residual, active_set - set(mandatory), distance,
                admissible_support=target)
            selected = None if additions is None else sorted(mandatory + additions)
        else:
            _, selected, stopped = minimum_probe_cover(target, active, distance)
            additions = selected
        report["probe_grid_plan"] = {
            "mode": mode,
            "includes_frozen_quarantine_scenarios": quarantine_scenarios_raw is not None,
            "probe_grid_sha256": probe_grid_sha256,
            "maximum_distance_exact": str(distance),
            "target_support_exact": [list(map(str, pair)) for pair in target],
            "candidate_count": len(grid),
            "admissible_candidate_count": len(active),
            "status": ("EMPTY_TARGET_SUPPORT" if not target else
                       "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                       "UNCOVERED_SUPPORT" if selected is None else "COVERED"),
            "minimum_probe_count": None if not target or selected is None else len(selected),
            "selected_offsets_exact": None if not target or selected is None else list(map(str, selected)),
            "uncovered_frontier_exact": None if stopped is None else str(stopped),
        }
        if reservations:
            report["probe_grid_plan"].update({
                "mandatory_offsets_exact": list(map(str, mandatory)),
                "inadmissible_mandatory_offsets_exact": list(map(str, invalid_reservations)),
                "minimum_additional_probe_count": (
                    None if not target or additions is None else len(additions)),
                "additional_offsets_exact": (
                    None if not target or additions is None else list(map(str, additions))),
            })
        if probe_grid_max_total_probes is not None:
            cap = probe_grid_max_total_probes
            optimum, schedule = (None, None) if invalid_reservations else minimum_probe_distance(
                target, active, mandatory, cap)
            report["probe_grid_plan"]["minimax_under_probe_cap"] = {
                "maximum_total_probe_count": cap,
                "status": ("EMPTY_TARGET_SUPPORT" if not target else
                           "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                           "PROBE_CAP_TOO_SMALL" if cap < max(1, len(mandatory)) else
                           "NO_ADMISSIBLE_PROBE" if not active else "COVERED"),
                "minimum_worst_distance_exact": None if optimum is None else str(optimum),
                "selected_offsets_exact": None if schedule is None else list(map(str, schedule)),
                "selected_probe_count": None if schedule is None else len(schedule),
                "meets_requested_maximum_distance": None if optimum is None else optimum <= distance,
            }
        if probe_grid_audit_reservations:
            witness = (None if invalid_reservations else
                       worst_after_single_probe_loss(target, mandatory))
            status = ("EMPTY_TARGET_SUPPORT" if not target else
                      "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                      "NO_RESERVED_PROBES" if not mandatory else
                      "NO_SURVIVING_PROBE" if len(mandatory) == 1 else
                      "COVERED_AFTER_ANY_SINGLE_LOSS" if witness[0] <= distance else
                      "UNCOVERED_AFTER_SINGLE_LOSS")
            loss = {
                "status": status,
                "reserved_probe_count": len(mandatory),
                "worst_distance_exact": None if witness is None else str(witness[0]),
                "target_offset_witness_exact": None if witness is None else str(witness[1]),
                "lost_probe_witness_exact": None if witness is None else str(witness[2]),
                "nearest_surviving_probe_exact": None if witness is None else str(witness[3]),
            }
            report["probe_grid_plan"]["single_loss_on_reserved_schedule"] = loss
        if probe_source_groups_raw is not None:
            group_at = frozen_probe_sources(probe_source_groups_raw, probe_source_groups_sha256, mandatory)
            groups = set(group_at.values())
            witness = (None if invalid_reservations else worst_after_one_probe_source_loss(target, group_at))
            status = ("EMPTY_TARGET_SUPPORT" if not target else
                      "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                      "NO_RESERVED_PROBES" if not mandatory else
                      "NO_SURVIVING_PROBE" if len(groups) == 1 else
                      "COVERED_AFTER_ANY_SOURCE_LOSS" if witness[0] <= distance else
                      "UNCOVERED_AFTER_SOURCE_LOSS")
            failed = (witness[2] if witness is not None else
                      next(iter(groups)) if status == "NO_SURVIVING_PROBE" else None)
            report["probe_grid_plan"]["single_source_loss_on_reserved_schedule"] = {
                "status": status,
                "source_groups_sha256": probe_source_groups_sha256,
                "source_count": len(groups),
                "reserved_probe_count": len(mandatory),
                "worst_distance_exact": None if witness is None else str(witness[0]),
                "target_offset_witness_exact": None if witness is None else str(witness[1]),
                "lost_source_witness_id": failed,
                "lost_offsets_exact": [str(x) for x in mandatory if group_at[x] == failed],
                "nearest_surviving_probe_exact": None if witness is None else str(witness[3]),
            }
            if audit_single_source_exposure:
                exposure = {
                    "status": ("EMPTY_TARGET_SUPPORT" if not target else
                               "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                               "EXACT_FIXED_SCHEDULE_EXPOSURE"),
                    "source_groups_sha256": probe_source_groups_sha256,
                    "max_distance_exact": str(distance),
                }
                if target and not invalid_reservations:
                    width, nominal_gap, exposures = single_source_exposure_ledger(
                        target, group_at, distance)

                    def detail(values):
                        d, points, witness = values
                        return {"offset_width_exact": str(d), "isolated_point_count": points,
                                "target_offset_witness_exact": None if witness is None else str(witness)}

                    exposure.update(
                        target_offset_width_exact=str(width),
                        nominal_gap=detail(nominal_gap),
                        newly_uncovered_by_source=[
                            {"lost_source_id": source, **detail(values)}
                            for source, values in exposures.items()
                        ],
                    )
                report["probe_grid_plan"]["reserved_single_source_exposure"] = exposure
            if probe_source_exposure_losses is not None:
                k = probe_source_exposure_losses
                envelope = {
                    "status": ("EMPTY_TARGET_SUPPORT" if not target else
                               "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                               "EXACT_POINTWISE_OUTAGE_UNION"),
                    "source_groups_sha256": probe_source_groups_sha256,
                    "requested_max_source_losses": k,
                    "max_distance_exact": str(distance),
                }
                if target and not invalid_reservations:
                    nominal, vulnerable = source_loss_exposure_envelope(target, group_at, distance, k)

                    def exposure_pieces(pieces):
                        return {
                            "offset_width_exact": str(sum(hi-lo for lo, hi, _, _ in pieces)),
                            "intervals": [{"lower_exact": str(lo), "upper_exact": str(hi),
                                           "lower_closed": lc, "upper_closed": hc}
                                          for lo, hi, lc, hc in pieces],
                        }

                    envelope.update(nominal_gaps=exposure_pieces(nominal),
                                    newly_vulnerable=exposure_pieces(vulnerable))
                report["probe_grid_plan"]["reserved_source_loss_exposure_envelope"] = envelope
            if probe_source_worst_width_losses is not None:
                k = probe_source_worst_width_losses
                width_report = {
                    "status": ("EMPTY_TARGET_SUPPORT" if not target else
                               "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                               "EXACT_SINGLE_COHERENT_OUTAGE_WIDTH"),
                    "source_groups_sha256": probe_source_groups_sha256,
                    "requested_max_source_losses": k,
                    "max_distance_exact": str(distance),
                    "source_count_cap": COHERENT_WIDTH_SOURCE_CAP,
                    "isolated_offsets_counted_in_width": False,
                }
                if target and not invalid_reservations:
                    nominal, newly, lost = worst_coherent_loss_width(target, group_at, distance, k)
                    width_report.update(nominal_gap_width_exact=str(nominal),
                                        maximum_newly_uncovered_width_exact=str(newly),
                                        total_uncovered_width_for_witness_exact=str(nominal+newly),
                                        lost_source_ids=lost)
                report["probe_grid_plan"]["reserved_source_worst_loss_width"] = width_report
            if probe_source_outage_raw is not None:
                failed_groups = frozen_probe_source_outage(
                    probe_source_outage_raw, probe_source_outage_sha256, groups)
                uncovered = ([] if invalid_reservations else uncovered_after_named_probe_source_loss(
                    target, group_at, distance, failed_groups))
                witness = None
                if uncovered:
                    lower, upper, closed, _ = uncovered[0]
                    witness = lower if closed else (lower + upper) / 2
                report["probe_grid_plan"]["reserved_named_source_outage"] = {
                    "status": ("EMPTY_TARGET_SUPPORT" if not target else
                               "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                               "UNCOVERED_UNDER_DECLARED_OUTAGE" if uncovered else
                               "COVERED_UNDER_DECLARED_OUTAGE"),
                    "outage_sha256": probe_source_outage_sha256,
                    "failed_source_ids": sorted(failed_groups),
                    "surviving_probe_count": sum(g not in failed_groups for g in group_at.values()),
                    "uncovered_target_intervals": None if invalid_reservations else [
                        {"lower_exact": str(a), "upper_exact": str(b), "lower_closed": ac, "upper_closed": bc}
                        for a, b, ac, bc in uncovered
                    ],
                    "first_uncovered_witness_exact": None if witness is None else str(witness),
                }
                if probe_source_restoration_costs_raw is not None:
                    restoration_costs = frozen_probe_source_costs(
                        probe_source_restoration_costs_raw, probe_source_restoration_costs_sha256,
                        groups, cost_column="restore_cost")
                    amount, restored, residual = ((None, (), None) if invalid_reservations or not target else
                        minimum_named_probe_source_restoration(
                            target, group_at, distance, failed_groups, restoration_costs))
                    report["probe_grid_plan"]["reserved_outage_restoration"] = {
                        "status": ("EMPTY_TARGET_SUPPORT" if not target else
                                   "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                                   "IMPOSSIBLE_NOMINAL_GAP" if amount is None else
                                   "EXACT_RESTORATION"),
                        "outage_sha256": probe_source_outage_sha256,
                        "restoration_costs_sha256": probe_source_restoration_costs_sha256,
                        "minimum_restore_cost_exact": None if amount is None else str(amount),
                        "restored_source_ids": list(restored),
                        "uncovered_even_with_all_sources_witness_exact": (
                            None if residual is None else str(residual)),
                    }
            if audit_probe_source_loss_budget:
                coverage = (None if invalid_reservations else
                            minimum_probe_source_coverage(target, group_at, distance))
                n, target_witness, covering = coverage if coverage is not None else (None, None, [])
                report["probe_grid_plan"]["reserved_source_loss_budget"] = {
                    "status": ("EMPTY_TARGET_SUPPORT" if not target else
                               "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                               "NOMINAL_GAP" if n == 0 else "CERTIFIED_UNDER_DECLARED_GROUPS"),
                    "minimum_distinct_covering_sources": n,
                    "maximum_guaranteed_source_losses": n-1 if n else None,
                    "target_offset_witness_exact": None if target_witness is None else str(target_witness),
                    "losing_all_of_these_sources_breaks_coverage": covering,
                }
            if probe_source_costs_raw is not None:
                costs = frozen_probe_source_costs(probe_source_costs_raw, probe_source_costs_sha256, groups)
                cost_result = (None if invalid_reservations else
                               minimum_probe_source_failure_cost(target, group_at, distance, costs))
                amount, point, lost_ids = cost_result if cost_result is not None else (None, None, [])
                report["probe_grid_plan"]["reserved_source_loss_cost_threshold"] = {
                    "status": ("EMPTY_TARGET_SUPPORT" if not target else
                               "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                               "NOMINAL_GAP" if amount == 0 else "FINITE_UNDER_DECLARED_COST_MODEL"),
                    "source_costs_sha256": probe_source_costs_sha256,
                    "minimum_breaking_loss_cost_exact": None if amount is None else str(amount),
                    "target_offset_witness_exact": None if point is None else str(point),
                    "lost_source_witness_ids": lost_ids,
                    "guarantee": (None if amount is None else
                                  "coverage survives every loss set with additive cost below threshold"),
                }
            if probe_source_loss_radius is not None:
                k = probe_source_loss_radius
                r = None if invalid_reservations else robust_radius_after_source_losses(target, group_at, k)
                report["probe_grid_plan"]["reserved_radius_under_source_loss"] = {
                    "status": ("EMPTY_TARGET_SUPPORT" if not target else
                               "INADMISSIBLE_MANDATORY_PROBE" if invalid_reservations else
                               "NO_SURVIVING_PROBE" if r is None else
                               "FINITE_UNDER_DECLARED_GROUPS"),
                    "requested_source_losses": k,
                    "worst_distance_exact": None if r is None else str(r[0]),
                    "target_offset_witness_exact": None if r is None else str(r[1]),
                    "lost_source_witness_ids": (sorted(groups) if target and not invalid_reservations
                                                and r is None else [] if r is None else r[2]),
                    "nearest_surviving_probe_exact": None if r is None else str(r[3]),
                    "meets_requested_maximum_distance": None if r is None else r[0] <= distance,
                }
            if plan_independent_probe_source:
                if not target:
                    state, added, frontier = "EMPTY_TARGET_SUPPORT", None, None
                elif invalid_reservations:
                    state, added, frontier = "INADMISSIBLE_MANDATORY_PROBE", None, None
                else:
                    state, added, frontier = repair_with_independent_source(
                        target, group_at, active_set - group_at.keys(), distance)
                report["probe_grid_plan"]["independent_source_repair"] = {
                    "status": state,
                    "minimum_additional_probe_count": None if added is None else len(added),
                    "additional_offsets_exact": None if added is None else list(map(str, added)),
                    "uncovered_boundary_exact": None if frontier is None else str(frontier),
                }
    return report


def meets_requested_support(report):
    """Require a feasible reported set and, when supplied, an admissible probe."""
    neighborhood = report.get("perturbation_neighborhood")
    if neighborhood is None:
        probe = report.get("probe")
        return bool(report["offset_support_exact"]) and (probe is None or probe["admissible"])
    if "fixed_cohort_center_support_exact" in neighborhood:
        return (bool(neighborhood["fixed_cohort_center_support_exact"]) and
                neighborhood.get("probe_fixed_cohort_admissible", True))
    return (bool(neighborhood["center_support_exact"]) and
            neighborhood.get("probe_neighborhood_admissible", True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--references-sha256", required=True)
    parser.add_argument("--offset-low", required=True)
    parser.add_argument("--offset-high", required=True)
    parser.add_argument("--max-invalid", required=True, type=int)
    parser.add_argument("--grouped-fault-units", action="store_true",
                        help="count frozen failure units, each valid only if all its certificates agree")
    parser.add_argument("--probe-offset", help="audit the specific offset and name its failed units")
    parser.add_argument("--perturbation-radius", metavar="DECIMAL",
                        help="report centers whose entire closed +/- radius lies in offset support")
    parser.add_argument("--fixed-perturbation-cohort", action="store_true",
                        help="also audit a single cohort valid over the entire neighborhood")
    parser.add_argument("--explain-probe-neighborhood", action="store_true",
                        help="report one exact worst point and whole-window mandatory failures")
    parser.add_argument("--maximum-perturbation-radius", action="store_true",
                        help="report the widest exact pointwise and fixed-cohort windows")
    parser.add_argument("--minimum-fixed-cohort-fault-budget", action="store_true",
                        help="diagnose the minimum budget for one cohort at the requested radius")
    parser.add_argument("--minimum-pointwise-fault-budget", action="store_true",
                        help="diagnose the minimum worst-point fault budget at the requested radius")
    parser.add_argument("--require-valid", metavar="ID", action="append", default=[],
                        help="require the named frozen reference/failure unit, without changing the budget; repeatable")
    parser.add_argument("--require-admissible", action="store_true",
                        help="emit JSON but exit 1 if the requested support or probe fails")
    parser.add_argument("--quarantine-id", metavar="ID",
                        help="diagnose forcing one frozen unit to fail, without changing the actual audit")
    parser.add_argument("--quarantine-set-id", metavar="ID", action="append", default=[],
                        help="name a candidate frozen unit for the robust diagnostic; repeatable")
    parser.add_argument("--quarantine-set-count", metavar="K", type=int,
                        help="diagnose support surviving every quarantine of up to K candidates")
    parser.add_argument("--quarantine-scenarios", type=Path, metavar="CSV",
                        help="diagnose support surviving each separately declared simultaneous fault block")
    parser.add_argument("--quarantine-scenarios-sha256", metavar="SHA256",
                        help="pin the exact scenario file before running the diagnostic")
    parser.add_argument("--minimum-scenario-quarantine-fault-budget", action="store_true",
                        help="find least worst-scenario budget at a shared center and the requested radius")
    parser.add_argument("--probe-grid", type=Path, metavar="CSV",
                        help="plan the smallest executable probe cover on exact admissible support")
    parser.add_argument("--probe-grid-sha256", metavar="SHA256")
    parser.add_argument("--probe-grid-max-distance", metavar="DECIMAL")
    parser.add_argument("--probe-grid-max-total-probes", metavar="K", type=int,
                        help="diagnose least worst distance with at most K total slots")
    parser.add_argument("--probe-grid-audit-reservations", action="store_true",
                        help="audit fixed mandatory roster against loss of any one probe")
    parser.add_argument("--probe-source-groups", type=Path, metavar="CSV",
                        help="audit loss of one source in a frozen mandatory-probe grouping")
    parser.add_argument("--probe-source-groups-sha256", metavar="SHA256")
    parser.add_argument("--plan-independent-probe-source", action="store_true",
                        help="find a minimum backup schedule for one independent new source")
    parser.add_argument("--audit-probe-source-loss-budget", action="store_true",
                        help="audit the number of distinct source losses a fixed roster can tolerate")
    parser.add_argument("--audit-single-source-exposure", action="store_true",
                        help="audit new gaps contributed by each coherent single-source outage")
    parser.add_argument("--probe-source-exposure-losses", metavar="K", type=int,
                        help="map the exact pointwise union of offsets that fail under up to K source losses")
    parser.add_argument("--probe-source-worst-width-losses", metavar="K", type=int,
                        help="maximize newly uncovered width under one coherent outage of up to K sources")
    parser.add_argument("--probe-source-loss-radius", metavar="K", type=int,
                        help="find the exact worst radius of the fixed roster under up to K source losses")
    parser.add_argument("--probe-source-costs", type=Path, metavar="CSV",
                        help="find the least additive cost of coherent losses that break coverage")
    parser.add_argument("--probe-source-costs-sha256", metavar="SHA256")
    parser.add_argument("--probe-source-outage", type=Path, metavar="CSV",
                        help="replay an explicit frozen set of failed mandatory probe sources")
    parser.add_argument("--probe-source-outage-sha256", metavar="SHA256")
    parser.add_argument("--probe-source-restoration-costs", type=Path, metavar="CSV",
                        help="optimize exact whole-source restoration for a pinned outage (source_id,restore_cost)")
    parser.add_argument("--probe-source-restoration-costs-sha256", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        report = audit(args.references.read_bytes(), args.references_sha256,
                       args.offset_low, args.offset_high, args.max_invalid, grouped=args.grouped_fault_units,
                       probe_offset=args.probe_offset, perturbation_radius=args.perturbation_radius,
                       required_units=tuple(args.require_valid),
                       fixed_perturbation_cohort=args.fixed_perturbation_cohort,
                       maximum_perturbation_radius=args.maximum_perturbation_radius,
                       minimum_fixed_cohort_fault_budget=args.minimum_fixed_cohort_fault_budget,
                       minimum_pointwise_fault_budget=args.minimum_pointwise_fault_budget,
                       explain_probe_neighborhood=args.explain_probe_neighborhood,
                       quarantine_id=args.quarantine_id,
                       quarantine_set_ids=tuple(args.quarantine_set_id), quarantine_set_count=args.quarantine_set_count,
                       quarantine_scenarios_raw=(args.quarantine_scenarios.read_bytes()
                                                 if args.quarantine_scenarios else None),
                       quarantine_scenarios_sha256=args.quarantine_scenarios_sha256,
                       minimum_scenario_quarantine_fault_budget=args.minimum_scenario_quarantine_fault_budget,
                       probe_grid_raw=args.probe_grid.read_bytes() if args.probe_grid else None,
                       probe_grid_sha256=args.probe_grid_sha256,
                       probe_grid_max_distance=args.probe_grid_max_distance,
                       probe_grid_max_total_probes=args.probe_grid_max_total_probes,
                       probe_grid_audit_reservations=args.probe_grid_audit_reservations,
                       probe_source_groups_raw=args.probe_source_groups.read_bytes() if args.probe_source_groups else None,
                       probe_source_groups_sha256=args.probe_source_groups_sha256,
                       plan_independent_probe_source=args.plan_independent_probe_source,
                       audit_probe_source_loss_budget=args.audit_probe_source_loss_budget,
                       probe_source_loss_radius=args.probe_source_loss_radius,
                       probe_source_costs_raw=(args.probe_source_costs.read_bytes()
                                               if args.probe_source_costs else None),
                       probe_source_costs_sha256=args.probe_source_costs_sha256,
                       probe_source_outage_raw=(args.probe_source_outage.read_bytes()
                                                if args.probe_source_outage else None),
                       probe_source_outage_sha256=args.probe_source_outage_sha256,
                       probe_source_restoration_costs_raw=(args.probe_source_restoration_costs.read_bytes()
                                                           if args.probe_source_restoration_costs else None),
                       probe_source_restoration_costs_sha256=args.probe_source_restoration_costs_sha256,
                       audit_single_source_exposure=args.audit_single_source_exposure,
                       probe_source_exposure_losses=args.probe_source_exposure_losses,
                       probe_source_worst_width_losses=args.probe_source_worst_width_losses)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if args.require_admissible and not meets_requested_support(report) else 0


if __name__ == "__main__":
    raise SystemExit(main())
