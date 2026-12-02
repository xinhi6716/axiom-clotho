#!/usr/bin/env python3
"""Audit explicitly identified sub-sweeps and their one-based point coverage.

See docs/SWEEP_COVERAGE.md for the two input schemas and output semantics.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
import tempfile
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import contextmanager, nullcontext
from decimal import Decimal, InvalidOperation
from fractions import Fraction

PLAN_COLUMNS = ("sub_sweep_id", "expected_points", "termination")
SAMPLE_COLUMNS = ("sub_sweep_id", "ordinal", "current_status", "current_A")
WINDOW_COLUMNS = ("sub_sweep_id", "first_ordinal", "last_ordinal")
TERMINATIONS = ("completed", "truncated", "unknown")
CURRENT_STATES = ("observed", "missing", "invalid", "unknown")
ID_PATTERN = re.compile(r"[^\s\x00-\x1f\x7f]+")


def rows(stream, fields, name):
    reader = csv.reader(stream, strict=True)
    if next(reader, None) != list(fields):
        raise ValueError(f"{name}: expected header {','.join(fields)}")
    for record in reader:
        context = f"{name}: line {reader.line_num}"
        if len(record) != len(fields):
            raise ValueError(f"{context}: expected {len(fields)} columns")
        yield context, record


def positive_int(token, context, field):
    if not re.fullmatch(r"[1-9][0-9]{0,8}", token):
        raise ValueError(f"{context}: {field} must be a positive integer (max 999999999)")
    return int(token)


def coverage_fraction(token, label):
    match = re.fullmatch(r"(0|[1-9][0-9]{0,8})/([1-9][0-9]{0,8})", token)
    if not match or int(match[1]) > int(match[2]):
        raise ValueError(f"{label} must be P/Q (0 <= P <= Q <= 999999999, Q positive)")
    return int(match[1]), int(match[2])


def below_current_fraction(row, fraction):
    numerator, denominator = fraction
    return row["present_by_current_status"]["observed"] * denominator < row["expected_points"] * numerator


def finite_decimal(token, context):
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", token):
        raise ValueError(f"{context} must be a finite decimal")
    try:
        value = Decimal(token)
    except InvalidOperation as exc:
        raise ValueError(f"{context} must be a finite decimal") from exc
    if not value.is_finite():
        raise ValueError(f"{context} must be a finite decimal")
    return value


def validate_current(status, token, context):
    if status not in CURRENT_STATES:
        raise ValueError(f"{context}: unrecognized current_status {status!r}")
    if status == "missing" and token:
        raise ValueError(f"{context}: missing current must be blank")
    if status == "observed" or token:
        return finite_decimal(token, f"{context}: supplied current_A")
    return None


def bounded_step_current(value):
    parts = value.as_tuple()
    if len(parts.digits) > 80 or not -300 <= parts.exponent <= 300:
        raise ValueError("adjacent current step requires at most 80 digits and a decimal exponent within ±300")
    return Fraction(value)


def adjacent_step_gate(values, limit):
    count, peak, first, signed = 0, None, None, None
    for ordinal in sorted(values):
        if ordinal + 1 not in values:
            continue
        step = values[ordinal + 1] - values[ordinal]
        count += 1
        if peak is None or abs(step) > peak:
            peak, first, signed = abs(step), ordinal, step
    return {"qualified_pairs": count, "largest_absolute_step_A": None if peak is None else str(peak),
            "largest_signed_step_A": None if signed is None else str(signed),
            "earliest_peak_ordinals": None if first is None else [first, first + 1],
            "met": peak is not None and peak <= limit}


def current_band_record():
    return {"below_points": 0, "inside_points": 0, "above_points": 0,
            "lowest_below_ordinal": None, "lowest_above_ordinal": None}


BAND_STATES = ("below", "inside", "above")


def band_state(band, value):
    low, high = band
    return "below" if value < low else "above" if value > high else "inside"


def record_in_band(record, label, ordinal):
    record[f"{label}_points"] += 1
    if label != "inside":
        key = f"lowest_{label}_ordinal"
        if record[key] is None or ordinal < record[key]:
            record[key] = ordinal



def adjacent_band_transitions(expected, labels):
    """Classify directed neighboring observations; never close a gap."""
    counts = {start: dict.fromkeys(BAND_STATES, 0) for start in BAND_STATES}
    first_change = None
    pairs = 0
    for ordinal, start in labels.items():
        end = labels.get(ordinal + 1)
        if end is None:
            continue
        pairs += 1
        counts[start][end] += 1
        if start != end and (first_change is None or ordinal < first_change[0]):
            first_change = [ordinal, ordinal + 1]
    return {
        "transition_counts": counts,
        "unclassified_pairs": expected - 1 - pairs,
        "first_changed_pair": first_change,
    }


def missing_ranges(ordinals, expected):
    gaps = []
    previous = 0
    for ordinal in sorted(ordinals):
        if ordinal > previous + 1:
            gaps.append([previous + 1, ordinal - 1])
        previous = ordinal
    if previous < expected:
        gaps.append([previous + 1, expected])
    return gaps



def longest_unqualified_current_run(expected, points):
    """Find the earliest longest span without ever expanding absent ordinals."""
    runs = missing_ranges((i for i, status in points.items() if status == "observed"), expected)
    longest = max(runs, key=lambda run: run[1] - run[0], default=None)
    return (0, None) if longest is None else (longest[1] - longest[0] + 1, longest)

def longest_qualified_current_run(points):
    """Return the earliest longest consecutive run of observed currents."""
    start = end = 0
    best_length, best = 0, None
    for ordinal in sorted(i for i, status in points.items() if status == "observed"):
        if not start or ordinal != end + 1:
            start = ordinal
        end = ordinal
        length = end - start + 1
        if length > best_length:
            best_length, best = length, [start, end]
    return best_length, best


def ordinal_gap_context(gaps, points):
    """Describe absent rows relative to retained ordinals, not clock or termination."""
    if not points:
        return {
            "first_present_ordinal": None,
            "last_present_ordinal": None,
            "absent_before_first_present": None,
            "absent_between_present_ranges": [],
            "absent_after_last_present": None,
            "absent_with_no_present_rows": gaps[0],
        }
    first, last = min(points), max(points)
    return {
        "first_present_ordinal": first,
        "last_present_ordinal": last,
        "absent_before_first_present": gaps[0] if gaps and gaps[0][1] < first else None,
        "absent_between_present_ranges": [
            [start, end] for start, end in gaps if first < start and end < last
        ],
        "absent_after_last_present": gaps[-1] if gaps and gaps[-1][0] > last else None,
        "absent_with_no_present_rows": None,
    }


def adjacent_current_coverage(expected, points):
    """Count planned adjacent pairs by observed endpoints without expanding gaps."""
    runs = []
    for ordinal in sorted(k for k, status in points.items() if status == "observed"):
        if runs and ordinal == runs[-1][1] + 1:
            runs[-1][1] = ordinal
        else:
            runs.append([ordinal, ordinal])
    both = sum(last - first for first, last in runs)
    one = sum(int(first > 1) + int(last < expected) for first, last in runs)
    total = expected - 1
    return {
        "planned_adjacent_pairs": total,
        "both_observed_pairs": both,
        "one_observed_pairs": one,
        "neither_observed_pairs": total - both - one,
        "observed_current_runs": runs,
    }


def window_current_coverage(window_stream, plan):
    """Count each predeclared interval without visiting absent planned ordinals."""
    indexes = {}
    seen = set()
    windows = []
    for context, (key, start, end) in rows(window_stream, WINDOW_COLUMNS, "windows"):
        if key not in plan:
            raise ValueError(f"{context}: unplanned sub_sweep_id {key!r}")
        first = positive_int(start, context, "first_ordinal")
        last = positive_int(end, context, "last_ordinal")
        expected, _, points = plan[key]
        if not first <= last <= expected:
            raise ValueError(f"{context}: ordinal window outside or reversed for {key!r}")
        window = key, first, last
        if window in seen:
            raise ValueError(f"{context}: duplicate ordinal window for {key!r}")
        seen.add(window)
        if key not in indexes:
            by_status = {status: [] for status in CURRENT_STATES}
            for ordinal, status in points.items():
                by_status[status].append(ordinal)
            for ordinals in by_status.values():
                ordinals.sort()
            indexes[key] = by_status
        counts = {
            status: bisect_right(ordinals, last) - bisect_left(ordinals, first)
            for status, ordinals in indexes[key].items()
        }
        size = last - first + 1
        present = sum(counts.values())
        windows.append({
            "sub_sweep_id": key,
            "first_ordinal": first,
            "last_ordinal": last,
            "expected_points": size,
            "rows_present": present,
            "ordinals_absent": size - present,
            "present_by_current_status": counts,
            "current_coverage_complete": counts["observed"] == size,
        })
    if not windows:
        raise ValueError("windows requires at least one ordinal interval")
    return windows


def audit(plan_stream, sample_stream, *, acquisition_order=False, plan_order=False,
          gap_context=False, adjacent_current=False, window_stream=None, current_band=None,
          adjacent_band=False, max_unqualified_run=None, min_qualified_fraction=None,
          min_qualified_run=None, max_adjacent_step=None):
    if adjacent_band and current_band is None:
        raise ValueError("adjacent band transitions require an observed current band")
    plan = {}
    for context, (key, count, termination) in rows(plan_stream, PLAN_COLUMNS, "plan"):
        if not ID_PATTERN.fullmatch(key) or key in plan:
            raise ValueError(f"{context}: empty, malformed or duplicate sub_sweep_id {key!r}")
        if termination not in TERMINATIONS:
            raise ValueError(f"{context}: unrecognized termination {termination!r}")
        plan[key] = (positive_int(count, context, "expected_points"), termination, {})
    if not plan:
        raise ValueError("plan requires at least one sub-sweep")
    band_counts = {key: current_band_record() for key in plan} if current_band is not None else {}
    band_labels = {key: {} for key in plan} if adjacent_band else {}
    step_currents = {key: {} for key in plan} if max_adjacent_step is not None else {}
    previous_by_sweep = {}
    sweep_order = {key: pos for pos, key in enumerate(plan)} if plan_order else {}
    previous_sweep = -1
    for context, (key, step, status, current) in rows(sample_stream, SAMPLE_COLUMNS, "samples"):
        if key not in plan:
            raise ValueError(f"{context}: unplanned sub_sweep_id {key!r}")
        expected, _, points = plan[key]
        ordinal = positive_int(step, context, "ordinal")
        if ordinal > expected or ordinal in points:
            raise ValueError(f"{context}: out-of-plan or duplicate ordinal {ordinal} for {key!r}")
        if plan_order:
            if sweep_order[key] < previous_sweep:
                raise ValueError(f"{context}: sub-sweep {key!r} returns to an earlier position in the frozen plan")
            previous_sweep = sweep_order[key]
        if acquisition_order or plan_order:
            previous = previous_by_sweep.get(key, 0)
            if ordinal <= previous:
                raise ValueError(
                    f"{context}: acquisition order for {key!r} regresses "
                    f"from ordinal {previous} to {ordinal}"
                )
            previous_by_sweep[key] = ordinal
        value = validate_current(status, current, context)
        if current_band is not None and status == "observed":
            label = band_state(current_band, value)
            record_in_band(band_counts[key], label, ordinal)
            if adjacent_band:
                band_labels[key][ordinal] = label
        if max_adjacent_step is not None and status == "observed":
            step_currents[key][ordinal] = bounded_step_current(value)
        points[ordinal] = status
    blocks = []
    for key, (expected, termination, points) in plan.items():
        counts = Counter(points.values())
        observed = counts["observed"]
        gaps = missing_ranges(points, expected)
        run = {}
        if max_unqualified_run is not None:
            length, span = longest_unqualified_current_run(expected, points)
            run = {"unqualified_current_run": {
                "longest_points": length,
                "earliest_longest_range": span,
                "within_limit": length <= max_unqualified_run,
            }}
        if min_qualified_run is not None:
            length, span = longest_qualified_current_run(points)
            run["qualified_current_run"] = {
                "longest_points": length,
                "earliest_longest_range": span,
                "meets_minimum": length >= min_qualified_run,
            }
        blocks.append({
            **run,
            **({"adjacent_current_step_gate": adjacent_step_gate(step_currents[key], max_adjacent_step)}
               if max_adjacent_step is not None else {}),
            "sub_sweep_id": key,
            "termination": termination,
            "expected_points": expected,
            "rows_present": len(points),
            "ordinals_absent": expected - len(points),
            "absent_ordinal_ranges": gaps,
            **({"ordinal_gap_context": ordinal_gap_context(gaps, points)} if gap_context else {}),
            **({"adjacent_current_coverage": adjacent_current_coverage(expected, points)}
               if adjacent_current else {}),
            **({"observed_current_band": band_counts[key]} if current_band is not None else {}),
            **({"adjacent_band_transitions": adjacent_band_transitions(expected, band_labels[key])}
               if adjacent_band else {}),
            "present_by_current_status": {status: counts[status] for status in CURRENT_STATES},
            "rows_complete": len(points) == expected,
            "current_coverage_complete": observed == expected,
            "eligible_for_complete_sweep_scoring": termination == "completed" and observed == expected,
        })
    minimum = {}
    if min_qualified_fraction is not None:
        numerator, denominator = min_qualified_fraction
        failures = [
            row["sub_sweep_id"] for row in blocks
            if below_current_fraction(row, min_qualified_fraction)
        ]
        minimum = {
            "minimum_qualified_current_fraction": {"numerator": numerator, "denominator": denominator},
            "below_minimum_qualified_current_fraction": failures,
        }
    return {
        **({"max_adjacent_current_step_A": str(max_adjacent_step),
            "all_sub_sweeps_meet_adjacent_current_step_limit":
                all(row["adjacent_current_step_gate"]["met"] for row in blocks)}
           if max_adjacent_step is not None else {}),
        **minimum,
        "acquisition_order_checked": acquisition_order or plan_order,
        **({"sequential_plan_order_checked": True} if plan_order else {}),
        **({"max_unqualified_current_run": max_unqualified_run,
            "all_sub_sweeps_within_unqualified_run_limit":
                all(row["unqualified_current_run"]["within_limit"] for row in blocks)}
           if max_unqualified_run is not None else {}),
        **({"min_qualified_current_run": min_qualified_run,
            "all_sub_sweeps_meet_qualified_run_minimum":
                all(row["qualified_current_run"]["meets_minimum"] for row in blocks)}
           if min_qualified_run is not None else {}),
        "sub_sweep_count": len(blocks),
        "expected_points": sum(row["expected_points"] for row in blocks),
        "observed_current_points": sum(row["present_by_current_status"]["observed"] for row in blocks),
        "all_sub_sweeps_eligible": all(row["eligible_for_complete_sweep_scoring"] for row in blocks),
        "sub_sweeps": blocks,
        **({"observed_current_band_A": {"lower": str(current_band[0]), "upper": str(current_band[1])}}
           if current_band is not None else {}),
        **({"ordinal_windows": window_current_coverage(window_stream, plan)}
           if window_stream is not None else {}),
    }


@contextmanager
def audit_input(path, expected, label):
    """Open text normally or verify and replay one private binary snapshot."""
    if expected is None:
        with open(path, newline="", encoding="utf-8-sig") as file:
            yield file
        return
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(f"expected lowercase 64-digit {label} SHA-256")
    digest = hashlib.sha256()
    with tempfile.SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b") as snapshot:
        with open(path, "rb") as original:
            while chunk := original.read(64 * 1024):
                digest.update(chunk)
                snapshot.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{label} SHA-256 mismatch")
        snapshot.seek(0)
        with io.TextIOWrapper(snapshot, encoding="utf-8-sig", newline="") as file:
            yield file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", help="explicit planned sub-sweep and termination CSV")
    parser.add_argument("samples", help="explicit ordinal and current status CSV")
    parser.add_argument("--plan-sha256",
                        help="independently recorded SHA-256 of the original planned roster bytes")
    parser.add_argument("--samples-sha256",
                        help="independently recorded SHA-256 of the exact samples CSV bytes")
    parser.add_argument("--require-complete", action="store_true",
                        help="return 1 if any planned sub-sweep is not eligible; still write report")
    parser.add_argument("--acquisition-order", action="store_true",
                        help="validate per-sweep ordinal order when file order is acquisition order")
    parser.add_argument("--sequential-plan-order", action="store_true",
                        help="reject interleaving or reversals when plan rows define sequential acquisition")
    parser.add_argument("--ordinal-gap-context", action="store_true",
                        help="classify absent ordinals relative to retained rows, not elapsed time")
    parser.add_argument("--adjacent-current-coverage", action="store_true",
                        help="count planned adjacent ordinal pairs by observed current endpoints")
    parser.add_argument("--ordinal-windows",
                        help="CSV of explicit ordinal intervals to audit separately")
    parser.add_argument("--ordinal-windows-sha256",
                        help="independently recorded SHA-256 of the interval CSV bytes")
    parser.add_argument("--require-complete-ordinal-windows", action="store_true",
                        help="require qualified current in every slot of each hash-pinned window")
    parser.add_argument("--min-ordinal-window-current-fraction", metavar="P/Q",
                        help="require at least P/Q qualified planned ordinals in each hash-pinned window")
    parser.add_argument("--observed-current-band", metavar="LOWER_A,UPPER_A",
                        help="count qualified currents against an inclusive signed band in amperes")
    parser.add_argument("--require-observed-current-band", action="store_true",
                        help="require at least one observation per sub-sweep and no band excursions")
    parser.add_argument("--adjacent-band-transitions", action="store_true",
                        help="count directed band changes only between qualified adjacent ordinals")
    parser.add_argument("--max-unqualified-current-run", metavar="POINTS",
                        help="return 1 if any contiguous unqualified ordinal run exceeds this limit")
    parser.add_argument("--min-qualified-current-fraction", metavar="P/Q",
                        help="require at least P/Q qualified planned ordinals in each sub-sweep")
    parser.add_argument("--min-qualified-current-run", metavar="POINTS",
                        help="require a contiguous qualified current run of at least this length per sub-sweep")
    parser.add_argument("--max-adjacent-current-step-a", metavar="AMPS",
                        help="require an adjacent observed pair and cap its sub-sweep maximum absolute step")
    args = parser.parse_args(argv)
    if args.adjacent_band_transitions and args.observed_current_band is None:
        parser.error("--adjacent-band-transitions requires --observed-current-band")
    if args.require_observed_current_band and args.observed_current_band is None:
        parser.error("--require-observed-current-band requires --observed-current-band")
    if args.ordinal_windows_sha256 is not None and args.ordinal_windows is None:
        parser.error("--ordinal-windows-sha256 requires --ordinal-windows")
    if args.require_complete_ordinal_windows and (
            args.ordinal_windows is None or args.ordinal_windows_sha256 is None):
        parser.error("--require-complete-ordinal-windows requires "
                     "--ordinal-windows and --ordinal-windows-sha256")
    if args.min_ordinal_window_current_fraction is not None and (
            args.ordinal_windows is None or args.ordinal_windows_sha256 is None):
        parser.error("--min-ordinal-window-current-fraction requires "
                     "--ordinal-windows and --ordinal-windows-sha256")
    window_input = (
        audit_input(args.ordinal_windows, args.ordinal_windows_sha256, "windows")
        if args.ordinal_windows is not None else nullcontext()
    )
    try:
        max_adjacent_step = None
        if args.max_adjacent_current_step_a is not None:
            max_adjacent_step = bounded_step_current(finite_decimal(
                args.max_adjacent_current_step_a, "maximum adjacent current step"))
            if max_adjacent_step < 0:
                raise ValueError("maximum adjacent current step cannot be negative")
        maximum_run = args.max_unqualified_current_run
        if maximum_run is not None:
            if not re.fullmatch(r"(?:0|[1-9][0-9]{0,8})", maximum_run):
                raise ValueError("maximum unqualified current run must be an integer from 0 to 999999999")
            maximum_run = int(maximum_run)
        minimum_run = args.min_qualified_current_run
        if minimum_run is not None:
            if not re.fullmatch(r"[1-9][0-9]{0,8}", minimum_run):
                raise ValueError("minimum qualified current run must be an integer from 1 to 999999999")
            minimum_run = int(minimum_run)
        minimum_fraction = None
        if args.min_qualified_current_fraction is not None:
            minimum_fraction = coverage_fraction(args.min_qualified_current_fraction,
                                                 "minimum qualified current fraction")
        window_fraction = None
        if args.min_ordinal_window_current_fraction is not None:
            window_fraction = coverage_fraction(args.min_ordinal_window_current_fraction,
                                               "minimum ordinal window current fraction")
        current_band = None
        if args.observed_current_band is not None:
            endpoints = args.observed_current_band.split(",")
            if len(endpoints) != 2:
                raise ValueError("observed current band requires LOWER_A,UPPER_A")
            lo, hi = (finite_decimal(t, "observed current band endpoint") for t in endpoints)
            if lo > hi:
                raise ValueError("observed current band lower endpoint exceeds upper endpoint")
            current_band = (lo, hi)
        with (audit_input(args.plan, args.plan_sha256, "plan") as plan,
              audit_input(args.samples, args.samples_sha256, "samples") as samples,
              window_input as windows):
            result = audit(plan, samples, acquisition_order=args.acquisition_order,
                           plan_order=args.sequential_plan_order, gap_context=args.ordinal_gap_context,
                           adjacent_current=args.adjacent_current_coverage, window_stream=windows,
                           current_band=current_band, adjacent_band=args.adjacent_band_transitions,
                           max_unqualified_run=maximum_run, min_qualified_fraction=minimum_fraction,
                           min_qualified_run=minimum_run, max_adjacent_step=max_adjacent_step)
        if args.require_complete_ordinal_windows:
            result["all_ordinal_windows_current_complete"] = all(
                window["current_coverage_complete"] for window in result["ordinal_windows"])
        if window_fraction is not None:
            p, q = window_fraction
            result["minimum_ordinal_window_current_fraction"] = {"numerator": p, "denominator": q}
            result["below_minimum_ordinal_window_current_fraction"] = [
                {k: window[k] for k in ("sub_sweep_id", "first_ordinal", "last_ordinal")}
                for window in result["ordinal_windows"] if below_current_fraction(window, window_fraction)
            ]
        if args.require_observed_current_band:
            empty = []
            outside = []
            for block in result["sub_sweeps"]:
                band = block["observed_current_band"]
                if not block["present_by_current_status"]["observed"]:
                    empty.append(block["sub_sweep_id"])
                if band["below_points"] or band["above_points"]:
                    outside.append(block["sub_sweep_id"])
            result["observed_current_band_gate"] = {
                "met": not (empty or outside),
                "without_observed_current": empty,
                "with_outside_current": outside,
            }
        if args.plan_sha256 is not None:
            result["plan_sha256"] = args.plan_sha256
        if args.samples_sha256 is not None:
            result["samples_sha256"] = args.samples_sha256
        if args.ordinal_windows_sha256 is not None:
            result["ordinal_windows_sha256"] = args.ordinal_windows_sha256
    except (OSError, ValueError, csv.Error) as exc:
        print(f"sweep coverage: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int((args.require_complete and not result["all_sub_sweeps_eligible"])
               or not result.get("all_sub_sweeps_within_unqualified_run_limit", True)
               or not result.get("all_ordinal_windows_current_complete", True)
               or not result.get("all_sub_sweeps_meet_qualified_run_minimum", True)
               or not result.get("all_sub_sweeps_meet_adjacent_current_step_limit", True)
               or bool(result.get("below_minimum_qualified_current_fraction"))
               or bool(result.get("below_minimum_ordinal_window_current_fraction"))
               or not result.get("observed_current_band_gate", {}).get("met", True))


if __name__ == "__main__":
    sys.exit(main())
