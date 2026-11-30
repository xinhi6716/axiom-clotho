"""Audit voltage/time-only bipolar sweep geometry without inspecting any current."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat

FIELDS = ("trace_id", "time_s", "voltage_V")
ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}", re.ASCII)
TOKEN = re.compile(r"[+-]?[0-9]{1,18}(?:\.[0-9]{1,30})?", re.ASCII)
MAX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 100_000


def classify(points):
    if len(points) < 4:
        return "too_few_rows", None
    if any(t1 <= t0 for (t0, _), (t1, _) in zip(points, points[1:])):
        return "timestamp_order_not_strict", None
    volts = [v for _, v in points]
    if volts[0] != 0 or volts[-1] != 0:
        return "start_or_end_not_exactly_zero", None
    if min(volts) >= 0 or max(volts) <= 0:
        return "both_voltage_polarities_not_observed", None
    directions = []
    for a, b in zip(volts, volts[1:]):
        sign = (b > a) - (b < a)
        if sign and (not directions or directions[-1] != sign):
            directions.append(sign)
    if directions != [1, -1, 1]:
        return "unresolved_or_extra_voltage_reversal", None
    # Positive apex and negative apex delimit the common descending run.
    # No interpolated crossing is promoted to a measured zero-voltage row.
    high, low = max(volts), min(volts)
    last_high = len(volts) - 1 - volts[::-1].index(high)
    first_low = volts.index(low)
    zeros = volts[last_high + 1:first_low].count(0)
    status = ("bipolar_with_unique_measured_middle_zero" if zeros == 1 else
              "bipolar_with_middle_zero_plateau" if zeros else "bipolar_only_brackets_middle_zero")
    apex_repeat = volts.count(high) > 1 or volts.count(low) > 1
    return status, apex_repeat


def classify_local_clocks(points):
    if points[0][0] != 0:
        return "first_local_clock_not_zero", None
    segments = [[points[0][1]]]
    for (previous, _), (clock, voltage) in zip(points, points[1:]):
        if clock == previous:
            return "tied_local_clock_values", None
        if clock < previous:
            if clock != 0:
                return "clock_rewind_not_to_exact_zero", None
            segments.append([])
        segments[-1].append(voltage)
    if len(segments) != 4:
        return "expected_exactly_four_local_clock_segments", None
    if any(len(leg) < 2 for leg in segments):
        return "insufficient_rows_in_local_clock_segment", None
    if any(left[-1] != right[0] for left, right in zip(segments, segments[1:])):
        return "voltage_mismatch_at_local_clock_reset", None
    up, back, down, return_leg = segments
    if any(v != 0 for v in (up[0], back[-1], down[0], return_leg[-1])):
        return "missing_exact_zero_at_sweep_endpoint_or_middle", None
    for leg, sign in zip(segments, (1, -1, -1, 1)):
        if any(((v1 > v0) - (v1 < v0)) != sign for v0, v1 in zip(leg, leg[1:])):
            return "local_segment_voltage_direction_not_strict", None
    # Strict leg slopes and exact zeros guarantee opposite-sign apices.
    # Each apex is observed in two separate segments, not merged.
    return "four_local_clock_segments_with_matched_voltage_edges", True


def csv_records(path, *, expected_sha256=None):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("input must be a regular file")
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("input exceeds byte limit")
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("geometry input SHA-256 mismatch")
    return csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)


def expected_trace_ids(path):
    """Read an independently frozen capture denominator, without outcomes."""
    reader = csv_records(path)
    if next(reader, []) != ["trace_id"]:
        raise ValueError("expected trace roster requires only trace_id")
    expected = set()
    for count, row in enumerate(reader, 1):
        if count > MAX_ROWS or len(row) != 1 or not ID.fullmatch(row[0]):
            raise ValueError("invalid trace identity or row count in expected trace roster")
        identity = row[0]
        if identity in expected:
            raise ValueError("duplicate trace identity in expected trace roster")
        expected.add(identity)
    if not expected:
        raise ValueError("expected trace roster must not be empty")
    return expected


def trace_roster_support(expected, traces, outcomes):
    present = traces.keys() & expected
    recognized = sum(apex is not None for identity, (_, apex) in zip(traces, outcomes)
                     if identity in present)
    missing, unexpected = len(expected - present), len(traces) - len(present)
    return {
        "expected_traces": len(expected),
        "missing_expected_traces": missing,
        "unexpected_observed_traces": unexpected,
        "present_expected_unrecognized_traces": len(present) - recognized,
        "recognized_expected_traces": recognized,
        "all_and_only_expected_traces_recognized": recognized == len(expected) and not unexpected,
    }


def declared_leg_agreement(path, input_ordinals, inferred):
    reader = csv_records(path)
    header = next(reader, [])
    if len(header) != 3 or set(header) != {"trace_id", "capture_record", "protocol_leg"}:
        raise ValueError("segment roster requires trace_id,capture_record,protocol_leg")
    indices = [header.index(name) for name in ("trace_id", "capture_record", "protocol_leg")]
    declarations = {}
    for count, row in enumerate(reader, 1):
        if count > MAX_ROWS or len(row) != 3:
            raise ValueError("segment roster row limit exceeded or wrong field count")
        identity, ordinal, leg = (row[i] for i in indices)
        if not re.fullmatch(r"[0-9]{1,6}", ordinal) or leg not in {"1", "2", "3", "4"}:
            raise ValueError("segment roster requires record numbers and leg 1–4")
        number = int(ordinal)
        if input_ordinals.get(number) != identity:
            raise ValueError("segment roster does not identify the exact geometry record")
        if number in declarations:
            raise ValueError("duplicate geometry record in segment roster")
        declarations[number] = int(leg)
    if len(declarations) != len(input_ordinals):
        raise ValueError("segment roster must cover every geometry record")
    counts = Counter()
    for number, leg in declarations.items():
        actual = inferred.get(number)
        status = ("local_geometry_unresolved" if actual is None else
                  "declared_leg_matches_local_geometry" if actual == leg else
                  "declared_leg_conflicts_with_local_geometry")
        counts[status] += 1
    return dict(sorted(counts.items()))


def declared_cadences(spec, label="cadence"):
    result = {}
    for leg, lower, upper in spec or ():
        if leg not in {"1", "2", "3", "4"} or not TOKEN.fullmatch(lower) or not TOKEN.fullmatch(upper):
            raise ValueError(f"local {label} requires leg 1–4 and exact fixed-point bounds")
        lo, hi = Fraction(lower), Fraction(upper)
        if not 0 < lo <= hi:
            raise ValueError(f"local {label} bounds must be positive and ordered")
        leg = int(leg)
        if leg in result:
            raise ValueError(f"duplicate {label} declaration for one local leg")
        result[leg] = lo, hi
    return result


def local_cadence_support(traces, outcomes, cadences, *, measure="clock_gap"):
    fields = {
        "clock_gap": "within_segment_gap_counts_by_leg",
        "voltage_step": "within_segment_voltage_step_counts_by_leg",
        "voltage_slew": "within_segment_absolute_voltage_slew_counts_by_leg",
    }
    field = fields[measure]
    counts = {leg: Counter() for leg in cadences}
    successful = 0
    for points, (status, _) in zip(traces.values(), outcomes):
        if status != "four_local_clock_segments_with_matched_voltage_edges":
            continue
        successful += 1
        leg = 1
        for (before, voltage_before), (after, voltage_after) in zip(points, points[1:]):
            if after < before:
                leg += 1
                continue
            if leg not in cadences:
                continue
            lo, hi = cadences[leg]
            # Decimal subtraction would round under the ambient decimal context.
            dt = Fraction(after) - Fraction(before)
            if measure == "clock_gap":
                value = dt
            else:
                value = abs(Fraction(voltage_after) - Fraction(voltage_before))
                if measure == "voltage_slew":
                    # dt is strictly positive within a recognized leg; cross multiply
                    # rather than rounding the ratio or inferring a physical clock.
                    lo, hi = lo * dt, hi * dt
            result = "below" if value < lo else "above" if value > hi else "within"
            counts[leg][result] += 1
    report = {
        "traces_with_usable_local_geometry": successful,
        "traces_without_usable_local_geometry": len(traces) - successful,
        field: {
            str(leg): dict(sorted(bucket.items())) for leg, bucket in sorted(counts.items())
        },
    }
    if measure == "clock_gap":
        report["intersegment_cadence_verified"] = False
    if measure == "voltage_slew":
        report["physical_time_unit_verified"] = False
        report["intersegment_slew_verified"] = False
    return report


def apex_support(traces, outcomes, limits):
    if len(limits) != 4 or not all(TOKEN.fullmatch(token) for token in limits):
        raise ValueError("voltage apex bounds require four fixed-point voltages")
    positive_lo, positive_hi, negative_lo, negative_hi = map(Decimal, limits)
    if not 0 < positive_lo <= positive_hi or not negative_lo <= negative_hi < 0:
        raise ValueError("voltage apex bands must be ordered and strictly signed")
    counts = dict.fromkeys(("both_within", "positive_outside", "negative_outside",
                            "both_outside", "unresolved_geometry"), 0)
    for points, (_, recognized) in zip(traces.values(), outcomes):
        if recognized is None:
            key = "unresolved_geometry"
        else:
            positive = positive_lo <= max(v for _, v in points) <= positive_hi
            negative = negative_lo <= min(v for _, v in points) <= negative_hi
            key = ("both_within" if positive and negative else
                   "negative_outside" if positive else "positive_outside" if negative else "both_outside")
        counts[key] += 1
    return counts


def bracket_support(traces, outcomes, limit):
    if not TOKEN.fullmatch(limit) or Decimal(limit) <= 0:
        raise ValueError("maximum middle-zero bracket must be a positive fixed-point voltage")
    maximum = Fraction(Decimal(limit))
    counts = dict.fromkeys(("within_maximum_bracket_span", "above_maximum_bracket_span",
                            "unique_measured_middle_zero", "middle_zero_plateau",
                            "unresolved_geometry"), 0)
    for points, (status, _) in zip(traces.values(), outcomes):
        if status == "bipolar_only_brackets_middle_zero":
            # The recognized +,-,+ geometry ensures exactly one direct
            # positive-to-negative step in the central descending traversal.
            a, b = next((v0, v1) for (_, v0), (_, v1) in zip(points, points[1:]) if v0 > 0 > v1)
            key = ("within_maximum_bracket_span" if Fraction(a) - Fraction(b) <= maximum
                   else "above_maximum_bracket_span")
        elif status == "bipolar_with_unique_measured_middle_zero":
            key = "unique_measured_middle_zero"
        elif status == "bipolar_with_middle_zero_plateau":
            key = "middle_zero_plateau"
        else:
            key = "unresolved_geometry"
        counts[key] += 1
    return counts


def local_leg_row_support(traces, outcomes, expected):
    if len(expected) != 4 or any(type(n) is not int or n < 2 for n in expected) or sum(expected) > MAX_ROWS:
        raise ValueError("expected local leg rows must be at least two per leg and within the input row limit")
    result = {"expected_rows_by_leg": list(expected), "all_legs_match": 0,
              "traces_with_leg_row_mismatch": 0, "unresolved_geometry": 0,
              "too_few_by_leg": [0] * 4, "too_many_by_leg": [0] * 4}
    for points, (status, _) in zip(traces.values(), outcomes):
        if status != "four_local_clock_segments_with_matched_voltage_edges":
            result["unresolved_geometry"] += 1
            continue
        sizes = [1]
        for (prior, _), (time, _) in zip(points, points[1:]):
            if time < prior:
                sizes.append(0)
            sizes[-1] += 1
        mismatched = False
        for leg, (target, size) in enumerate(zip(expected, sizes)):
            if target != size:
                mismatched = True
                result["too_few_by_leg" if size < target else "too_many_by_leg"][leg] += 1
        result["traces_with_leg_row_mismatch" if mismatched else "all_legs_match"] += 1
    return result


def local_return_grid_support(traces, outcomes):
    """Compare exact interior voltage grids within each accepted trace."""
    polarities = ("positive", "negative")
    report = {
        "traces_with_usable_local_geometry": 0,
        "traces_without_usable_local_geometry": 0,
        "by_polarity": {polarity: dict.fromkeys((
            "shared_interior_voltage_pairs", "outbound_only_interior_voltages",
            "return_only_interior_voltages", "traces_with_identical_nonempty_interior_grids",
            "traces_with_partially_shared_interior_grids",
            "traces_with_no_shared_interior_voltages",
            "traces_with_both_interior_grids_empty",
        ), 0) for polarity in polarities},
    }
    for points, (status, _) in zip(traces.values(), outcomes):
        if status != "four_local_clock_segments_with_matched_voltage_edges":
            report["traces_without_usable_local_geometry"] += 1
            continue
        report["traces_with_usable_local_geometry"] += 1
        legs = [[points[0][1]]]
        for (prior, _), (clock, voltage) in zip(points, points[1:]):
            if clock < prior:
                legs.append([])
            legs[-1].append(voltage)
        for polarity, index in zip(polarities, (0, 2)):
            outbound, back = (set(leg[1:-1]) for leg in legs[index:index + 2])
            shared = len(outbound & back)
            tally = report["by_polarity"][polarity]
            tally["shared_interior_voltage_pairs"] += shared
            tally["outbound_only_interior_voltages"] += len(outbound) - shared
            tally["return_only_interior_voltages"] += len(back) - shared
            if not outbound and not back:
                key = "traces_with_both_interior_grids_empty"
            elif not shared:
                key = "traces_with_no_shared_interior_voltages"
            elif outbound == back:
                key = "traces_with_identical_nonempty_interior_grids"
            else:
                key = "traces_with_partially_shared_interior_grids"
            tally[key] += 1
    return report


def local_return_duration_support(traces, outcomes, limits):
    """Compare durations over the same exact voltage interval, never across clocks."""
    if len(limits) != 2 or any(not TOKEN.fullmatch(x) for x in limits):
        raise ValueError("return-duration ratio band needs two exact fixed-point bounds")
    lo, hi = map(Fraction, limits)
    if not 0 < lo <= hi:
        raise ValueError("return-duration ratio bounds must be positive and ordered")
    def tally():
        return dict.fromkeys(("below", "within", "above"), 0)
    report = {
        "ratio_definition": "return_elapsed_over_outbound_elapsed",
        "traces_with_usable_local_geometry": 0,
        "traces_without_usable_local_geometry": 0,
        "by_polarity": {sign: {"single_step_spans": tally(),
                               "spans_with_unmatched_interior_rows": tally(),
                               "traces_with_any_span_outside_band": 0}
                        for sign in ("positive", "negative")},
        "physical_time_unit_verified": False,
        "cross_reset_duration_verified": False,
    }
    for points, (status, _) in zip(traces.values(), outcomes):
        if status != "four_local_clock_segments_with_matched_voltage_edges":
            report["traces_without_usable_local_geometry"] += 1
            continue
        report["traces_with_usable_local_geometry"] += 1
        legs = [{}]
        previous = None
        for t, v in points:
            if previous is not None and t < previous:
                legs.append({})
            legs[-1][v] = (len(legs[-1]), Fraction(t))
            previous = t
        for polarity, index in (("positive", 0), ("negative", 2)):
            outbound, back = legs[index:index + 2]
            landmarks = sorted(outbound.keys() & back.keys())
            bucket = report["by_polarity"][polarity]
            has_outside = False
            for left, right in zip(landmarks, landmarks[1:]):
                o1, ot1 = outbound[left]
                o2, ot2 = outbound[right]
                r1, rt1 = back[left]
                r2, rt2 = back[right]
                outbound_dt, return_dt = abs(ot2 - ot1), abs(rt2 - rt1)
                matched_steps = abs(o2 - o1) == 1 and abs(r2 - r1) == 1
                span = "single_step_spans" if matched_steps else "spans_with_unmatched_interior_rows"
                result = ("below" if return_dt < lo * outbound_dt else
                          "above" if return_dt > hi * outbound_dt else "within")
                bucket[span][result] += 1
                has_outside |= result != "within"
            bucket["traces_with_any_span_outside_band"] += has_outside
    return report


def audit(path, *, local_clocks=False, segment_roster=None, expected_geometry_sha256=None, cadence_spec=None, apex_bands=None, bracket_limit=None, local_leg_rows=None, voltage_step_spec=None, expected_trace_roster=None, compare_local_return_grids=False, voltage_slew_spec=None, return_duration_ratio_band=None):
    expected = expected_trace_ids(expected_trace_roster) if expected_trace_roster is not None else None
    if bracket_limit is not None and local_clocks:
        raise ValueError("middle-zero bracket diagnostic requires global-clock geometry")
    if local_leg_rows is not None and not local_clocks:
        raise ValueError("local leg row counts require confirmed local clocks")
    if compare_local_return_grids and not local_clocks:
        raise ValueError("return-grid comparison requires confirmed local clocks")
    if return_duration_ratio_band is not None and not local_clocks:
        raise ValueError("return-duration comparison requires confirmed local clocks")
    steps = declared_cadences(voltage_step_spec, "voltage step")
    if steps and not local_clocks:
        raise ValueError("local voltage step requires confirmed local clocks")
    slews = declared_cadences(voltage_slew_spec, "voltage slew")
    if slews and not local_clocks:
        raise ValueError("local voltage slew requires confirmed local clocks")
    cadences = declared_cadences(cadence_spec)
    if cadences and not local_clocks:
        raise ValueError("local cadence requires confirmed local clocks")
    if segment_roster is not None and (not local_clocks or expected_geometry_sha256 is None):
        raise ValueError("segment roster requires confirmed local clocks and a trusted geometry SHA-256")
    if expected_geometry_sha256 is not None and not re.fullmatch(r"[a-f0-9]{64}", expected_geometry_sha256):
        raise ValueError("expected geometry SHA-256 must be 64 lowercase hexadecimal digits")
    reader = csv_records(path, expected_sha256=expected_geometry_sha256)
    header = next(reader, [])
    if len(header) != len(FIELDS) or set(header) != set(FIELDS):
        raise ValueError("input requires exactly trace_id,time_s,voltage_V; omit all current labels")
    columns = [header.index(field) for field in FIELDS]
    traces = defaultdict(list)
    trace_records = defaultdict(list)
    for n, row in enumerate(reader, 1):
        if n > MAX_ROWS or len(row) != len(FIELDS):
            raise ValueError("row limit exceeded or wrong field count")
        identity, time, voltage = (row[i] for i in columns)
        if not ID.fullmatch(identity) or not TOKEN.fullmatch(time) or not TOKEN.fullmatch(voltage):
            raise ValueError("expected opaque trace identity and exact fixed-point time/voltage")
        elapsed, bias = Decimal(time), Decimal(voltage)
        if elapsed < 0:
            raise ValueError("time cannot be negative")
        traces[identity].append((elapsed, bias))
        if segment_roster is not None:
            trace_records[identity].append(n)
    if not traces and expected is None:
        raise ValueError("no voltage/time traces")
    classify_trace = classify_local_clocks if local_clocks else classify
    outcomes = [classify_trace(trace) for trace in traces.values()]
    report = {
        "schema": "clotho.rram_bipolar_sweep_preflight.v1",
        "declared_traces": len(traces),
        "traces_by_geometry": dict(sorted(Counter(status for status, _ in outcomes).items())),
        "recognized_bipolar_traces_with_repeated_apex": sum(apex is True for _, apex in outcomes),
        "recognized_bipolar_traces_with_unique_apices": sum(apex is False for _, apex in outcomes),
    }
    if expected is not None:
        report["expected_trace_roster_support"] = trace_roster_support(expected, traces, outcomes)
    if local_clocks:
        report["clock_interpretation"] = "four_declared_local_clocks"
        report["intersegment_elapsed_time_verified"] = False
        report["physical_time_unit_verified"] = False
    if segment_roster is not None:
        input_ordinals, inferred = {}, {}
        for (identity, points), (status, _) in zip(traces.items(), outcomes):
            ordinals = trace_records[identity]
            input_ordinals.update((ordinal, identity) for ordinal in ordinals)
            if status == "four_local_clock_segments_with_matched_voltage_edges":
                leg, previous = 1, points[0][0]
                for ordinal, (clock, _) in zip(ordinals, points):
                    if clock < previous:
                        leg += 1
                    inferred[ordinal] = leg
                    previous = clock
        report["declared_segment_roster_support_by_record"] = declared_leg_agreement(
            segment_roster, input_ordinals, inferred
        )
    if cadences:
        report["declared_local_cadence_support"] = local_cadence_support(traces, outcomes, cadences)
    if apex_bands is not None:
        report["declared_voltage_apex_support"] = apex_support(traces, outcomes, apex_bands)
    if bracket_limit is not None:
        report["declared_middle_zero_bracket_support"] = bracket_support(traces, outcomes, bracket_limit)
    if local_leg_rows is not None:
        report["declared_local_leg_row_support"] = local_leg_row_support(traces, outcomes, local_leg_rows)
    if steps:
        report["declared_local_voltage_step_support"] = local_cadence_support(
            traces, outcomes, steps, measure="voltage_step"
        )
    if slews:
        report["declared_local_voltage_slew_support"] = local_cadence_support(
            traces, outcomes, slews, measure="voltage_slew"
        )
    if compare_local_return_grids:
        report["local_return_grid_support"] = local_return_grid_support(traces, outcomes)
    if return_duration_ratio_band is not None:
        report["local_return_duration_support"] = local_return_duration_support(
            traces, outcomes, return_duration_ratio_band)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Trace names are not verified devices. Geometric reversals are not switching events; "
        "a zero bracket does not establish a measured zero anchor."
    ))
    parser.add_argument("csv", type=Path)
    parser.add_argument("--confirmed-four-local-segment-clocks", action="store_true",
                        help="confirm a source protocol with three documented rewinds to local zero")
    parser.add_argument("--expected-trace-roster", type=Path,
                        help="independent trace_id-only capture plan; fail if any trace is missing, "
                             "unexpected, or has unrecognized geometry")
    parser.add_argument("--segment-roster", type=Path,
                        help="compare a complete independently declared protocol leg per input data record")
    parser.add_argument("--expected-geometry-sha256",
                        help="bind segment roster positions to previously trusted exact geometry bytes")
    parser.add_argument("--local-cadence", action="append", nargs=3, metavar=("LEG", "MIN", "MAX"),
                        help="closed gap bounds in declared local-clock units, never across resets")
    parser.add_argument("--declared-voltage-apex-bands", nargs=4,
                        metavar=("POS_MIN", "POS_MAX", "NEG_MIN", "NEG_MAX"),
                        help="compare observed apices with declared closed voltage bands; diagnostic only")
    parser.add_argument("--maximum-middle-zero-bracket-v",
                        help="closed span cap for an observed direct zero bracket; global-clock diagnostic only")
    parser.add_argument("--expected-local-leg-rows", nargs=4, type=int, metavar="N",
                        help="expected rows on each of four confirmed local legs, including both endpoints")
    parser.add_argument("--local-voltage-step-v", action="append", nargs=3, metavar=("LEG", "MIN", "MAX"),
                        help="closed absolute voltage-step bounds on one local leg, never across resets")
    parser.add_argument("--local-voltage-slew", action="append", nargs=3, metavar=("LEG", "MIN", "MAX"),
                        help="closed absolute voltage-change / local-clock-gap bounds on one confirmed "
                             "local leg, never across resets; diagnostic only")
    parser.add_argument("--compare-local-return-voltage-grids", action="store_true",
                        help="count exact shared and one-sided interior voltages within each trace/polarity; "
                             "requires confirmed local clocks, excludes zeros and the shared apex")
    parser.add_argument("--local-return-duration-ratio-band", nargs=2, metavar=("MIN", "MAX"),
                        help="closed return/outbound duration ratio band at common voltage landmarks; "
                             "requires confirmed local clocks, diagnostic only")
    args = parser.parse_args()
    try:
        report = audit(args.csv, local_clocks=args.confirmed_four_local_segment_clocks,
                       segment_roster=args.segment_roster, expected_geometry_sha256=args.expected_geometry_sha256,
                       cadence_spec=args.local_cadence, apex_bands=args.declared_voltage_apex_bands,
                       bracket_limit=args.maximum_middle_zero_bracket_v, local_leg_rows=args.expected_local_leg_rows,
                       voltage_step_spec=args.local_voltage_step_v, expected_trace_roster=args.expected_trace_roster,
                       compare_local_return_grids=args.compare_local_return_voltage_grids,
                       voltage_slew_spec=args.local_voltage_slew,
                       return_duration_ratio_band=args.local_return_duration_ratio_band)
    except (OSError, UnicodeError, csv.Error):
        parser.exit(2, "error: input could not be read as UTF-8 CSV\n")
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    support = report.get("expected_trace_roster_support")
    return int(support is not None and not support["all_and_only_expected_traces_recognized"])


if __name__ == "__main__":
    raise SystemExit(main())
