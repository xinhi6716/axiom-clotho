"""Audit declared chamber-monitor intervals, not device temperature or retention."""
import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
from pathlib import Path
import re

ABSOLUTE_ZERO_C = Decimal("-273.15")
MONITOR_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}", re.ASCII)


def read_csv(path, fields):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(fields):
            raise ValueError(f"expected columns: {','.join(fields)}")
        for row in reader:
            if None in row or any(value is None or not value.strip() for value in row.values()):
                raise ValueError(f"incomplete row at line {reader.line_num}")
            yield row


def number(token):
    value = Decimal(token)
    if not value.is_finite():
        raise ValueError("numeric fields must be finite")
    return value


def exact_decimal(value, quantity):
    parts = value.as_tuple()
    if abs(parts.exponent) > 120 or len(parts.digits) > 120:
        raise ValueError(f"{quantity} metadata exceeds exact arithmetic limits")
    return Fraction(value)


def exact_celsius(value):
    return exact_decimal(value, "Celsius")


def rational_record(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


def clock_identity(row):
    key = (row["clock_id"], row["clock_epoch"])
    if any(not MONITOR_ID.fullmatch(token) or token.casefold() == "unknown" for token in key):
        raise ValueError("clock and epoch identities must be known")
    return key


def shared_group_status(episodes, offset_hi):
    """Summarize observed support under one common correction for this group."""
    observed = [row for row in episodes if row is not None]
    if not observed:
        return "no_observed_blocks"
    lo = max(row[0] for row in observed)
    band_lo = max(row[1] for row in observed)
    band_hi = min(row[2] for row in observed)
    if max(lo, band_lo) > min(offset_hi, band_hi):
        # An observed contradiction is conclusive even if other blocks are missing.
        if all(max(lo, low) <= min(offset_hi, high) for _, low, high, _ in observed):
            return "cross_episode_offset_conflict"
        return "incompatible_observed_band"
    if len(observed) != len(episodes) or any(row[3] for row in observed):
        return "incomplete_observation"
    if band_lo <= lo and offset_hi <= band_hi:
        return "complete_in_band"
    return "possible_not_certified"


def audit(plan_path, monitor_path, *, sensor_error=None, require_monitor_identity=False,
          diagnose_gap_topology=False, shared_offset=None, require_monitor_timebase=False,
          diagnose_gap_duration=False, diagnose_cross_episode_offset=False):
    if diagnose_cross_episode_offset and (shared_offset is None or not require_monitor_timebase):
        raise ValueError("cross-episode offset requires the shared offset range and monitor timebase")
    if require_monitor_timebase and not require_monitor_identity:
        raise ValueError("monitor timebase requires a frozen monitor identity")
    source_field = ("monitor_id",) if require_monitor_identity else ()
    if require_monitor_timebase:
        source_field += ("clock_id", "clock_epoch")
    if sensor_error is not None:
        sensor_error = exact_celsius(number(sensor_error))
        if sensor_error < 0:
            raise ValueError("sensor error bound must be nonnegative")
    if shared_offset is not None:
        if sensor_error is not None or not require_monitor_identity:
            raise ValueError("shared offset requires a frozen monitor and no independent error bound")
        offset_lo, offset_hi = (exact_celsius(number(token)) for token in shared_offset)
        if offset_lo > offset_hi:
            raise ValueError("offset minimum exceeds maximum")
    plan = {}
    planned_monitor, planned_clock = {}, {}
    for row in read_csv(plan_path, ("episode", "start_s", "end_s", "min_c", "max_c") + source_field):
        name = row["episode"]
        start, end, low, high = map(number, (row["start_s"], row["end_s"], row["min_c"], row["max_c"]))
        if name in plan or start < 0 or not start < end or low > high or high < ABSOLUTE_ZERO_C:
            raise ValueError("invalid or duplicate planned episode")
        if sensor_error is not None or shared_offset is not None:
            low, high = map(exact_celsius, (low, high))
        if diagnose_gap_duration:
            start, end = (exact_decimal(value, "time") for value in (start, end))
        plan[name] = (start, end, low, high)
        if require_monitor_identity:
            monitor_id = row["monitor_id"]
            if not MONITOR_ID.fullmatch(monitor_id) or monitor_id.lower() == "unknown":
                raise ValueError("expected monitor identity must be known")
            planned_monitor[name] = monitor_id
        if require_monitor_timebase:
            planned_clock[name] = clock_identity(row)
    if not plan:
        raise ValueError("plan must name at least one episode")
    windows = {name: [] for name in plan}
    wrong_monitor = incompatible_timebase = 0
    for row in read_csv(monitor_path, ("episode", "start_s", "end_s", "observed_min_c", "observed_max_c") + source_field):
        name = row["episode"]
        start, end, low, high = map(number, (
            row["start_s"], row["end_s"], row["observed_min_c"], row["observed_max_c"]
        ))
        if name not in plan or start < 0 or not start < end or low > high:
            raise ValueError("invalid monitor interval or unplanned episode")
        if sensor_error is not None or shared_offset is not None:
            low, high = map(exact_celsius, (low, high))
        if require_monitor_identity:
            monitor_id = row["monitor_id"]
            if not MONITOR_ID.fullmatch(monitor_id):
                raise ValueError("malformed logged monitor identity")
            if require_monitor_timebase and clock_identity(row) != planned_clock[name]:
                # The seconds are relative to another clock/epoch; they
                # cannot establish even temporal overlap here.
                incompatible_timebase += 1
                continue
            if monitor_id != planned_monitor[name]:
                planned_start, planned_end = plan[name][:2]
                wrong_monitor += start < planned_end and end > planned_start
                continue
        if diagnose_gap_duration:
            start, end = (exact_decimal(value, "time") for value in (start, end))
        windows[name].append((start, end, low, high))
    counts = {"complete_in_band": 0, "unobserved_gap": 0, "out_of_band": 0, "gap_and_out_of_band": 0}
    if sensor_error is not None or shared_offset is not None:
        counts.update(uncertain_band=0, gap_and_uncertain_band=0)
    joint_conflict = 0
    patterns = Counter()
    calibration_groups = defaultdict(list)
    planned_duration = gap_duration = longest_gap = Fraction(0)

    def record_gap(duration):
        nonlocal gap_duration, longest_gap
        gap_duration += duration
        longest_gap = max(longest_gap, duration)
    for name, (start, end, low, high) in plan.items():
        cursor = start
        if diagnose_gap_duration:
            planned_duration += end - start
        leading = interior = has_block = outside_band = uncertain = False
        if shared_offset is not None:
            physical_lo = offset_lo
            # Unrestricted intersection of band constraints; clip to
            # physically possible offsets only after all windows are read.
            band_lo = band_hi = None
            all_local_nonempty = True
        for left, right, seen_low, seen_high in sorted(windows[name]):
            if right <= start or left >= end:
                continue
            # Under the declared extrema error bound, even the warmest
            # possible true minimum must be physically attainable.
            warmest_minimum = seen_low if sensor_error is None else seen_low + sensor_error
            if shared_offset is None and warmest_minimum < ABSOLUTE_ZERO_C:
                raise ValueError("reported minimum cannot represent a physical Celsius temperature")
            # An extrema window straddling a plan boundary cannot be clipped:
            # its out-of-band observation might lie outside the planned window.
            if left < start or right > end:
                raise ValueError("monitor interval straddles planned window boundary")
            if left < cursor:
                raise ValueError("overlapping monitor intervals within planned window")
            if left > cursor:
                if diagnose_gap_duration:
                    record_gap(left - cursor)
                if has_block:
                    interior = True
                else:
                    leading = True
            has_block = True
            if shared_offset is not None:
                physical_lo = max(physical_lo, Fraction(ABSOLUTE_ZERO_C) - seen_low)
                required_lo, required_hi = low - seen_low, high - seen_high
                band_lo = required_lo if band_lo is None else max(band_lo, required_lo)
                band_hi = required_hi if band_hi is None else min(band_hi, required_hi)
                all_local_nonempty &= required_lo <= required_hi
            elif sensor_error is None:
                outside_band |= seen_low < low or seen_high > high
            else:
                # The true extrema satisfy absolute_zero <= minimum <= maximum.
                # Since the recorded extrema are ordered and have the same
                # absolute error bound, the clipped min/max bounds preserve
                # endpoint order. Both the outer and inner extrema checks are
                # sharp: any value outside that physical support is impossible.
                coldest_minimum = max(Fraction(ABSOLUTE_ZERO_C), seen_low - sensor_error)
                coldest_maximum = max(Fraction(ABSOLUTE_ZERO_C), seen_high - sensor_error)
                warmest_maximum = seen_high + sensor_error
                outside_band |= warmest_minimum < low or coldest_maximum > high
                uncertain |= coldest_minimum < low or warmest_maximum > high
            cursor = right
        if shared_offset is not None and has_block:
            if physical_lo > offset_hi:
                raise ValueError("no declared offset is physically possible")
            outside_band = max(physical_lo, band_lo) > min(offset_hi, band_hi)
            uncertain = not outside_band and (band_lo > physical_lo or band_hi < offset_hi)
            # Every window admits some offset in the same physical range,
            # but the windows may require different offsets.
            joint_conflict += (outside_band and all_local_nonempty
                               and band_lo <= offset_hi and band_hi >= physical_lo)
        trailing = cursor < end
        if diagnose_gap_duration and trailing:
            record_gap(end - cursor)
        gap = leading or interior or trailing
        if diagnose_gap_topology:
            present = [label for label, exists in (("leading", leading), ("interior", interior),
                                                   ("trailing", trailing)) if exists]
            pattern = ("+".join(present) or "no_gap") if has_block else "no_intersecting_monitor_blocks"
            patterns[pattern] += 1
        key = ("gap_and_out_of_band" if gap and outside_band else
               "unobserved_gap" if gap else "out_of_band" if outside_band else "complete_in_band")
        if uncertain and not outside_band:
            key = "gap_and_uncertain_band" if gap else "uncertain_band"
        counts[key] += 1
        if diagnose_cross_episode_offset:
            key = (planned_monitor[name], *planned_clock[name])
            calibration_groups[key].append((physical_lo, band_lo, band_hi, gap) if has_block else None)
    result = {"planned_episodes": len(plan), "by_monitor_status": counts}
    if require_monitor_identity:
        result["wrong_monitor_intersecting_blocks"] = wrong_monitor
    if require_monitor_timebase:
        result["incompatible_timebase_blocks"] = incompatible_timebase
    if diagnose_gap_topology:
        result["episodes_by_monitor_gap_pattern"] = dict(patterns)
    if diagnose_gap_duration:
        result["monitor_duration_support"] = {
            "unit": "seconds",
            "denominator": "sum_of_planned_episode_durations",
            "planned": rational_record(planned_duration),
            "observed": rational_record(planned_duration - gap_duration),
            "unobserved": rational_record(gap_duration),
            "largest_contiguous_unobserved_within_episode": rational_record(longest_gap),
        }
    if shared_offset is not None:
        result["episodes_with_joint_offset_conflict"] = joint_conflict
    if diagnose_cross_episode_offset:
        result["cross_episode_offset_support"] = {
            "monitor_timebases": len(calibration_groups),
            "by_status": dict(Counter(shared_group_status(rows, offset_hi)
                                      for rows in calibration_groups.values())),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path, help="frozen episode windows and allowed Celsius bands")
    parser.add_argument("--monitor", required=True, type=Path,
                        help="certified contiguous time-block extrema on the declared episode-relative clock")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--sensor-error-bound-c",
                        help="certified uniform absolute Celsius error bound on monitored extrema; "
                             "ambiguous bands are not counted as complete in-band")
    calibration.add_argument("--shared-offset-range-c", nargs=2, metavar=("MIN", "MAX"),
                             help="certified additive correction shared by all windows in one episode; "
                                  "requires --require-monitor-identity")
    parser.add_argument("--require-monitor-identity", action="store_true",
                        help="require a final monitor_id column in both files; only the planned monitor covers an episode")
    parser.add_argument("--require-monitor-timebase", action="store_true",
                        help="require clock_id,clock_epoch after monitor_id in both files; "
                             "requires --require-monitor-identity")
    parser.add_argument("--diagnose-gap-topology", action="store_true",
                        help="distinguish missing leading, interior, and trailing coverage")
    parser.add_argument("--diagnose-gap-duration", action="store_true",
                        help="report exact elapsed coverage of the planned windows; observed includes all "
                             "eligible blocks, even out-of-band, and does not imply specimen temperature")
    parser.add_argument("--diagnose-cross-episode-offset", action="store_true",
                        help="assume one stable correction per planned monitor/clock/epoch across episodes; "
                             "requires a shared offset range and frozen monitor timebase")
    args = parser.parse_args()
    try:
        result = audit(args.plan, args.monitor, sensor_error=args.sensor_error_bound_c,
                       require_monitor_identity=args.require_monitor_identity,
                       diagnose_gap_topology=args.diagnose_gap_topology,
                       shared_offset=args.shared_offset_range_c,
                       require_monitor_timebase=args.require_monitor_timebase,
                       diagnose_gap_duration=args.diagnose_gap_duration,
                       diagnose_cross_episode_offset=args.diagnose_cross_episode_offset)
    except (OSError, ValueError, InvalidOperation, csv.Error):
        parser.exit(2, "invalid thermal metadata: check input files and declared intervals\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["by_monitor_status"]["complete_in_band"] != result["planned_episodes"])


if __name__ == "__main__":
    raise SystemExit(main())
