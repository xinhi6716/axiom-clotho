"""Check status and range metadata for declared early/late read pairs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re


FAULTS = {"compliance", "overrange", "settling"}
ROLES = ("early", "late")
SOURCE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}", re.ASCII)
TICK = re.compile(r"[0-9]{1,19}", re.ASCII)
MAX_STATUS_ROWS = 200_000
APERTURE_FIELDS = ("pair", "role", "clock", "epoch", "start_tick", "end_tick")


def status_flags(status):
    if status == "settled":
        return set()
    if status == "unknown":
        return {"unknown_status"}
    tokens = status.split("+")
    flags = set(tokens)
    if len(flags) != len(tokens) or not flags <= FAULTS:
        raise ValueError
    return flags


def records(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(fields):
            raise ValueError
        for row in reader:
            if None in row or any(value is None or not value.strip() for value in row.values()):
                raise ValueError
            yield row


def native_window(row, plan):
    pair, role, clock, epoch, start, end = (row[key] for key in APERTURE_FIELDS)
    if (pair not in plan or role not in ROLES
            or not all(SOURCE.fullmatch(label) and label.casefold() != "unknown"
                       for label in (clock, epoch))
            or not TICK.fullmatch(start) or not TICK.fullmatch(end)
            or int(start) >= int(end)):
        raise ValueError
    return (pair, role), (clock, epoch), int(start), int(end)


def aperture_evidence(aperture_path, status_path, plan):
    apertures = {}
    windows = defaultdict(list)
    for row in records(aperture_path, APERTURE_FIELDS):
        key, source, start, end = native_window(row, plan)
        if key in apertures:
            raise ValueError
        apertures[key] = source, start, end
    for number, row in enumerate(records(status_path, APERTURE_FIELDS + ("status",)), 1):
        if number > MAX_STATUS_ROWS:
            raise ValueError
        key, source, start, end = native_window(row, plan)
        windows[key].append((source, start, end, status_flags(row["status"])))
    return apertures, windows


def aperture_reasons(aperture, windows):
    """Classify coverage on the matched timebase, only inside the aperture."""
    if aperture is None:
        return {"missing_aperture"}
    source, start, end = aperture
    flags, clipped = set(), []
    for clock, left, right, evidence in windows:
        if clock != source:
            flags.add("incompatible_timebase")
        elif start < right and left < end:
            clipped.append((max(left, start), min(right, end)))
            flags.update(evidence)
    cursor = start
    for left, right in sorted(clipped):
        if left > cursor:
            flags.add("unobserved_aperture")
        elif left < cursor:
            flags.add("overlapping_status_windows")
        cursor = max(cursor, right)
    if cursor < end:
        flags.add("unobserved_aperture")
    return flags


def aperture_order(early, late):
    """Check chronology only within one native clock and epoch."""
    if early is None or late is None:
        return "missing_aperture"
    early_source, start_early, end_early = early
    late_source, start_late, end_late = late
    if early_source != late_source:
        return "incomparable_aperture_timebases"
    if end_early <= start_late:
        return "ordered_nonoverlapping"
    if end_late <= start_early:
        return "reversed_order"
    return "overlapping_apertures"


def aperture_elapsed_status(early, late, band):
    """Compare a closed elapsed band with all differences of two half-open apertures."""
    if early is None or late is None:
        return "missing_aperture"
    early_source, start_early, end_early = early
    late_source, start_late, end_late = late
    if early_source != late_source:
        return "incomparable_aperture_timebases"
    # Integration can use times anywhere in the half-open apertures, not
    # just integer tick markers. Neither extreme difference is attainable.
    low, high = start_late - end_early, end_late - start_early
    minimum, maximum = band
    if high <= minimum or low >= maximum:
        return "outside_band"
    if minimum <= low and high <= maximum:
        return "within_band"
    return "ambiguous_band"


def audit(plan_path, quality_path, *, require_profile=False, aperture_path=None,
          status_path=None, require_ordered_apertures=False, elapsed_band=None):
    if (aperture_path is None) != (status_path is None):
        raise ValueError
    check_aperture = aperture_path is not None
    if require_ordered_apertures and not check_aperture:
        raise ValueError("ordered aperture check requires both aperture sidecars")
    if elapsed_band is not None:
        if (not check_aperture or not isinstance(elapsed_band, (tuple, list))
                or len(elapsed_band) != 2
                or any(type(tick) is not int or not 0 <= tick < 10**19 for tick in elapsed_band)
                or elapsed_band[0] > elapsed_band[1]):
            raise ValueError("elapsed band needs ordered nonnegative integer limits and both aperture sidecars")
    profile_field = ("profile",) if require_profile else ()
    plan = {}
    for row in records(plan_path, ("pair", "expected_range") + profile_field):
        key = row["pair"]
        if key in plan or row["expected_range"] == "unknown":
            raise ValueError
        profile = row.get("profile")
        if require_profile and profile.casefold() == "unknown":
            raise ValueError
        plan[key] = row["expected_range"], profile
    if not plan:
        raise ValueError
    reads = {}
    for row in records(quality_path, ("pair", "role", "status", "range") + profile_field):
        pair, role = row["pair"], row["role"]
        if (pair not in plan or role not in ROLES
                or (pair, role) in reads):
            raise ValueError
        reads[pair, role] = (status_flags(row["status"]), row["range"], row.get("profile"))

    apertures, windows = aperture_evidence(aperture_path, status_path, plan) if check_aperture else ({}, {})
    aperture_counts = dict.fromkeys(("missing_aperture", "incompatible_timebase", "unobserved_aperture",
                                    "overlapping_status_windows", "unknown_status", "compliance",
                                    "overrange", "settling"), 0)
    complete_with_aperture = complete_with_order = complete_with_elapsed = 0
    elapsed_counts = dict.fromkeys(("within_band", "outside_band", "ambiguous_band",
                                   "missing_aperture", "incomparable_aperture_timebases"), 0)
    order_counts = dict.fromkeys(("ordered_nonoverlapping", "missing_aperture",
                                 "incomparable_aperture_timebases", "reversed_order",
                                 "overlapping_apertures"), 0)
    reasons = dict.fromkeys(("missing_read", "unknown_status", "compliance", "overrange",
                             "settling", "unknown_range", "unexpected_range", "range_changed"), 0)
    complete = complete_with_profile = 0
    profiles = dict.fromkeys(("complete", "missing_read", "unknown_profile", "different_profile"), 0)
    for pair, (expected_range, expected_profile) in plan.items():
        flags = set()
        known_ranges = set()
        actual_profiles = []
        for role in ROLES:
            if (pair, role) not in reads:
                flags.add("missing_read")
                continue
            read_flags, read_range, profile = reads[pair, role]
            if require_profile:
                actual_profiles.append(profile)
            flags.update(read_flags)
            if read_range == "unknown":
                flags.add("unknown_range")
            else:
                known_ranges.add(read_range)
                if read_range != expected_range:
                    flags.add("unexpected_range")
        if len(known_ranges) > 1:
            flags.add("range_changed")
        for flag in flags:
            reasons[flag] += 1
        complete += not flags
        profile_status = "complete"
        if require_profile:
            profile_status = ("missing_read" if len(actual_profiles) != 2 else
                              "unknown_profile" if any(p.casefold() == "unknown" for p in actual_profiles) else
                              "different_profile" if any(p != expected_profile for p in actual_profiles)
                              else "complete")
            profiles[profile_status] += 1
            complete_with_profile += not flags and profile_status == "complete"
        if check_aperture:
            interval_flags = set()
            for role in ROLES:
                key = pair, role
                interval_flags.update(aperture_reasons(apertures.get(key), windows.get(key, ())))
            for flag in interval_flags:
                aperture_counts[flag] += 1
            full_status = not flags and profile_status == "complete" and not interval_flags
            complete_with_aperture += full_status
            if require_ordered_apertures or elapsed_band is not None:
                early, late = (apertures.get((pair, role)) for role in ROLES)
                order = aperture_order(early, late)
                if require_ordered_apertures:
                    order_counts[order] += 1
                    complete_with_order += full_status and order == "ordered_nonoverlapping"
                if elapsed_band is not None:
                    elapsed = aperture_elapsed_status(early, late, elapsed_band)
                    elapsed_counts[elapsed] += 1
                    complete_with_elapsed += (full_status and order == "ordered_nonoverlapping"
                                              and elapsed == "within_band")
    result = {"planned_pairs": len(plan), "pairs_matching_status_and_range": complete,
              "pairs_by_reason_nonexclusive": reasons}
    if require_profile:
        result.update(pairs_by_profile_status=profiles,
                      pairs_matching_status_range_and_profile=complete_with_profile)
    if check_aperture:
        result.update(pairs_by_aperture_reason_nonexclusive=aperture_counts,
                      pairs_matching_with_full_aperture_status=complete_with_aperture)
    if require_ordered_apertures:
        result.update(pairs_by_aperture_order=order_counts,
                      pairs_matching_with_ordered_aperture_status=complete_with_order)
    if elapsed_band is not None:
        result.update(pairs_by_aperture_elapsed_band=elapsed_counts,
                      pairs_matching_within_elapsed_aperture_status=complete_with_elapsed)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Inputs must be normalized from documented native status codes. "
        "Range labels must denote the same instrument mapping in plan and logs. "
        "Matching labels do not rule out unlogged transient range changes. "
        "This check does not establish physical eligibility."
    ))
    parser.add_argument("--plan", required=True, type=Path,
                        help="CSV: pair,expected_range")
    parser.add_argument("--quality", required=True, type=Path,
                        help="CSV: pair,role,status,range; role early/late; status settled, unknown, or one or "
                             "more distinct faults joined by + (compliance/overrange/settling)")
    parser.add_argument("--require-profile", action="store_true",
                        help="require a final profile column in both CSVs; compare actual profiles "
                             "to the independently planned instrument-settings identity")
    parser.add_argument("--apertures", type=Path,
                        help="CSV: pair,role,clock,epoch,start_tick,end_tick; ADC integration apertures")
    parser.add_argument("--status-windows", type=Path,
                        help="CSV: same columns as apertures plus status; native interval diagnostics")
    parser.add_argument("--require-ordered-apertures", action="store_true",
                        help="also require matching clock/epoch and early aperture ending no later than late starts")
    parser.add_argument("--aperture-elapsed-band-ticks", nargs=2, metavar=("MIN", "MAX"),
                        help="gate the entire early-to-late aperture delay in an inclusive native tick band")
    args = parser.parse_args()
    if (args.apertures is None) != (args.status_windows is None):
        parser.error("--apertures and --status-windows must be supplied together")
    if args.require_ordered_apertures and args.apertures is None:
        parser.error("--require-ordered-apertures requires --apertures and --status-windows")
    elapsed_band = None
    if args.aperture_elapsed_band_ticks is not None:
        if args.apertures is None:
            parser.error("--aperture-elapsed-band-ticks requires --apertures and --status-windows")
        if not all(TICK.fullmatch(token) for token in args.aperture_elapsed_band_ticks):
            parser.error("elapsed band needs nonnegative integer ticks")
        elapsed_band = tuple(map(int, args.aperture_elapsed_band_ticks))
        if elapsed_band[0] > elapsed_band[1]:
            parser.error("elapsed band limits must be ordered MIN MAX")
    try:
        result = audit(args.plan, args.quality, require_profile=args.require_profile,
                       aperture_path=args.apertures, status_path=args.status_windows,
                       require_ordered_apertures=args.require_ordered_apertures,
                       elapsed_band=elapsed_band)
    except (ValueError, OSError, csv.Error):
        parser.exit(2, "invalid read-quality metadata: check input schemas and pair declarations\n")
    print(json.dumps(result, sort_keys=True))
    gate = ("pairs_matching_status_range_and_profile" if args.require_profile
            else "pairs_matching_status_and_range")
    if args.apertures is not None:
        gate = "pairs_matching_with_full_aperture_status"
    if args.require_ordered_apertures:
        gate = "pairs_matching_with_ordered_aperture_status"
    if elapsed_band is not None:
        gate = "pairs_matching_within_elapsed_aperture_status"
    return int(result["planned_pairs"] != result[gate])


if __name__ == "__main__":
    raise SystemExit(main())
