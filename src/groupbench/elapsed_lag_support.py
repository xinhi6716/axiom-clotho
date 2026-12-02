"""Compare declared schedule support and control availability without outcomes."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import InvalidOperation
from itertools import combinations, pairwise
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata

from .budget_comparison import _read_input, load_document
from .quantity_contract import _number

MAX_ASSOCIATIONS = 20_000
MAX_PAIRS_PER_SCHEDULE = 100_000


@dataclass(frozen=True)
class SourceEdition:
    """Externally recorded version of one observation, on a common tick scale."""

    observation_id: str
    edition_id: str
    released_tick: int


@dataclass(frozen=True)
class AsOfClaim:
    """Independently rostered request; None claims no edition was available."""

    request_id: str
    observation_id: str
    cutoff_tick: int
    used_edition_id: str | None


@dataclass(frozen=True)
class AsOfFinding:
    request_id: str
    status: str
    expected_edition_id: str | None


def _id(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def audit_asof_editions(
    editions: Iterable[SourceEdition], claims: Iterable[AsOfClaim]
) -> tuple[AsOfFinding, ...]:
    """Check claims against the newest edition released strictly before cutoff.

    The input edition ledger must itself be complete for the intended scope,
    with version IDs scoped to an observation and externally ordered integer
    release ticks. Two editions at the same tick are ambiguous and rejected,
    not ordered by their IDs. A missing ledger row is not proof that a release
    never happened. This procedure checks declarations, not timestamps,
    external custody, payload equality, or whether a model used the payload.
    """
    histories: dict[str, dict[str, int]] = {}
    release_ticks: dict[str, set[int]] = {}
    for row in editions:
        if (
            not isinstance(row, SourceEdition)
            or not _id(row.observation_id)
            or not _id(row.edition_id)
            or type(row.released_tick) is not int
        ):
            raise ValueError("invalid edition record; use literal IDs and integer release ticks")
        history = histories.setdefault(row.observation_id, {})
        ticks = release_ticks.setdefault(row.observation_id, set())
        if row.edition_id in history:
            raise ValueError("duplicate edition identity within observation")
        if row.released_tick in ticks:
            raise ValueError("ambiguous release tick within observation")
        history[row.edition_id] = row.released_tick
        ticks.add(row.released_tick)

    sorted_histories = {}
    for observation_id, history in histories.items():
        ordered = sorted(history, key=history.__getitem__)
        sorted_histories[observation_id] = ([history[k] for k in ordered], ordered)

    findings = []
    request_ids = set()
    for claim in claims:
        if (
            not isinstance(claim, AsOfClaim)
            or not _id(claim.request_id)
            or not _id(claim.observation_id)
            or type(claim.cutoff_tick) is not int
            or not (claim.used_edition_id is None or _id(claim.used_edition_id))
        ):
            raise ValueError("invalid claim record; use literal IDs and integer cutoff ticks")
        if claim.request_id in request_ids:
            raise ValueError("duplicate request identity")
        request_ids.add(claim.request_id)

        ticks, ordered = sorted_histories.get(claim.observation_id, ((), ()))
        idx = bisect_left(ticks, claim.cutoff_tick) - 1
        expected = ordered[idx] if idx >= 0 else None
        used = claim.used_edition_id
        if used == expected:
            status = "consistent"
        elif used is None:
            status = "omitted_available_edition"
        else:
            release = histories.get(claim.observation_id, {}).get(used)
            if release is None:
                status = "unknown_edition"
            elif release >= claim.cutoff_tick:
                status = "edition_not_yet_available"
            else:
                status = "superseded_edition"
        findings.append(AsOfFinding(claim.request_id, status, expected))
    if not findings:
        raise ValueError("claims must contain an independently defined request roster")
    return tuple(findings)


@dataclass(frozen=True)
class EditionReleaseWindow:
    """One observation edition with independently supplied, closed tick bounds."""

    edition_id: str
    earliest_tick: int
    latest_tick: int


def _ordered_release_extrema(history):
    rows = tuple(history)
    seen = set()
    earliest = []
    for row in rows:
        if (
            not isinstance(row, EditionReleaseWindow)
            or not _id(row.edition_id)
            or type(row.earliest_tick) is not int
            or type(row.latest_tick) is not int
            or row.earliest_tick > row.latest_tick
        ):
            raise ValueError("invalid edition release window")
        if row.edition_id in seen:
            raise ValueError("duplicate edition identity")
        seen.add(row.edition_id)
        tick = max(row.earliest_tick, earliest[-1] + 1) if earliest else row.earliest_tick
        if tick > row.latest_tick:
            raise ValueError("release windows cannot realize strict order")
        earliest.append(tick)

    latest = []
    for row in reversed(rows):
        tick = min(row.latest_tick, latest[-1] - 1) if latest else row.latest_tick
        latest.append(tick)
    latest.reverse()
    return rows, earliest, latest


def possible_asof_editions(
    history: Iterable[EditionReleaseWindow], cutoff_tick: int
) -> tuple[str | None, ...]:
    """List possible newest editions released strictly before the cutoff.

    Each input row is one edition of the same observation, in externally
    declared, strictly increasing release order. Ticks are integers on a common
    unit and epoch. The returned sequence is in order, with None if no release
    is possible before the cutoff in at least one feasible timeline. A singleton
    result is forced by these assumptions, not proof of actual release or
    completeness. An infeasible history is rejected rather than adjudicated.
    """
    if type(cutoff_tick) is not int:
        raise ValueError("cutoff must be an integer tick")
    rows, earliest, latest = _ordered_release_extrema(history)

    # The two extremal schedules bracket every feasible schedule componentwise.
    # Raising timestamps from earliest to latest, rightmost first and one tick
    # at a time, preserves strict order and changes the visible count by at most
    # one per step. Hence every count between these bounds is attained.
    low_count = bisect_left(latest, cutoff_tick)
    high_count = bisect_left(earliest, cutoff_tick)
    return ((None,) if low_count == 0 else ()) + tuple(
        row.edition_id for row in rows[max(0, low_count - 1) : high_count]
    )


@dataclass(frozen=True)
class EditionCountChange:
    """Sharp count bounds for one ordered release ledger and two cutoffs."""

    earlier_count_bounds: tuple[int, int]
    later_count_bounds: tuple[int, int]
    new_editions_bounds: tuple[int, int]


def bound_edition_count_change(
    history: Iterable[EditionReleaseWindow], earlier_cutoff_tick: int, later_cutoff_tick: int
) -> EditionCountChange:
    """Bound how many editions can become visible between two issue ticks.

    Use the same scope, clock and strictly ordered edition windows as
    possible_asof_editions. Visibility is strict: the newly visible ticks
    form [earlier_cutoff_tick, later_cutoff_tick). Every integer count in
    the returned change interval is attainable on a single shared release
    timeline. This does not verify source completeness or use of an edition.
    """
    if (type(earlier_cutoff_tick) is not int or type(later_cutoff_tick) is not int
            or later_cutoff_tick < earlier_cutoff_tick):
        raise ValueError("cutoffs must be ordered integer ticks")
    _, earliest, latest = _ordered_release_extrema(history)
    a, b = earlier_cutoff_tick, later_cutoff_tick
    lo_a, hi_a = bisect_left(latest, a), bisect_left(earliest, a)
    lo_b, hi_b = bisect_left(latest, b), bisect_left(earliest, b)

    # For the minimum, set the first hi_a editions to their earliest
    # times and the remainder to their latest times. For the maximum,
    # keep the first lo_a editions early and delay the remainder of the
    # earliest timeline just enough to start at a with distinct ticks.
    # Both witnesses preserve all windows and order. Integer unit moves
    # through the earliest feasible timeline connect the witnesses and
    # change this window count by at most one, proving no gaps.
    return EditionCountChange(
        earlier_count_bounds=(lo_a, hi_a),
        later_count_bounds=(lo_b, hi_b),
        new_editions_bounds=(max(0, lo_b - hi_a), min(b - a, hi_b - lo_a)),
    )


def _label(value):
    if (type(value) is not str or not 1 <= len(value) <= 256 or value != value.strip()
            or any(unicodedata.category(c) in ("Cc", "Cs") for c in value)):
        raise ValueError("Invalid declared identifier")
    return value


def _document(doc, keys, rows_key):
    if (type(doc) is not dict or set(doc) != keys | {"schema_version"}
            or type(doc["schema_version"]) is not int or doc["schema_version"] != 1):
        raise ValueError("Invalid elapsed-lag document")
    rows = doc[rows_key]
    if type(rows) is not list or not 1 <= len(rows) <= MAX_ASSOCIATIONS:
        raise ValueError("Invalid elapsed-lag row population")
    return rows


def _associations(doc):
    expected = {}
    for row in _document(doc, {"associations"}, "associations"):
        if type(row) is not list or len(row) != 2:
            raise ValueError("Expected one row identifier and group")
        ident, group = map(_label, row)
        if ident in expected:
            raise ValueError("Duplicate frozen row identifier")
        expected[ident] = group
    return expected


def _roster(doc):
    expected = _associations(doc)
    counts = Counter(expected.values())
    pairs = sum(n * (n - 1) // 2 for n in counts.values())
    if not 1 <= pairs <= MAX_PAIRS_PER_SCHEDULE:
        raise ValueError("Within-group pair population is empty or above the fixed limit")
    return expected, pairs


def _schedule(doc, expected):
    seen, grouped = set(), defaultdict(list)
    for row in _document(doc, {"time_unit", "rows"}, "rows"):
        if type(row) is not list or len(row) != 3:
            raise ValueError("Expected a row identifier, group and timestamp")
        ident, group = map(_label, row[:2])
        if ident in seen or expected.get(ident) != group:
            raise ValueError("Schedule contradicts the frozen association roster")
        seen.add(ident)
        grouped[group].append(_number(row[2], "Timestamp"))
    if len(seen) != len(expected):
        raise ValueError("Schedule omits declared associations")
    return _label(doc["time_unit"]), grouped


def compare_elapsed_lag_support(reference, candidate, roster):
    """Compare absolute timestamp differences between each unordered same-group pair.

    Association and unit declarations are checked, not independently verified.
    Distinct row IDs at equal timestamps contribute zero-lag occurrences.
    Pair multiplicities matter; no timestamp-to-row permutation is inferred.
    """
    expected, pairs = _roster(roster)
    ref_unit, ref = _schedule(reference, expected)
    cand_unit, cand = _schedule(candidate, expected)
    if ref_unit != cand_unit:
        raise ValueError("Time-unit declarations must match exactly")

    matched = groups_with_pairs = groups_with_mismatch = 0
    for group, timestamps in ref.items():
        if len(timestamps) < 2:
            continue
        groups_with_pairs += 1

        def histogram(values):
            return Counter(right - left for left, right in combinations(sorted(values), 2))

        ref_lags, cand_lags = histogram(timestamps), histogram(cand[group])
        groups_with_mismatch += ref_lags != cand_lags
        matched += sum((ref_lags & cand_lags).values())

    return {
        "schema_id": "mlcalc.elapsed_lag_support_comparison", "schema_version": 1,
        "claim_scope": "descriptive_declared_schedules_only",
        "n_associations_per_schedule": len(expected), "n_groups": len(ref),
        "n_groups_with_pairs": groups_with_pairs,
        "n_groups_with_mismatched_distributions": groups_with_mismatch,
        "n_pairs_per_schedule": pairs,
        "n_matched_lag_occurrences_per_schedule": matched,
        "n_unmatched_lag_occurrences_per_schedule": pairs - matched,
        "same_within_group_lag_distributions": groups_with_mismatch == 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mlcalc compare-elapsed-lag-support", allow_abbrev=False,
        description="Compare exact within-group elapsed-lag multiplicities; aggregate JSON, no outcomes.")
    parser.add_argument("reference", type=Path, help="Reference v1 JSON timestamp schedule")
    parser.add_argument("candidate", type=Path, help="Candidate v1 JSON timestamp schedule")
    parser.add_argument("roster", type=Path, help="Separate frozen v1 JSON row-to-group association roster")
    args = parser.parse_args(argv)
    try:
        report = compare_elapsed_lag_support(*(load_document(_read_input(path))
                                               for path in (args.reference, args.candidate, args.roster)))
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, TypeError, OSError, InvalidOperation):
        print("elapsed lag support rejected: invalid, unavailable, excessive or mismatched inputs",
              file=sys.stderr)
        return 2
    return 0


def compare_control_availability(schedule, roster):
    """Compare two information cutoffs for each frozen forecast association.

    A control is counted only when its declared release precedes the cutoff
    strictly. Equal timestamps establish no event order. This does not read
    control values or prove the release times, sensor clock, or effect.
    """
    expected = _associations(roster)
    rows = _document(schedule, {"time_unit", "rows"}, "rows")
    _label(schedule["time_unit"])
    seen, grouped = set(), defaultdict(list)
    both = update_only = 0
    for row in rows:
        if type(row) is not list or len(row) != 6:
            raise ValueError("Expected an association plus two cutoffs, issue and control release")
        ident, group = map(_label, row[:2])
        if ident in seen or expected.get(ident) != group:
            raise ValueError("Schedule contradicts frozen associations")
        seen.add(ident)
        fixed, update, issue, release = (_number(value, "Timestamp") for value in row[2:])
        if not fixed <= update <= issue:
            raise ValueError("Cutoffs must not exceed issue time or shrink the fixed window")
        grouped[group].append((issue, fixed, update))
        if release < fixed:
            both += 1
        elif release < update:
            update_only += 1
    if len(seen) != len(expected):
        raise ValueError("Schedule omits declared associations")

    for entries in grouped.values():
        entries.sort()
        prev_issue, group_origin, prev_update = entries[0]
        for issue, fixed, update in entries[1:]:
            if fixed != group_origin or update < prev_update or (issue == prev_issue and update != prev_update):
                raise ValueError("Fixed origins or ordered update cutoffs disagree")
            prev_issue, prev_update = issue, update

    return {
        "schema_id": "mlcalc.control_availability_comparison",
        "schema_version": 1,
        "claim_scope": "descriptive_declared_cutoffs_only",
        "release_rule": "strictly_before_cutoff",
        "n_rows": len(expected),
        "n_groups": len(grouped),
        "n_available_to_both": both,
        "n_available_only_to_update": update_only,
        "n_available_to_neither": len(expected) - both - update_only,
    }


def _release_count_extrema(difference, events, lo):
    # Tied transitions are applied as a batch: an intermediate state in which
    # only one arm has crossed a common edge is impossible.
    minimum = maximum = (difference, lo)
    for edge, change in sorted(events.items()):
        difference += change
        if difference < minimum[0]:
            minimum = difference, edge
        if difference > maximum[0]:
            maximum = difference, edge
    return minimum, maximum


def compare_release_count_shared_offset(schedule, roster, *, offset_bounds, group_robustness=False):
    """Sharp candidate-minus-reference usable row counts under a common offset.

    On the frozen (row ID, group) roster, supply matching schedule rows
    [row ID, group, reference release, candidate release, forecast cutoff].
    Use one declared time unit for all timestamps and the offset. An
    independently bounded common offset adds to both release tracks but
    not to the forecast clock. A release exactly at the cutoff does not
    count. This is a count on the declared cohort, not accuracy or evidence
    that clocks actually share this offset. Different alignment models
    (e.g. per-device offset, drift, or uncertain cutoff) require a new audit.
    Optional group robustness classifies each group's bounds on the same
    admissible offset domain, then counts these classifications without IDs.
    Group extrema need not occur at the same offset.
    """
    if type(offset_bounds) not in (list, tuple) or len(offset_bounds) != 2:
        raise ValueError("Supply two closed offset bounds")
    lo, hi = (_number(x, "Offset") for x in offset_bounds)
    if lo > hi:
        raise ValueError("Offset bounds must be ordered")
    expected = _associations(roster)
    rows = _document(schedule, {"time_unit", "rows"}, "rows")
    _label(schedule["time_unit"])
    seen, events = set(), Counter()
    group_difference, group_events = Counter(), defaultdict(Counter)
    difference = 0
    for row in rows:
        if type(row) is not list or len(row) != 5:
            raise ValueError("Expected one association, two releases and one forecast cutoff")
        ident, group = map(_label, row[:2])
        if ident in seen or expected.get(ident) != group:
            raise ValueError("Schedule contradicts frozen associations")
        seen.add(ident)
        reference, candidate, cutoff = (_number(x, "Timestamp") for x in row[2:])
        if group_robustness:
            group_difference.setdefault(group, 0)
        for release, sign in ((reference, -1), (candidate, 1)):
            edge = cutoff - release
            if edge > lo:
                difference += sign
                if group_robustness:
                    group_difference[group] += sign
                if edge <= hi:
                    events[edge] -= sign
                    if group_robustness:
                        group_events[group][edge] -= sign
    if len(seen) != len(expected):
        raise ValueError("Schedule omits declared associations")

    min_result, max_result = _release_count_extrema(difference, events, lo)
    report = {
        "n_rows": len(seen),
        "n_groups": len(set(expected.values())),
        "concurrent_count_difference_bounds": (min_result[0], max_result[0]),
        "attaining_offsets": (min_result[1], max_result[1]),
    }
    if group_robustness:
        counts = dict.fromkeys(("always_candidate_more", "always_reference_more",
                               "always_tied", "candidate_more_or_tied",
                               "reference_more_or_tied", "both_directions_possible"), 0)
        for group, initial in group_difference.items():
            minimum, maximum = _release_count_extrema(initial, group_events[group], lo)
            low, high = minimum[0], maximum[0]
            if low > 0:
                key = "always_candidate_more"
            elif high < 0:
                key = "always_reference_more"
            elif low == high == 0:
                key = "always_tied"
            elif low == 0:
                key = "candidate_more_or_tied"
            elif high == 0:
                key = "reference_more_or_tied"
            else:
                key = "both_directions_possible"
            counts[key] += 1
        report["group_direction_robustness_counts"] = counts
    return report


def release_count_shared_offset_main(argv=None):
    parser = argparse.ArgumentParser(prog="mlcalc compare-release-count-shared-offset",
        allow_abbrev=False,
        description="Bound candidate-minus-reference timely releases under one shared release-clock offset.")
    parser.add_argument("schedule", type=Path, help="V1 JSON rows: ID, group, reference release, candidate release, forecast cutoff")
    parser.add_argument("roster", type=Path, help="Separate frozen v1 row-to-group association roster JSON")
    parser.add_argument("bounds", type=Path, help="V1 JSON with schema_version, time_unit, offset_bounds [lower, upper]")
    for role in ("schedule", "roster", "bounds"):
        parser.add_argument(f"--{role}-sha256", metavar="HEX",
                            help=f"Independently recorded SHA-256 of the exact {role} bytes (supply all three)")
    parser.add_argument("--group-robustness", action="store_true",
                        help="Also count group-level direction categories without disclosing identifiers")
    args = parser.parse_args(argv)
    try:
        roles = ("schedule", "roster", "bounds")
        paths = [getattr(args, role) for role in roles]
        pins = [getattr(args, role + "_sha256") for role in roles]
        verified = {}
        if any(pin is not None for pin in pins):
            if any(pin is None or re.fullmatch(r"[0-9a-f]{64}", pin) is None for pin in pins):
                raise ValueError("Provide all three lowercase SHA-256 pins")
            retained = [_read_input(path, raw_bytes=True) for path in paths]
            if [sha256(raw).hexdigest() for raw in retained] != pins:
                raise ValueError("Release evidence digest mismatch")
            verified = {"input_sha256": dict(zip(roles, pins))}
            schedule, roster, bounds = (load_document(raw.decode("utf-8")) for raw in retained)
        else:
            schedule, roster, bounds = (load_document(_read_input(path)) for path in paths)
        if (type(bounds) is not dict or set(bounds) != {"schema_version", "time_unit", "offset_bounds"}
                or type(bounds["schema_version"]) is not int or bounds["schema_version"] != 1
                or type(schedule) is not dict or _label(bounds["time_unit"]) != schedule.get("time_unit")):
            raise ValueError("Declare ordered bounds in the schedule's time unit")
        result = compare_release_count_shared_offset(
            schedule, roster, offset_bounds=bounds["offset_bounds"],
            group_robustness=args.group_robustness,
        )
        witnesses = result.pop("attaining_offsets")
        report = {
            "schema_id": "mlcalc.shared_release_offset_count_bounds",
            "schema_version": 1,
            "claim_scope": "declared_schedule_under_shared_release_offset_only",
            "release_rule": "strictly_before_cutoff",
            "bounds_order": ["minimum", "maximum"],
            **result,
            **verified,
            "attaining_offsets_exact": [str(value) for value in witnesses],
        }
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, TypeError, InvalidOperation, RecursionError):
        print("shared release offset comparison rejected: invalid, unavailable or mismatched inputs",
              file=sys.stderr)
        return 2
    return 0


def control_availability_main(argv=None):
    parser = argparse.ArgumentParser(prog="mlcalc compare-control-availability", allow_abbrev=False,
        description="Compare fixed versus updated declared control availability; no outcomes read.")
    parser.add_argument("schedule", type=Path, help="Local v1 paired control/cutoff schedule JSON")
    parser.add_argument("roster", type=Path, help="Separate frozen v1 row-to-group association roster JSON")
    args = parser.parse_args(argv)
    try:
        report = compare_control_availability(load_document(_read_input(args.schedule)),
                                              load_document(_read_input(args.roster)))
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, TypeError, InvalidOperation):
        print("control availability comparison rejected: invalid, unavailable or mismatched inputs",
              file=sys.stderr)
        return 2
    return 0


def audit_schedule_gaps(schedule, contract):
    """Count adjacent elapsed gaps outside declared bounds, without interpolation."""
    fields = {"associations", "time_unit", "max_gap"}
    has_minimum = type(contract) is dict and "min_gap" in contract
    if has_minimum:
        fields.add("min_gap")
    associations = _document(contract, fields, "associations")
    expected = _associations({"schema_version": 1, "associations": associations})
    expected_unit = _label(contract["time_unit"])
    maximum = _number(contract["max_gap"], "Maximum gap")
    if maximum < 0:
        raise ValueError("Maximum gap must be nonnegative")
    minimum = _number(contract["min_gap"], "Minimum gap") if has_minimum else None
    if minimum is not None and not 0 <= minimum <= maximum:
        raise ValueError("Minimum gap must be nonnegative and not exceed the maximum")

    schedule_unit, grouped = _schedule(schedule, expected)
    if schedule_unit != expected_unit:
        raise ValueError("Time-unit declarations must match exactly")

    above = tied = zero = singleton = affected = 0
    below = tied_minimum = short_groups = 0
    for timestamps in grouped.values():
        singleton += len(timestamps) == 1
        exceeds = too_short = False
        for left, right in pairwise(sorted(timestamps)):
            gap = right - left
            zero += gap == 0
            tied += gap == maximum
            if gap > maximum:
                above += 1
                exceeds = True
            if minimum is not None:
                tied_minimum += gap == minimum
                if gap < minimum:
                    below += 1
                    too_short = True
        affected += exceeds
        short_groups += too_short

    report = {
        "schema_id": "mlcalc.schedule_gap_audit", "schema_version": 1,
        "claim_scope": "descriptive_declared_schedule_only",
        "n_rows": len(expected), "n_groups": len(grouped),
        "n_singleton_groups": singleton,
        "n_adjacent_gaps": len(expected) - len(grouped),
        "n_zero_gaps": zero, "n_gaps_equal_maximum": tied,
        "n_gaps_above_maximum": above, "n_groups_with_above_maximum_gaps": affected,
    }
    if has_minimum:
        report.update(n_gaps_below_minimum=below, n_gaps_equal_minimum=tied_minimum,
                      n_groups_with_below_minimum_gaps=short_groups)
    return report


def schedule_gap_main(argv=None):
    parser = argparse.ArgumentParser(prog="mlcalc audit-schedule-gaps", allow_abbrev=False,
        description="Audit adjacent within-group schedule gaps; aggregate counts, no outcomes.")
    parser.add_argument("schedule", type=Path, help="Local v1 timestamp schedule JSON")
    parser.add_argument("contract", type=Path, help="Separate frozen v1 associations, time unit, maximum gap and optional minimum gap")
    args = parser.parse_args(argv)
    try:
        report = audit_schedule_gaps(load_document(_read_input(args.schedule)),
                                     load_document(_read_input(args.contract)))
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, TypeError, OSError, InvalidOperation):
        print("schedule gap audit rejected: invalid, unavailable or mismatched inputs", file=sys.stderr)
        return 2
    return 0


def audit_physical_block_weights(rows, *, expected_roster, maximum_block_share=None):
    """Summarize concentration of fixed nonnegative target mass by block.

    Accept (row ID, mass) and independently frozen (row ID, block ID)
    tuples. A zero-mass row stays in the matched roster. Whole-block
    removal can discard at most the largest normalized block share;
    this reports lost mass, not a renormalized replacement estimand.
    Weight concentration alone estimates neither effective sample size
    nor variance, independence, physical grouping, or transport validity.
    """
    def verify_sequence(value):
        return type(value) in (tuple, list) and 1 <= len(value) <= MAX_ASSOCIATIONS

    if not all(map(verify_sequence, (rows, expected_roster))):
        raise ValueError("Need bounded nonempty weight records and frozen block roster")
    roster = {}
    totals = {}
    for entry in expected_roster:
        if type(entry) is not tuple or len(entry) != 2:
            raise ValueError("Expected row ID and block ID tuples")
        key, block = map(_label, entry)
        if key in roster:
            raise ValueError("Duplicate frozen row ID")
        roster[key] = block
        totals[block] = 0

    seen = set()
    for entry in rows:
        if type(entry) is not tuple or len(entry) != 2:
            raise ValueError("Expected row ID and nonnegative target mass")
        key = _label(entry[0])
        if key not in roster or key in seen:
            raise ValueError("Weight rows must match the frozen roster exactly")
        mass = _number(entry[1], "Weight")
        if mass < 0:
            raise ValueError("Weights must be nonnegative")
        seen.add(key)
        totals[roster[key]] += mass
    if len(seen) != len(roster):
        raise ValueError("Weight rows must match the frozen roster exactly")

    total = sum(totals.values())
    if total <= 0:
        raise ValueError("Target mass must be positive")
    shares = [m / total if m else 0 for m in totals.values()]
    largest = max(shares)
    cap = None if maximum_block_share is None else _number(maximum_block_share, "Block share cap")
    if cap is not None and not 0 < cap <= 1:
        raise ValueError("Block share cap must be positive and at most one")
    return {
        "n_rows": len(roster),
        "n_declared_blocks": len(totals),
        "n_positive_mass_blocks": sum(w > 0 for w in shares),
        "maximum_block_share": largest,
        "sum_squared_block_shares": sum(w*w for w in shares),
        "minimum_remaining_mass_fraction_after_one_loss": 1 - largest,
        "within_declared_share_cap": None if cap is None else largest <= cap,
        "block_independence_verified": False,
    }


def physical_block_weights_main(argv=None):
    parser = argparse.ArgumentParser(prog="mlcalc audit-physical-block-weights", allow_abbrev=False,
        description="Describe fixed target mass concentration over declared physical blocks; no outcomes.")
    parser.add_argument("weights", type=Path,
                        help="V1 JSON with schema_version, rows [ID, mass], and maximum_block_share (or null)")
    parser.add_argument("roster", type=Path, help="Separate frozen v1 associations [ID, block]")
    args = parser.parse_args(argv)
    try:
        weights, roster = (load_document(_read_input(path)) for path in (args.weights, args.roster))
        rows = _document(weights, {"rows", "maximum_block_share"}, "rows")
        if any(type(row) is not list for row in rows):
            raise ValueError("Each weight row must be a JSON array")
        result = audit_physical_block_weights(
            [tuple(row) for row in rows],
            expected_roster=list(_associations(roster).items()),
            maximum_block_share=weights["maximum_block_share"],
        )
        report = {
            "schema_id": "mlcalc.physical_block_weight_audit",
            "schema_version": 1,
            "claim_scope": "declared_weight_concentration_only",
            "effective_sample_size_estimated": False,
        }
        for name, value in result.items():
            if name in {"maximum_block_share", "sum_squared_block_shares",
                        "minimum_remaining_mass_fraction_after_one_loss"}:
                report[name + "_exact"] = str(value)
            else:
                report[name] = value
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, TypeError, InvalidOperation, RecursionError):
        print("physical block weight audit rejected: invalid, unavailable or mismatched inputs",
              file=sys.stderr)
        return 2
    return 0
