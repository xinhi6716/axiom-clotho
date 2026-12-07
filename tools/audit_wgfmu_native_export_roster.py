#!/usr/bin/env python3
"""Check an offline per-row WGFMU export ledger against a frozen roster.

This is not a native EasyEXPERT parser. An independently verified adapter
must ledger each returned row exactly once, including invalid/clipped rows,
without repairing gaps or assigning ordinal indices from file row order.
The CSV header is channel_id,event_index,export_mode,point_index.
Event IDs are unique per channel across the capture, including repetitions;
point_index is the zero-based returned-point ordinal within that event/mode.

The separately pinned JSON roster is {"events":[{"channel_id":"CH1",
"event_index":0,"export_mode":"RAW","returned_rows":5}]}. Use RAW or
AVERAGED. Supply expected returned rows from the independently frozen
export contract, not configured measurement points or a count inferred by
this auditor. The roster has one mode per channel/event. Matching counts
and ordinals attest ledger consistency, not native bytes, values, timing,
adapter correctness, or physical acquisition.

Optional global validation: set the pinned plan's index_basis to
CHANNEL_MODE_GLOBAL and provide native_start_index for every event. The
ledger adds native_point_index as its fifth column and must preserve the
actual returned channel/mode index, not recompute it from event labels.
Each row must satisfy native_point_index == native_start_index + point_index.
Expected ranges cannot overlap on the same channel/mode axis; gaps are
allowed for events not in the scoped plan. --require-native-axis rejects
legacy plans when the independent global binding is required.

An optional separately pinned native-axis map binds the exact roster SHA and
every channel/mode pair to a declared common ordinal space. Pairs sharing an
ordinal space must count distinct native indices. RAW and AVERAGED are never
assumed to share a space; qualify the coordinate systems independently first.
The map checks declared index identity only, not hardware source identity.
An optional independently pinned capacity artifact binds that exact map SHA,
with one explicitly qualified half-open range per ordinal space in native
point ordinal units. The start must be supplied, never inferred. Capacity
does not require all available ordinals to be delivered or establish their
availability on actual hardware. A separate, optional holes artifact pins
that exact capacity SHA and lists sorted, disjoint, half-open unavailable
ranges in the same explicit native ordinal units. Planned ranges cannot
cross holes. Observed ordinals inside holes are flagged, never remapped or
counted as repaired evidence. Qualify these exclusions independently.

With a pinned map, per-space expected coverage counts only independently
mapped, exact, unique ledger rows. Duplicate local claims and competing
mapped claims at one ordinal cannot represent an expected slot. Missing
coverage is reported as compact half-open runs. The by-reason partition
splits those runs at reason transitions, with counts and first ledger
witnesses for absent, contested, wrong-lineage and duplicate local claims.
Reasons are exclusive in that order of evaluation: no claim, competing
distinct claims, wrong roster lineage, then repeated expected local tuple.
Unmapped claims cannot furnish a witness in a declared space. A capacity without an
explicit holes artifact is only a declared span, not an available-slot
denominator. This report does not attest measured/acquired samples.
"""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields

FIELDS = ("channel_id", "event_index", "export_mode", "point_index")
NATIVE_FIELDS = FIELDS + ("native_point_index",)
NATIVE_BASIS = "CHANNEL_MODE_GLOBAL"
PLAN_FIELDS = (set(FIELDS) - {"point_index"}) | {"returned_rows"}
MAX_ROWS = 10_000
MAX_BYTES = 1_000_000
MAX_INDEX = 9_999_999_999
PORT = re.compile(r"[A-Za-z0-9_.:-]{1,64}\Z")
INDEX = re.compile(r"(?:0|[1-9][0-9]{0,9})\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
MODES = {"RAW", "AVERAGED"}


def _pin(raw, expected, label):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError(f"{label} size outside allowed range")
    if type(expected) is not str or not DIGEST.fullmatch(expected) or sha256(raw).hexdigest() != expected:
        raise ValueError(f"{label} SHA-256 mismatch")


def _identity(channel, event, mode):
    if type(channel) is not str or not PORT.fullmatch(channel):
        raise ValueError("invalid channel_id")
    if type(event) is not int or not 0 <= event <= MAX_INDEX:
        raise ValueError("invalid event_index")
    if type(mode) is not str or mode not in MODES:
        raise ValueError("invalid export_mode")
    return channel, event


def _plan(raw):
    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if (type(payload) is not dict or payload.keys() not in ({"events"}, {"events", "index_basis"}) or
            type(payload["events"]) is not list or not 1 <= len(payload["events"]) <= MAX_ROWS):
        raise ValueError("invalid frozen export roster")
    native = "index_basis" in payload
    if native and payload["index_basis"] != NATIVE_BASIS:
        raise ValueError("invalid native index basis")
    event_fields = PLAN_FIELDS | {"native_start_index"} if native else PLAN_FIELDS
    expected = {}
    ranges = defaultdict(list)
    total = 0
    for item in payload["events"]:
        if type(item) is not dict or item.keys() != event_fields:
            raise ValueError("invalid frozen event fields")
        mode = item["export_mode"]
        key = _identity(item["channel_id"], item["event_index"], mode)
        count = item["returned_rows"]
        if key in expected or type(count) is not int or not 1 <= count <= MAX_ROWS:
            raise ValueError("duplicate frozen event or invalid returned_rows")
        start = item.get("native_start_index")
        if native:
            if type(start) is not int or not 0 <= start <= MAX_INDEX - count + 1:
                raise ValueError("invalid native_start_index or native range")
            ranges[(key[0], mode)].append((start, start + count))
        expected[key] = mode, count, start
        total += count
        if total > MAX_ROWS:
            raise ValueError("frozen returned-row budget exceeded")
    for intervals in ranges.values():
        ordered = sorted(intervals)
        if any(end > next_start for (_, end), (next_start, _) in zip(ordered, ordered[1:])):
            raise ValueError("overlapping frozen native ranges on a channel/mode axis")
    return expected, native


def _rows(raw, native):
    reader = csv.reader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    fields = NATIVE_FIELDS if native else FIELDS
    if next(reader, None) != list(fields):
        raise ValueError("unexpected export ledger header")
    observed = defaultdict(Counter)
    native_indices = defaultdict(Counter)
    count = 0
    for count, row in enumerate(reader, 1):
        if count > MAX_ROWS:
            raise ValueError("observed returned-row budget exceeded")
        if len(row) != len(fields):
            raise ValueError("invalid export ledger row")
        channel, event, mode, point = row[:4]
        if not INDEX.fullmatch(event) or not INDEX.fullmatch(point):
            raise ValueError("noncanonical event_index or point_index")
        key = _identity(channel, int(event), mode)
        observed[(*key, mode)][int(point)] += 1
        if native:
            if not INDEX.fullmatch(row[4]):
                raise ValueError("noncanonical native_point_index")
            native_indices[(*key, mode)][(int(point), int(row[4]))] += 1
    return observed, count, native_indices


def _alias_axes(raw, roster_sha, expected):
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if (type(doc) is not dict or doc.keys() != {"roster_sha256", "axes"} or
            doc["roster_sha256"] != roster_sha or type(doc["axes"]) is not list or
            not 1 <= len(doc["axes"]) <= MAX_ROWS):
        raise ValueError("invalid native-axis map or roster scope")
    aliases = {}
    for row in doc["axes"]:
        if type(row) is not dict or row.keys() != {"channel_id", "export_mode", "ordinal_space_id"}:
            raise ValueError("invalid native-axis map row")
        channel, mode, axis = row["channel_id"], row["export_mode"], row["ordinal_space_id"]
        _identity(channel, 0, mode)
        if type(axis) is not str or not PORT.fullmatch(axis) or (channel, mode) in aliases:
            raise ValueError("invalid or duplicate declared native-axis identity")
        aliases[(channel, mode)] = axis
    if aliases.keys() != {(channel, mode) for (channel, _), (mode, _, _) in expected.items()}:
        raise ValueError("native-axis map must cover exactly the frozen axes")
    spaces = defaultdict(list)
    for (channel, _), (mode, count, start) in expected.items():
        spaces[aliases[(channel, mode)]].append((start, start + count))
    for intervals in spaces.values():
        ordered = sorted(intervals)
        if any(end > next_start for (_, end), (next_start, _) in zip(ordered, ordered[1:])):
            raise ValueError("overlapping frozen native ranges in a declared shared ordinal space")
    return aliases


def _axis_capacities(raw, map_sha, aliases, expected):
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if (type(doc) is not dict or doc.keys() != {"native_axis_map_sha256", "unit", "spaces"} or
            doc["native_axis_map_sha256"] != map_sha or doc["unit"] != "NATIVE_POINT_ORDINAL" or
            type(doc["spaces"]) is not list or not 1 <= len(doc["spaces"]) <= MAX_ROWS):
        raise ValueError("invalid native-axis capacity artifact, unit or map scope")
    capacities = {}
    for row in doc["spaces"]:
        if (type(row) is not dict or row.keys() !=
                {"ordinal_space_id", "first_native_index", "end_native_index_exclusive"}):
            raise ValueError("invalid native-axis capacity row")
        axis, start, end = (row[k] for k in
                            ("ordinal_space_id", "first_native_index", "end_native_index_exclusive"))
        if (type(axis) is not str or not PORT.fullmatch(axis) or axis in capacities or
                type(start) is not int or type(end) is not int or
                not 0 <= start < end <= MAX_INDEX + 1):
            raise ValueError("invalid or duplicate native-axis capacity")
        capacities[axis] = (start, end)
    if capacities.keys() != set(aliases.values()):
        raise ValueError("native-axis capacity must cover exactly the declared ordinal spaces")
    for (channel, _), (mode, count, start) in expected.items():
        lo, hi = capacities[aliases[(channel, mode)]]
        if start < lo or start + count > hi:
            raise ValueError("frozen native range outside its declared ordinal-space capacity")
    return capacities


def _overlapping_hole(holes, start, end):
    """Find the last hole starting before end; earlier holes cannot extend further."""
    i = bisect_left(holes, (end,)) - 1
    if i >= 0 and holes[i][1] > start:
        return holes[i]
    return None


def _axis_holes(raw, capacity_sha, capacities, aliases, expected):
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if (type(doc) is not dict or doc.keys() != {"native_axis_capacity_sha256", "unit", "spaces"} or
            doc["native_axis_capacity_sha256"] != capacity_sha or doc["unit"] != "NATIVE_POINT_ORDINAL" or
            type(doc["spaces"]) is not list or not 1 <= len(doc["spaces"]) <= MAX_ROWS):
        raise ValueError("invalid native-axis holes artifact, unit or capacity scope")
    holes = {}
    interval_count = 0
    for row in doc["spaces"]:
        if type(row) is not dict or row.keys() != {"ordinal_space_id", "unavailable_ranges"}:
            raise ValueError("invalid native-axis holes row")
        axis, intervals = row["ordinal_space_id"], row["unavailable_ranges"]
        if type(axis) is not str or axis not in capacities or axis in holes or type(intervals) is not list:
            raise ValueError("invalid or duplicate native-axis holes space")
        interval_count += len(intervals)
        if interval_count > MAX_ROWS:
            raise ValueError("native-axis holes interval budget exceeded")
        lo, hi = capacities[axis]
        previous = lo
        checked = []
        for value in intervals:
            if (type(value) is not list or len(value) != 2 or
                    any(type(x) is not int for x in value) or
                    not previous <= value[0] < value[1] <= hi):
                raise ValueError("native-axis holes must be sorted, disjoint and within capacity")
            checked.append(tuple(value))
            previous = value[1]
        holes[axis] = checked
    if holes.keys() != capacities.keys():
        raise ValueError("native-axis holes must cover exactly the declared ordinal spaces")
    for (channel, _), (mode, count, start) in expected.items():
        if _overlapping_hole(holes[aliases[(channel, mode)]], start, start + count) is not None:
            raise ValueError("frozen native range crosses a declared unavailable ordinal interval")
    return holes


def _coverage(expected, observed, aliases, capacities, holes, by_axis_index):
    planned = defaultdict(list)
    for (channel, event), (mode, count, start) in expected.items():
        planned[aliases[(channel, mode)]].append(
            (start, start + count, channel, event, mode))

    indexed = defaultdict(list)
    for (axis, ordinal), claims in by_axis_index.items():
        indexed[axis].append((ordinal, claims))

    result = []
    for axis, intervals in sorted(planned.items()):
        # Sweep frozen ranges and distinct claimed ordinals. Neither declared
        # capacity nor the interior of an entirely absent run is expanded.
        ordinals = sorted(indexed[axis])
        planned_count = sum(stop - start for start, stop, *_ in intervals)
        gaps, reason_runs, j, represented_count = [], [], 0, 0
        reasons = {code: {"count": 0, "first_witness": None} for code in
                   ("NO_MAPPED_CLAIM", "CONTESTED_ORDINAL", "WRONG_LINEAGE", "DUPLICATE_LOCAL_POINT")}

        def record(reason, lo, hi, expected_claim, claimants):
            if lo == hi:
                return
            if gaps and gaps[-1][1] == lo:
                gaps[-1][1] = hi
            else:
                gaps.append([lo, hi])
            if (reason_runs and reason_runs[-1]["end_native_index_exclusive"] == lo
                    and reason_runs[-1]["reason"] == reason):
                reason_runs[-1]["end_native_index_exclusive"] = hi
            else:
                reason_runs.append({"first_native_index": lo,
                                    "end_native_index_exclusive": hi,
                                    "reason": reason})
            item = reasons[reason]
            item["count"] += hi - lo
            if item["first_witness"] is None:
                item["first_witness"] = {
                    "native_point_index": lo,
                    "expected_claim": expected_claim,
                    "observed_claimant_count": len(claimants),
                    "first_observed_claimants": [
                        {"claim": claim,
                         "local_point_row_count": observed[tuple(claim[:3])][claim[3]]}
                        for claim in sorted(claimants)[:2]
                    ],
                }

        for start, stop, channel, event, mode in sorted(intervals):
            while j < len(ordinals) and ordinals[j][0] < start:
                j += 1
            cursor = start
            while j < len(ordinals) and ordinals[j][0] < stop:
                ordinal, claims = ordinals[j]
                record("NO_MAPPED_CLAIM", cursor, ordinal,
                       [channel, event, mode, cursor - start], [])
                want = [channel, event, mode, ordinal - start]
                if len(claims) > 1:
                    reason = "CONTESTED_ORDINAL"
                elif claims[0] != want:
                    reason = "WRONG_LINEAGE"
                elif observed[(channel, event, mode)][ordinal - start] > 1:
                    reason = "DUPLICATE_LOCAL_POINT"
                else:
                    reason = None
                if reason is None:
                    represented_count += 1
                else:
                    record(reason, ordinal, ordinal + 1, want, claims)
                cursor, j = ordinal + 1, j + 1
            record("NO_MAPPED_CLAIM", cursor, stop,
                   [channel, event, mode, cursor - start], [])

        capacity_span = None
        availability = None
        outside_plan = None
        if capacities is not None:
            start, stop = capacities[axis]
            capacity_span = stop - start
        if holes is not None:
            availability = capacity_span - sum(stop - start for start, stop in holes[axis])
            outside_plan = availability - planned_count
        result.append({
            "ordinal_space_id": axis,
            "expected_ordinal_count": planned_count,
            "uniquely_represented_expected_ordinal_count": represented_count,
            "unrepresented_expected_ordinal_count": planned_count - represented_count,
            "unrepresented_expected_ordinal_ranges": gaps,
            "unrepresented_expected_ordinal_reasons": reasons,
            "unrepresented_expected_ordinal_reason_runs": reason_runs,
            "declared_capacity_span": capacity_span,
            "available_in_declared_capacity_after_pinned_holes": availability,
            "available_outside_frozen_plan_after_pinned_holes": outside_plan,
        })
    return result


def audit(ledger, expected_ledger_sha256, roster, expected_roster_sha256, *,
          require_native_axis=False, native_axis_map=None, expected_native_axis_map_sha256=None,
          native_axis_capacity=None, expected_native_axis_capacity_sha256=None,
          native_axis_holes=None, expected_native_axis_holes_sha256=None):
    _pin(ledger, expected_ledger_sha256, "ledger")
    _pin(roster, expected_roster_sha256, "roster")
    expected, native = _plan(roster)
    if require_native_axis and not native:
        raise ValueError("required frozen native index basis is absent")
    aliases = None
    if native_axis_map is not None or expected_native_axis_map_sha256 is not None:
        if not native:
            raise ValueError("native-axis map requires a frozen native index basis")
        _pin(native_axis_map, expected_native_axis_map_sha256, "native-axis map")
        aliases = _alias_axes(native_axis_map, expected_roster_sha256, expected)
    capacities = None
    if native_axis_capacity is not None or expected_native_axis_capacity_sha256 is not None:
        if aliases is None:
            raise ValueError("native-axis capacity requires a pinned native-axis map")
        _pin(native_axis_capacity, expected_native_axis_capacity_sha256, "native-axis capacity")
        capacities = _axis_capacities(
            native_axis_capacity, expected_native_axis_map_sha256, aliases, expected)
    holes = None
    if native_axis_holes is not None or expected_native_axis_holes_sha256 is not None:
        if capacities is None:
            raise ValueError("native-axis holes require a pinned native-axis capacity")
        _pin(native_axis_holes, expected_native_axis_holes_sha256, "native-axis holes")
        holes = _axis_holes(native_axis_holes, expected_native_axis_capacity_sha256,
                            capacities, aliases, expected)
    observed, total_rows, native_indices = _rows(ledger, native)
    found = defaultdict(set)
    for channel, event, mode in observed:
        found[(channel, event)].add(mode)
    missing = sorted(expected.keys() - found.keys())
    unexpected = sorted(found.keys() - expected.keys())
    mismatched_modes, mismatched_counts, mismatched_points, duplicates = [], [], [], []
    native_mismatches = []
    for key in sorted(expected.keys() & found.keys()):
        mode, count, start = expected[key]
        modes = sorted(found[key])
        if modes != [mode]:
            mismatched_modes.append([*key, mode, modes])
        # Do not use extra or wrong-mode rows to meet the expected count.
        if mode not in found[key]:
            continue
        points = observed[(*key, mode)]
        actual_count = sum(points.values())
        if count != actual_count:
            mismatched_counts.append([*key, mode, count, actual_count])
        if native:
            for (point, returned), multiplicity in sorted(native_indices[(*key, mode)].items()):
                if 0 <= point < count and start + point != returned:
                    native_mismatches.append([*key, mode, point, start + point, returned, multiplicity])
        expected_indices = set(range(count))
        absent = sorted(expected_indices - points.keys())
        extra = sorted(points.keys() - expected_indices)
        if absent or extra:
            mismatched_points.append([*key, mode, absent, extra])
    for (*key, mode), points in sorted(observed.items()):
        duplicates.extend([*key, mode, index, n] for index, n in sorted(points.items()) if n > 1)
    issues = {"missing_events": missing, "unexpected_events": unexpected,
              "mode_mismatches": mismatched_modes, "count_mismatches": mismatched_counts,
              "point_index_mismatches": mismatched_points, "duplicate_points": duplicates}
    # Lists throughout, so the function and decoded CLI report agree.
    issues["missing_events"] = list(map(list, missing))
    issues["unexpected_events"] = list(map(list, unexpected))
    if native:
        issues["native_point_index_mismatches"] = native_mismatches
    scope = "PINNED_EXPORTED_ROW_WITH_NATIVE_AXIS_LEDGER_ONLY" if native else "PINNED_EXPORTED_ROW_LEDGER_ONLY"
    if aliases is not None:
        by_axis_index = defaultdict(list)
        for (channel, event, mode), indices in native_indices.items():
            axis = aliases.get((channel, mode))
            if axis is None:
                continue
            for point, ordinal in indices:
                by_axis_index[(axis, ordinal)].append([channel, event, mode, point])
        issues["shared_native_ordinal_collisions"] = [
            [axis, index, sorted(rows)] for (axis, index), rows in sorted(by_axis_index.items())
            if len({(c, m) for c, _, m, _ in rows}) > 1
        ]
        scope = "PINNED_EXPORTED_ROW_WITH_DECLARED_NATIVE_ORDINAL_SPACES_ONLY"
    if capacities is not None:
        issues["native_ordinals_outside_space_capacity"] = [
            [axis, index, *capacities[axis], sorted(rows)]
            for (axis, index), rows in sorted(by_axis_index.items())
            if not capacities[axis][0] <= index < capacities[axis][1]
        ]
        scope = "PINNED_EXPORTED_ROW_WITH_DECLARED_NATIVE_ORDINAL_CAPACITY_ONLY"
    if holes is not None:
        blocked = []
        for (axis, index), rows in sorted(by_axis_index.items()):
            hole = _overlapping_hole(holes[axis], index, index + 1)
            if hole is not None:
                blocked.append([axis, index, *hole, sorted(rows)])
        issues["native_ordinals_in_unavailable_ranges"] = blocked
        scope = "PINNED_EXPORTED_ROW_WITH_DECLARED_NATIVE_ORDINAL_CAPACITY_AND_HOLES_ONLY"
    coverage = {}
    if aliases is not None:
        coverage["declared_ordinal_space_coverage"] = _coverage(
            expected, observed, aliases, capacities, holes, by_axis_index)
    return {"status": "HOLD" if any(issues.values()) else "PASS",
            "scope": scope,
            "expected_rows": sum(count for _, count, _ in expected.values()),
            "observed_rows": total_rows, **issues, **coverage}


def _read(path):
    with path.open("rb") as f:
        return f.read(MAX_BYTES+1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("roster", type=Path)
    p.add_argument("--expected-ledger-sha256", required=True)
    p.add_argument("--expected-roster-sha256", required=True)
    p.add_argument("--require-native-axis", action="store_true")
    p.add_argument("--native-axis-map", type=Path)
    p.add_argument("--expected-native-axis-map-sha256")
    p.add_argument("--native-axis-capacity", type=Path)
    p.add_argument("--expected-native-axis-capacity-sha256")
    p.add_argument("--native-axis-holes", type=Path)
    p.add_argument("--expected-native-axis-holes-sha256")
    args = p.parse_args(argv)
    try:
        out = audit(_read(args.ledger), args.expected_ledger_sha256,
                    _read(args.roster), args.expected_roster_sha256,
                    require_native_axis=args.require_native_axis,
                    native_axis_map=_read(args.native_axis_map) if args.native_axis_map else None,
                    expected_native_axis_map_sha256=args.expected_native_axis_map_sha256,
                    native_axis_capacity=_read(args.native_axis_capacity) if args.native_axis_capacity else None,
                    expected_native_axis_capacity_sha256=args.expected_native_axis_capacity_sha256,
                    native_axis_holes=_read(args.native_axis_holes) if args.native_axis_holes else None,
                    expected_native_axis_holes_sha256=args.expected_native_axis_holes_sha256)
    except (OSError, ValueError, csv.Error, RecursionError) as exc:
        print(json.dumps({"status": "INVALID", "reason": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
