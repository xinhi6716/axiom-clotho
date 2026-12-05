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
"""
import argparse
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
    if (type(payload) is not dict or payload.keys() != {"events"} or
            type(payload["events"]) is not list or not 1 <= len(payload["events"]) <= MAX_ROWS):
        raise ValueError("invalid frozen export roster")
    expected = {}
    total = 0
    for item in payload["events"]:
        if type(item) is not dict or item.keys() != PLAN_FIELDS:
            raise ValueError("invalid frozen event fields")
        mode = item["export_mode"]
        key = _identity(item["channel_id"], item["event_index"], mode)
        count = item["returned_rows"]
        if key in expected or type(count) is not int or not 1 <= count <= MAX_ROWS:
            raise ValueError("duplicate frozen event or invalid returned_rows")
        expected[key] = mode, count
        total += count
        if total > MAX_ROWS:
            raise ValueError("frozen returned-row budget exceeded")
    return expected


def _rows(raw):
    reader = csv.reader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    if next(reader, None) != list(FIELDS):
        raise ValueError("unexpected export ledger header")
    observed = defaultdict(Counter)
    count = 0
    for count, row in enumerate(reader, 1):
        if count > MAX_ROWS:
            raise ValueError("observed returned-row budget exceeded")
        if len(row) != len(FIELDS):
            raise ValueError("invalid export ledger row")
        channel, event, mode, point = row
        if not INDEX.fullmatch(event) or not INDEX.fullmatch(point):
            raise ValueError("noncanonical event_index or point_index")
        key = _identity(channel, int(event), mode)
        observed[(*key, mode)][int(point)] += 1
    return observed, count


def audit(ledger, expected_ledger_sha256, roster, expected_roster_sha256):
    _pin(ledger, expected_ledger_sha256, "ledger")
    _pin(roster, expected_roster_sha256, "roster")
    expected = _plan(roster)
    observed, total_rows = _rows(ledger)
    found = defaultdict(set)
    for channel, event, mode in observed:
        found[(channel, event)].add(mode)
    missing = sorted(expected.keys() - found.keys())
    unexpected = sorted(found.keys() - expected.keys())
    mismatched_modes, mismatched_counts, mismatched_points, duplicates = [], [], [], []
    for key in sorted(expected.keys() & found.keys()):
        mode, count = expected[key]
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
    return {"status": "HOLD" if any(issues.values()) else "PASS",
            "scope": "PINNED_EXPORTED_ROW_LEDGER_ONLY",
            "expected_rows": sum(count for _, count in expected.values()),
            "observed_rows": total_rows, **issues}


def _read(path):
    with path.open("rb") as f:
        return f.read(MAX_BYTES+1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("roster", type=Path)
    p.add_argument("--expected-ledger-sha256", required=True)
    p.add_argument("--expected-roster-sha256", required=True)
    args = p.parse_args(argv)
    try:
        out = audit(_read(args.ledger), args.expected_ledger_sha256,
                    _read(args.roster), args.expected_roster_sha256)
    except (OSError, ValueError, csv.Error, RecursionError) as exc:
        print(json.dumps({"status": "INVALID", "reason": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
