#!/usr/bin/env python3
"""Sum phase exposure over an explicitly declared initiated-attempt roster.

Input: {"initiated_attempt_ids": [id, ...], "receipts": {id: single_attempt_receipt}}.
A missing receipt is not assigned zero time. These are attempt-seconds, not
shared-clock makespan, resource occupancy, or idle/energy measurements.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_attempt_phase_attribution import KINDS, OUTCOMES, audit as audit_attempt, unique_pairs
else:
    from audit_attempt_phase_attribution import KINDS, OUTCOMES, audit as audit_attempt, unique_pairs

MAX_BYTES = 4_000_000
MAX_ATTEMPTS = 2000
MAX_RECORDS = 20_000
ATTEMPT_ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}")
METRICS = ("elapsed", "any_recorded_phase", "unclassified", "multiple_phase_kinds",
           "multiple_phase_records", "raw_sum_of_phase_record_durations")


def audit(roster):
    if not isinstance(roster, dict) or set(roster) != {"initiated_attempt_ids", "receipts"}:
        raise ValueError("expected initiated_attempt_ids and receipts")
    ids, receipts = roster["initiated_attempt_ids"], roster["receipts"]
    if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_ATTEMPTS:
        raise ValueError("expected nonempty bounded initiated roster")
    if not all(isinstance(i, str) and ATTEMPT_ID.fullmatch(i) for i in ids):
        raise ValueError("invalid attempt ID")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate initiated attempt ID")
    if not isinstance(receipts, dict) or receipts.keys() - set(ids):
        raise ValueError("receipt ID outside declared initiated roster")
    missing = [i for i in ids if i not in receipts]
    totals = dict.fromkeys(METRICS, Fraction(0))
    by_kind = dict.fromkeys(sorted(KINDS), Fraction(0))
    by_outcome = Counter(dict.fromkeys(sorted(OUTCOMES), 0))
    partitions = defaultdict(Fraction)
    n_records = 0
    for attempt_id in ids:
        if attempt_id not in receipts:
            continue
        receipt = receipts[attempt_id]
        records = receipt.get("phase_records") if isinstance(receipt, dict) else None
        if isinstance(records, list):
            n_records += len(records)
            if n_records > MAX_RECORDS:
                raise ValueError("too many phase records in the roster")
        try:
            result = audit_attempt(receipt)
        except ValueError as exc:
            raise ValueError(f"attempt {attempt_id}: {exc}") from exc
        by_outcome[result["terminal_outcome"]] += 1
        for key in METRICS:
            totals[key] += Fraction(result[key + "_s"])
        for key, value in result["wall_union_by_phase_s"].items():
            by_kind[key] += Fraction(value)
        for row in result["exclusive_wall_partitions"]:
            partitions[tuple(row["active_phases"])] += Fraction(row["elapsed_s"])
    return {
        "scope": "DECLARED_ROSTER_ATTEMPT_SECONDS_NOT_SYSTEM_WALL_TIME",
        "initiated_attempts": len(ids),
        "attempts_with_receipts": len(receipts),
        "missing_receipt_attempt_ids": missing,
        "complete_for_declared_roster": not missing,
        "observed_terminal_outcome_counts": dict(by_outcome),
        "observed_attempt_seconds": {k: str(v) for k, v in totals.items()},
        "observed_union_by_phase_attempt_seconds": {k: str(v) for k, v in by_kind.items()},
        "observed_exclusive_partitions": [
            {"active_phases": list(k), "attempt_seconds": str(v)}
            for k, v in sorted(partitions.items())
        ],
        "mean_observed_elapsed_per_initiated_attempt_s": (
            None if missing else str(totals["elapsed"] / len(ids))
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.roster.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("oversized attempt roster")
        result = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid attempt roster: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["complete_for_declared_roster"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
