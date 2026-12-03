#!/usr/bin/env python3
"""Compare complete paired attempts by mutually exclusive active-phase sets.

Both arms must cover exactly the externally pinned initiated comparison IDs,
including failures, timeouts, and other outcomes. An ID labels a declared
pair; it does not establish comparable conditions or equal qualification.
Seconds accumulated across attempts are not system elapsed time or energy.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_attempt_phase_attribution import audit as audit_attempt, unique_pairs
    from .audit_attempt_phase_roster import MAX_BYTES, MAX_RECORDS, PIN, initiated_roster_sha256
else:
    from audit_attempt_phase_attribution import audit as audit_attempt, unique_pairs
    from audit_attempt_phase_roster import MAX_BYTES, MAX_RECORDS, PIN, initiated_roster_sha256


def audit(receipt, *, expected_initiated_ids_sha256):
    if not isinstance(receipt, dict) or receipt.keys() != {
        "initiated_attempt_ids", "baseline_receipts", "candidate_receipts",
    }:
        raise ValueError("expected initiated_attempt_ids and both receipt maps")
    ids = receipt["initiated_attempt_ids"]
    pin = expected_initiated_ids_sha256
    if not isinstance(pin, str) or PIN.fullmatch(pin) is None:
        raise ValueError("external initiated ID pin must be lowercase SHA-256")
    if initiated_roster_sha256(ids) != pin:
        raise ValueError("initiated ID set SHA-256 does not match the external pin")
    wanted = set(ids)
    baseline, candidate = receipt["baseline_receipts"], receipt["candidate_receipts"]
    for role, arm in (("baseline", baseline), ("candidate", candidate)):
        if not isinstance(arm, dict) or arm.keys() != wanted:
            raise ValueError(f"{role} receipts must exactly match the initiated ID roster")

    record_count = 0

    def decompose(item):
        nonlocal record_count
        records = item.get("phase_records") if isinstance(item, dict) else None
        if isinstance(records, list):
            record_count += len(records)
            if record_count > MAX_RECORDS:
                raise ValueError("combined phase-record budget exceeded")
        result = audit_attempt(item)
        atoms = {
            tuple(row["active_phases"]): Fraction(row["elapsed_s"])
            for row in result["exclusive_wall_partitions"]
        }
        elapsed = Fraction(result["elapsed_s"])
        if sum(atoms.values()) != elapsed:
            raise ValueError("exclusive partitions do not recover source elapsed time")
        return elapsed, result["terminal_outcome"], atoms

    sums = defaultdict(Fraction)
    signs = defaultdict(Counter)
    terminal = Counter()
    elapsed_a = elapsed_b = Fraction(0)
    pairs = []
    for i in sorted(wanted):
        a, oa, pa = decompose(baseline[i])
        b, ob, pb = decompose(candidate[i])
        terminal[oa, ob] += 1
        elapsed_a += a
        elapsed_b += b
        delta = b - a
        components = {}
        for k in sorted(pa.keys() | pb.keys()):
            d = pb.get(k, 0) - pa.get(k, 0)
            components[k] = d
            sums[k] += d
            if d:
                signs[k]["increased" if d > 0 else "decreased"] += 1
        if sum(components.values()) != delta:
            raise ValueError("exclusive partition deltas do not recover paired elapsed delta")
        pairs.append({
            "attempt_id": i,
            "baseline_outcome": oa,
            "candidate_outcome": ob,
            "candidate_minus_baseline_elapsed_s": str(delta),
            "exclusive_active_phase_deltas": [
                {"active_phases": k, "candidate_minus_baseline_s": str(d)}
                for k, d in components.items()
            ],
        })
    delta = elapsed_b - elapsed_a
    if sum(sums.values()) != delta:
        raise ValueError("exclusive partition totals do not recover cohort elapsed delta")
    return {
        "scope": "PAIRED_DECLARED_ATTEMPT_SECONDS_NOT_SYSTEM_ELAPSED_OR_ENERGY",
        "initiated_id_set_sha256": pin,
        "pin_scope": "INITIATED_IDS_ONLY_NOT_RECEIPT_CONTENT_OR_MATCH_VALIDITY",
        "initiated_attempt_pairs": len(ids),
        "baseline_attempt_seconds": str(elapsed_a),
        "candidate_attempt_seconds": str(elapsed_b),
        "candidate_minus_baseline_attempt_seconds": str(delta),
        "mean_delta_per_initiated_pair_s": str(delta / len(ids)),
        "terminal_outcome_transitions": [
            {"baseline_outcome": oa, "candidate_outcome": ob, "attempt_pairs": n}
            for (oa, ob), n in sorted(terminal.items())
        ],
        "exclusive_phase_set_deltas": [
            {
                "active_phases": k,
                "candidate_minus_baseline_attempt_seconds": str(total),
                "mean_delta_per_initiated_pair_s": str(total / len(ids)),
                "increased_pairs": signs[k]["increased"],
                "decreased_pairs": signs[k]["decreased"],
                "tied_pairs": len(ids) - sum(signs[k].values()),
            }
            for k, total in sorted(sums.items())
        ],
        "pairs": pairs,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-initiated-ids-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("oversized paired receipt")
        result = audit(json.loads(raw, object_pairs_hook=unique_pairs),
                       expected_initiated_ids_sha256=args.expected_initiated_ids_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid paired attempt receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
