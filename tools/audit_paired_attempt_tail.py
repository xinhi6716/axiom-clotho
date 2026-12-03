#!/usr/bin/env python3
"""Audit the upper empirical tail of paired candidate-minus-baseline durations.

Compute nearest rank on WITHIN-PAIR differences, not on marginal elapsed
times. Every externally pinned initiated ID contributes, including timeouts
and failures. Same/changed outcomes are descriptive, never exclusion flags.
The caller declares the quantile and nonnegative slowdown limit beforehand.
This is neither a population quantile nor a quality or deployment decision.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_attempt_phase_attribution import unique_pairs
    from .audit_attempt_phase_roster import MAX_BYTES
    from .audit_paired_attempt_phase_deltas import audit as paired_audit
else:
    from audit_attempt_phase_attribution import unique_pairs
    from audit_attempt_phase_roster import MAX_BYTES
    from audit_paired_attempt_phase_deltas import audit as paired_audit


EXACT = re.compile(r"[0-9]+(?:\.[0-9]+|/[1-9][0-9]*)?\Z")


def exact(value):
    if not isinstance(value, str) or len(value) > 48 or EXACT.fullmatch(value) is None:
        raise ValueError("quantile and limit must be bounded unsigned exact numbers")
    return Fraction(value)


def audit(receipt, *, expected_initiated_ids_sha256, quantile, slowdown_limit_s):
    q, limit = exact(quantile), exact(slowdown_limit_s)
    if not 0 < q <= 1:
        raise ValueError("quantile must be in (0, 1]")
    paired = paired_audit(receipt, expected_initiated_ids_sha256=expected_initiated_ids_sha256)
    pairs = [(Fraction(row["candidate_minus_baseline_elapsed_s"]), row)
             for row in paired["pairs"]]
    pairs.sort(key=lambda item: (item[0], item[1]["attempt_id"]))
    n = len(pairs)
    rank = (q.numerator * n + q.denominator - 1) // q.denominator
    at_rank, worst = pairs[rank - 1][0], pairs[-1][0]
    breaches = [row for d, row in pairs if d > limit]
    strata = {}
    for status, changed in (("same_terminal_outcome", False), ("changed_terminal_outcome", True)):
        group = [(d, row) for d, row in pairs
                 if (row["baseline_outcome"] != row["candidate_outcome"]) == changed]
        strata[status] = {
            "attempt_pairs": len(group),
            "strictly_above_limit_pairs": sum(d > limit for d, _ in group),
            "max_candidate_minus_baseline_s": str(group[-1][0]) if group else None,
        }
    return {
        "scope": "EMPIRICAL_PAIRED_INITIATED_DURATION_TAIL_NOT_POPULATION_OR_QUALITY",
        "initiated_id_set_sha256": paired["initiated_id_set_sha256"],
        "pin_scope": paired["pin_scope"],
        "initiated_attempt_pairs": n,
        "candidate_faster_pairs": sum(d < 0 for d, _ in pairs),
        "equal_elapsed_pairs": sum(d == 0 for d, _ in pairs),
        "candidate_slower_pairs": sum(d > 0 for d, _ in pairs),
        "paired_quantile": str(q),
        "one_based_nearest_rank": rank,
        "nearest_rank_candidate_minus_baseline_s": str(at_rank),
        "max_candidate_minus_baseline_s": str(worst),
        "max_delta_pairs": [row["attempt_id"] for d, row in pairs if d == worst],
        "slowdown_limit_s": str(limit),
        "quantile_at_or_below_limit": at_rank <= limit,
        "strictly_above_limit_pairs": len(breaches),
        "strictly_above_limit_fraction": str(Fraction(len(breaches), n)),
        "strictly_above_limit_attempt_ids": sorted(row["attempt_id"] for row in breaches),
        "outcome_comparison": strata,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-initiated-ids-sha256", required=True)
    parser.add_argument("--quantile", required=True)
    parser.add_argument("--slowdown-limit-s", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("oversized paired receipt")
        report = audit(json.loads(raw, object_pairs_hook=unique_pairs),
                       expected_initiated_ids_sha256=args.expected_initiated_ids_sha256,
                       quantile=args.quantile, slowdown_limit_s=args.slowdown_limit_s)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"paired attempt tail audit unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(not report["quantile_at_or_below_limit"])


if __name__ == "__main__":
    raise SystemExit(main())
