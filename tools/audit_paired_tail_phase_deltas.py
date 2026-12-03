#!/usr/bin/env python3
"""Decompose exactly the same paired attempts at or above the elapsed tail cutoff.

Cutoff is the nearest-rank quantile of candidate-minus-baseline elapsed times
over the entire externally pinned initiated roster, including failures and
timeouts. All ties enter the tail. Exclusive phase sets are summed only after
selection by overall elapsed time. This is descriptive attempt-time, not
system elapsed time, quality, energy or a causal estimate.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_attempt_phase_attribution import unique_pairs
    from .audit_attempt_phase_roster import MAX_BYTES
    from .audit_paired_attempt_phase_deltas import audit as paired_audit
    from .audit_paired_attempt_tail import exact
    from .audit_trace_split_digests import read_bounded
else:
    from audit_attempt_phase_attribution import unique_pairs
    from audit_attempt_phase_roster import MAX_BYTES
    from audit_paired_attempt_phase_deltas import audit as paired_audit
    from audit_paired_attempt_tail import exact
    from audit_trace_split_digests import read_bounded


def audit(receipt, *, expected_initiated_ids_sha256, quantile):
    q = exact(quantile)
    if not 0 < q <= 1:
        raise ValueError("quantile must be in (0, 1]")
    pairs = paired_audit(receipt, expected_initiated_ids_sha256=expected_initiated_ids_sha256)
    timings = [(Fraction(row["candidate_minus_baseline_elapsed_s"]), row)
               for row in pairs["pairs"]]
    n = len(timings)
    rank = (q.numerator * n + q.denominator - 1) // q.denominator
    cutoff = sorted(d for d, _ in timings)[rank - 1]
    selected = [(d, row) for d, row in timings if d >= cutoff]
    k = len(selected)
    totals = defaultdict(Fraction)
    inflow = defaultdict(Fraction)
    savings = defaultdict(Fraction)
    signs = defaultdict(Counter)
    terminal = Counter()
    tail_delta = Fraction()
    for d, row in selected:
        tail_delta += d
        terminal[row["baseline_outcome"], row["candidate_outcome"]] += 1
        for cell in row["exclusive_active_phase_deltas"]:
            phase = tuple(cell["active_phases"])
            change = Fraction(cell["candidate_minus_baseline_s"])
            totals[phase] += change
            if change > 0:
                inflow[phase] += change
                signs[phase]["increased"] += 1
            elif change < 0:
                savings[phase] -= change
                signs[phase]["decreased"] += 1
    if sum(totals.values()) != tail_delta:
        raise ValueError("phase totals failed to reconcile the same selected pairs")
    return {
        "scope": "EMPIRICAL_PAIRED_TAIL_EXCLUSIVE_PHASE_SETS_NOT_CAUSAL",
        "initiated_id_set_sha256": pairs["initiated_id_set_sha256"],
        "pin_scope": pairs["pin_scope"],
        "initiated_attempt_pairs": n,
        "paired_quantile": str(q),
        "one_based_nearest_rank": rank,
        "inclusive_tail_cutoff_s": str(cutoff),
        "tail_pairs": k,
        "tail_fraction": str(Fraction(k, n)),
        "cutoff_tie_pairs": sum(d == cutoff for d, _ in selected),
        "tail_attempt_ids": sorted(row["attempt_id"] for _, row in selected),
        "tail_total_candidate_minus_baseline_attempt_seconds": str(tail_delta),
        "tail_mean_candidate_minus_baseline_s": str(tail_delta / k),
        "tail_terminal_outcome_transitions": [
            {"baseline_outcome": a, "candidate_outcome": b, "attempt_pairs": count}
            for (a, b), count in sorted(terminal.items())
        ],
        "tail_exclusive_phase_deltas": [
            {
                "active_phases": list(phase),
                "net_candidate_minus_baseline_attempt_seconds": str(total),
                "gross_increase_attempt_seconds": str(inflow[phase]),
                "gross_decrease_attempt_seconds": str(savings[phase]),
                "mean_per_tail_pair_s": str(total / k),
                "increased_pairs": signs[phase]["increased"],
                "decreased_pairs": signs[phase]["decreased"],
                "tied_pairs": k - sum(signs[phase].values()),
            }
            for phase, total in sorted(totals.items())
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-initiated-ids-sha256", required=True)
    parser.add_argument("--quantile", required=True)
    args = parser.parse_args(argv)
    try:
        raw = read_bounded(args.receipt)
        if len(raw) > MAX_BYTES:
            raise ValueError("oversized paired receipt")
        out = audit(json.loads(raw, object_pairs_hook=unique_pairs),
                    expected_initiated_ids_sha256=args.expected_initiated_ids_sha256,
                    quantile=args.quantile)
    except (OSError, ValueError, RecursionError) as error:
        print(f"paired tail phase audit unavailable: {error}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
