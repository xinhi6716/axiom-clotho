#!/usr/bin/env python3
"""Account for paired elapsed-time changes by predeclared terminal success.

The four strata partition the externally pinned initiated ID roster, including
failures and timeouts. A success code is an accounting definition, not proof of
equivalent output quality. Dropping the regression contribution is arithmetic,
not a causal counterfactual about what would happen if those attempts succeeded.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_attempt_phase_attribution import unique_pairs
    from .audit_attempt_phase_roster import MAX_BYTES
    from .audit_paired_attempt_phase_deltas import audit as paired_audit
    from .audit_trace_split_digests import read_bounded
else:
    from audit_attempt_phase_attribution import unique_pairs
    from audit_attempt_phase_roster import MAX_BYTES
    from audit_paired_attempt_phase_deltas import audit as paired_audit
    from audit_trace_split_digests import read_bounded


STRATA = {
    (True, True): "both_success",
    (False, False): "both_non_success",
    (True, False): "success_regression",
    (False, True): "success_improvement",
}


def audit(receipt, *, expected_initiated_ids_sha256, success_code):
    if not isinstance(success_code, str) or success_code != "success":
        raise ValueError("select the protocol's successful terminal outcome")
    paired = paired_audit(receipt, expected_initiated_ids_sha256=expected_initiated_ids_sha256)
    groups = {name: [] for name in STRATA.values()}
    for row in paired["pairs"]:
        state = (row["baseline_outcome"] == success_code, row["candidate_outcome"] == success_code)
        delta = Fraction(row["candidate_minus_baseline_elapsed_s"])
        groups[STRATA[state]].append(delta)

    denominator = paired["initiated_attempt_pairs"]
    report = {}
    total = Fraction(0)
    for label, deltas in groups.items():
        gross_faster = sum((-v for v in deltas if v < 0), Fraction())
        gross_slower = sum((v for v in deltas if v > 0), Fraction())
        net = gross_slower - gross_faster
        total += net
        report[label] = {
            "attempt_pairs": len(deltas),
            "faster": sum(v < 0 for v in deltas),
            "slower": sum(v > 0 for v in deltas),
            "same_elapsed": sum(v == 0 for v in deltas),
            "gross_faster_attempt_seconds": str(gross_faster),
            "gross_slower_attempt_seconds": str(gross_slower),
            "net_candidate_minus_baseline_attempt_seconds": str(net),
            "contribution_per_initiated_pair_s": str(net / denominator),
        }
    if total != Fraction(paired["candidate_minus_baseline_attempt_seconds"]):
        raise ValueError("stratum deltas do not reconcile with the pinned paired total")

    nonregression = total - Fraction(report["success_regression"][
        "net_candidate_minus_baseline_attempt_seconds"])
    return {
        "scope": "PAIRED_TERMINAL_SUCCESS_TIME_ACCOUNTING_NOT_CAUSAL_OR_QUALITY",
        "initiated_id_set_sha256": paired["initiated_id_set_sha256"],
        "pin_scope": paired["pin_scope"],
        "success_code": success_code,
        "initiated_attempt_pairs": denominator,
        "net_candidate_minus_baseline_attempt_seconds": str(total),
        "nonregression_net_contribution_attempt_seconds": str(nonregression),
        "accounting_net_saving_disappears_without_regression_stratum": total < 0 <= nonregression,
        "outcome_strata": report,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-initiated-ids-sha256", required=True)
    parser.add_argument("--success-code", required=True)
    args = parser.parse_args(argv)
    try:
        raw = read_bounded(args.receipt)
        if len(raw) > MAX_BYTES:
            raise ValueError("oversized paired receipt")
        report = audit(json.loads(raw, object_pairs_hook=unique_pairs),
                       expected_initiated_ids_sha256=args.expected_initiated_ids_sha256,
                       success_code=args.success_code)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"paired terminal outcome time audit unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
