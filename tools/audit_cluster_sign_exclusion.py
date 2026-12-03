#!/usr/bin/env python3
"""Exact sensitivity to dropping at most K whole declared clusters.

This is a counterfactual audit of a fixed complete receipt, not permission to
exclude devices. The nominal sign test still assumes independent clusters and
null sign symmetry. Unknown logged terminals are independently unresolved.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_clustered_attempt_sign import audit as clustered, policy_sha256 as base_policy, _read
    from .audit_paired_attempt_mcnemar import binomial_tail
    from .audit_weighted_mean_power import decimal
else:
    from audit_clustered_attempt_sign import audit as clustered, policy_sha256 as base_policy, _read
    from audit_paired_attempt_mcnemar import binomial_tail
    from audit_weighted_mean_power import decimal


def policy_sha256(cluster_by_attempt, alpha, max_excluded_clusters):
    underlying = base_policy(cluster_by_attempt, alpha)
    n = len(set(cluster_by_attempt.values()))
    if type(max_excluded_clusters) is not int or not 0 <= max_excluded_clusters < n:
        raise ValueError("exclusion budget must be integer and leave a declared cluster")
    return sha256(f"clotho.cluster-sign-exclusion.v1\n{underlying}\n{max_excluded_clusters}\n"
                  .encode("ascii")).hexdigest()


def _groups(rows, endpoint):
    pos, neg, ties = [], [], []
    for row in rows:
        q = row["candidate_minus_baseline_successes"][endpoint]
        (pos if q > 0 else neg if q < 0 else ties).append(row["cluster_id"])
    return pos, neg, ties


def _report(pos, neg, ties, exclude, p):
    return {"excluded_cluster_ids": exclude, "positive_clusters": len(pos),
            "negative_clusters": len(neg), "tied_clusters": len(ties),
            "discordant_clusters": len(pos) + len(neg), "p_value": str(p)}


def audit(receipt, *, expected_initiated_ids_sha256, cluster_by_attempt, alpha,
          max_excluded_clusters, expected_policy_sha256):
    pin = policy_sha256(cluster_by_attempt, alpha, max_excluded_clusters)
    if expected_policy_sha256 != pin:
        raise ValueError("cluster, alpha or exclusion budget differs from external policy pin")
    unchanged = clustered(receipt, expected_initiated_ids_sha256=expected_initiated_ids_sha256,
                         cluster_by_attempt=cluster_by_attempt, alpha=alpha,
                         expected_policy_sha256=base_policy(cluster_by_attempt, alpha))
    budget = max_excluded_clusters
    bp, bn, bt = _groups(unchanged["cluster_bounds"], 1)
    wp, wn, wt = _groups(unchanged["cluster_bounds"], 0)
    # Switch an unknown to the less favorable completion and p cannot fall.
    # Removing a positive discordance cannot lower p; removing a negative
    # cannot raise it. Ties have no effect, so extrema need only one sign.
    drop_best, drop_worst = min(len(bn), budget), min(len(wp), budget)
    best = binomial_tail(len(bp), len(bn)-drop_best)
    worst = binomial_tail(len(wp)-drop_worst, len(wn))
    a = decimal(alpha)
    first_nonreject = None
    if worst > a:
        left, right = 0, drop_worst
        while left < right:
            mid = (left + right) // 2
            if binomial_tail(len(wp)-mid, len(wn)) > a:
                right = mid
            else:
                left = mid + 1
        first_nonreject = left
    return {
        "scope": "PINNED_EXCLUSION_SENSITIVITY_NOT_A_CRITERION_TO_DROP_CLUSTERS",
        "assumptions": unchanged["assumptions"],
        "policy_sha256": pin,
        "initiated_id_set_sha256": unchanged["initiated_id_set_sha256"],
        "initiated_attempt_pairs": unchanged["initiated_attempt_pairs"],
        "declared_clusters": unchanged["declared_clusters"],
        "cluster_bounds_before_exclusion": unchanged["cluster_bounds"],
        "alpha": str(a),
        "max_excluded_clusters": budget,
        "p_value_bounds_complete_roster": unchanged["p_value_bounds"],
        "p_value_bounds_after_exclusion": [str(best), str(worst)],
        "minimum_exclusions_for_possible_nonrejection_within_budget": first_nonreject,
        "first_nonrejection_cluster_ids": None if first_nonreject is None else wp[:first_nonreject],
        "candidate_favorable": _report(bp, bn[drop_best:], bt, bn[:drop_best], best),
        "baseline_favorable": _report(wp[drop_worst:], wn, wt, wp[:drop_worst], worst),
        "decision": ("REJECT_ALL_COMPLETIONS_AND_EXCLUSIONS" if worst <= a else
                     "NO_COMPLETION_OR_EXCLUSION_REJECTS" if best > a else "SENSITIVE"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--cluster-map", required=True, type=Path)
    parser.add_argument("--alpha", required=True)
    parser.add_argument("--max-excluded-clusters", required=True, type=int)
    parser.add_argument("--expected-initiated-ids-sha256", required=True)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        value = audit(_read(args.receipt), expected_initiated_ids_sha256=args.expected_initiated_ids_sha256,
                      cluster_by_attempt=_read(args.cluster_map), alpha=args.alpha,
                      max_excluded_clusters=args.max_excluded_clusters,
                      expected_policy_sha256=args.expected_policy_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"cluster exclusion audit unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(value, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
