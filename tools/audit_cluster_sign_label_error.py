#!/usr/bin/env python3
"""Exact cluster-sign fragility under a budget of recorded binary-status flips.

Keep the full pinned cluster roster. Explicit unknowns can be completed either
way at no cost. A known recorded status can flip only in this counterfactual,
not in the input ledger. Positive votes are candidate excess success counts.
No allowance for dependence between clusters or violations of null sign symmetry.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_clustered_attempt_sign import audit as clustered, policy_sha256 as cluster_pin, _read
    from .audit_paired_attempt_mcnemar import binomial_tail
    from .audit_weighted_mean_power import decimal
else:
    from audit_clustered_attempt_sign import audit as clustered, policy_sha256 as cluster_pin, _read
    from audit_paired_attempt_mcnemar import binomial_tail
    from audit_weighted_mean_power import decimal


MAX_CLUSTERS = 32
MAX_FLIPS = 16


def policy_sha256(cluster_by_attempt, alpha, max_label_flips):
    suffix = cluster_pin(cluster_by_attempt, alpha)
    if len(set(cluster_by_attempt.values())) > MAX_CLUSTERS:
        raise ValueError("too many clusters for exact status-flip sensitivity")
    if type(max_label_flips) is not int or not 0 <= max_label_flips <= MAX_FLIPS:
        raise ValueError("invalid global binary-status flip budget")
    return sha256(f"clotho.cluster-sign-label-error.v1\n{suffix}\n{max_label_flips}\n"
                  .encode("ascii")).hexdigest()


def downward_options(delta, cap):
    if delta < 0:
        return ((-1, 0),)
    if delta == 0:
        return ((0, 0), (-1, 1)) if cap else ((0, 0),)
    return ((1, 0),) + (((0, delta),) if delta <= cap else ()) + (
        ((-1, delta+1),) if delta+1 <= cap else ())


def audit(receipt, *, expected_initiated_ids_sha256, cluster_by_attempt, alpha,
          max_label_flips, expected_policy_sha256):
    pin = policy_sha256(cluster_by_attempt, alpha, max_label_flips)
    if expected_policy_sha256 != pin:
        raise ValueError("cluster, alpha or flip budget differs from external SHA-256 policy")
    base = clustered(receipt, expected_initiated_ids_sha256=expected_initiated_ids_sha256,
                     cluster_by_attempt=cluster_by_attempt, alpha=alpha,
                     expected_policy_sha256=cluster_pin(cluster_by_attempt, alpha))
    down = defaultdict(list)
    for attempt, group in sorted(cluster_by_attempt.items()):
        a = receipt["baseline_receipts"][attempt]["terminal_outcome"]
        b = receipt["candidate_receipts"][attempt]["terminal_outcome"]
        if a not in {"success", "unknown"}:
            down[group].append((attempt, "baseline", 1))
        if b == "success":
            down[group].append((attempt, "candidate", 0))
    rows = base["cluster_bounds"]
    # Worst free unknown completion minimizes each cluster sum. Flips in the
    # opposite direction never worsen a one-sided candidate tail: negative
    # -> tie -> positive is monotone favorable at any other vote totals.
    states = {(0,0): (0, ())}
    for row in rows:
        d = row["candidate_minus_baseline_successes"][0]
        g = row["cluster_id"]
        opts = downward_options(d, len(down[g]))
        next_states = {}
        for (p,n), (used,path) in states.items():
            for vote,need in opts:
                total = used+need
                if total > max_label_flips:
                    continue
                key = (p+int(vote>0), n+int(vote<0))
                item = (total, path+(need,))
                if key not in next_states or item < next_states[key]:
                    next_states[key] = item
        states = next_states

    scored = [(binomial_tail(p,n), used,p,n,path) for (p,n),(used,path) in states.items()]
    a = decimal(alpha)
    robust = min(scored, key=lambda x: (-x[0],x[1],x[2],x[3],x[4]))
    crossing = min((x for x in scored if x[0]>a),
                   key=lambda x:(x[1],-x[0],x[2],x[3],x[4]), default=None)

    def witness(state):
        if state is None:
            return None
        p_value, cost, pos, neg, path = state
        changes = []
        for row, count in zip(rows, path):
            group = row["cluster_id"]
            changes.extend({"cluster_id": group,"attempt_id": i,"arm": arm,
                            "hypothetical_success": bit} for i,arm,bit in down[group][:count])
        return {"p_value":str(p_value),"flips":cost,"positive_clusters":pos,"negative_clusters":neg,
                "tied_clusters":len(rows)-pos-neg,"hypothetical_status_flips":changes}

    return {
        "scope":"COUNTERFACTUAL_RECORDED_BINARY_STATUS_ERROR_WITH_COMPLETE_CLUSTER_ROSTER",
        "assumptions":base["assumptions"],
        "policy_sha256":pin,
        "alpha":str(a),
        "max_label_flips":max_label_flips,
        "initiated_id_set_sha256":base["initiated_id_set_sha256"],
        "initiated_attempt_pairs":base["initiated_attempt_pairs"],
        "declared_clusters":len(rows),
        "worst_p_value_no_recorded_label_errors":base["p_value_bounds"][1],
        "worst_p_value_after_label_errors":str(robust[0]),
        "minimum_flips_for_possible_nonrejection_within_budget":None if crossing is None else crossing[1],
        "worst_case_witness":witness(robust),
        "first_nonrejection_witness":witness(crossing),
        "rejects_for_all_allowed_errors_and_unknown_completions":robust[0]<=a,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--cluster-map", required=True, type=Path)
    parser.add_argument("--alpha", required=True)
    parser.add_argument("--max-label-flips", required=True, type=int)
    parser.add_argument("--expected-initiated-ids-sha256", required=True)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        out = audit(_read(args.receipt), expected_initiated_ids_sha256=args.expected_initiated_ids_sha256,
                    cluster_by_attempt=_read(args.cluster_map), alpha=args.alpha,
                    max_label_flips=args.max_label_flips, expected_policy_sha256=args.expected_policy_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"cluster sign label error unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
