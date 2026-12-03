#!/usr/bin/env python3
"""Give each pinned cluster one matched terminal-success sign vote.

Within each cluster compare candidate and baseline success counts. Unknowns
can each be zero or one; ties leave the conditional sign-test denominator.
Independent clusters and null sign symmetry are assumptions, not diagnostics.
The result is not a pooled attempt effect or proof of physical chip identity.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_attempt_phase_attribution import unique_pairs
    from .audit_attempt_phase_roster import MAX_ATTEMPTS, MAX_BYTES, initiated_roster_sha256
    from .audit_paired_attempt_mcnemar import binomial_tail
    from .audit_paired_attempt_phase_deltas import audit as paired_audit
    from .audit_weighted_mean_power import decimal
else:
    from audit_attempt_phase_attribution import unique_pairs
    from audit_attempt_phase_roster import MAX_ATTEMPTS, MAX_BYTES, initiated_roster_sha256
    from audit_paired_attempt_mcnemar import binomial_tail
    from audit_paired_attempt_phase_deltas import audit as paired_audit
    from audit_weighted_mean_power import decimal

POLICY = "clotho.clustered-attempt-sign.v1:CANDIDATE_SUPERIOR;logged-success=1;unknown=[0,1];other=0;cluster-ties-excluded"


def policy_sha256(cluster_by_attempt, alpha):
    if not isinstance(cluster_by_attempt, dict) or not 1 <= len(cluster_by_attempt) <= MAX_ATTEMPTS:
        raise ValueError("declare a nonempty bounded attempt-to-cluster map")
    initiated_roster_sha256(list(cluster_by_attempt))
    if any(not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}", v)
           for v in cluster_by_attempt.values()):
        raise ValueError("invalid declared cluster ID")
    a = decimal(alpha)
    if not 0 < a < 1:
        raise ValueError("exact decimal alpha must be strictly between zero and one")
    normalized = json.dumps([POLICY, str(a), sorted(cluster_by_attempt.items())],
                            separators=(",", ":"), ensure_ascii=True)
    return sha256(normalized.encode("ascii")).hexdigest()


def _votes(deltas):
    pos = sum(x > 0 for x in deltas)
    neg = sum(x < 0 for x in deltas)
    return {"positive_clusters": pos, "negative_clusters": neg,
            "tied_clusters": len(deltas) - pos - neg,
            "discordant_clusters": pos + neg, "p_value": str(binomial_tail(pos, neg))}


def audit(receipt, *, expected_initiated_ids_sha256, cluster_by_attempt, alpha, expected_policy_sha256):
    pin = policy_sha256(cluster_by_attempt, alpha)
    if not isinstance(expected_policy_sha256, str) or expected_policy_sha256 != pin:
        raise ValueError("cluster assignment or alpha policy differs from the external SHA-256")
    paired = paired_audit(receipt, expected_initiated_ids_sha256=expected_initiated_ids_sha256)
    rows = paired["pairs"]
    if cluster_by_attempt.keys() != {row["attempt_id"] for row in rows}:
        raise ValueError("cluster map must exactly cover the pinned initiated IDs")
    clusters = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        a, b = row["baseline_outcome"], row["candidate_outcome"]
        fixed = int(b == "success") - int(a == "success")
        item = clusters[cluster_by_attempt[row["attempt_id"]]]
        item[0] += fixed - (a == "unknown")
        item[1] += fixed + (b == "unknown")
        item[2] += 1
    best = _votes([x[1] for x in clusters.values()])
    worst = _votes([x[0] for x in clusters.values()])
    lo, hi = Fraction(best["p_value"]), Fraction(worst["p_value"])
    a = decimal(alpha)
    return {
        "scope": "CONDITIONAL_EQUAL_DECLARED_CLUSTER_SIGN_SENSITIVITY",
        "assumptions": "INDEPENDENT_CLUSTERS_AND_NULL_SIGN_SYMMETRY_NOT_VERIFIED",
        "policy": POLICY,
        "policy_sha256": pin,
        "initiated_id_set_sha256": paired["initiated_id_set_sha256"],
        "receipt_pin_scope": paired["pin_scope"],
        "initiated_attempt_pairs": paired["initiated_attempt_pairs"],
        "declared_clusters": len(clusters),
        "alpha": str(a),
        "cluster_bounds": [
            {"cluster_id": key, "attempt_pairs": n, "candidate_minus_baseline_successes": [l, u]}
            for key, (l, u, n) in sorted(clusters.items())],
        "candidate_favorable": best,
        "baseline_favorable": worst,
        "p_value_bounds": [str(lo), str(hi)],
        "decision": ("ALL_COMPLETIONS_REJECT" if hi <= a else "NO_COMPLETION_REJECTS"
                     if lo > a else "COMPLETION_SENSITIVE"),
    }


def _read(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("input exceeds byte cap")
    return json.loads(raw, object_pairs_hook=unique_pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--cluster-map", required=True, type=Path)
    parser.add_argument("--alpha", required=True)
    parser.add_argument("--expected-initiated-ids-sha256", required=True)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(_read(args.receipt), expected_initiated_ids_sha256=args.expected_initiated_ids_sha256,
                       cluster_by_attempt=_read(args.cluster_map), alpha=args.alpha,
                       expected_policy_sha256=args.expected_policy_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"clustered attempt sign audit unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
