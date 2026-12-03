#!/usr/bin/env python3
"""Bound a one-sided exact McNemar p-value over unknown terminal outcomes.

Conditional on exchangeable discordant directions under the null and
independent pairs. The audit validates neither assumption. Unknowns can each
be 0 or 1, and abort/timeout/failure do not qualify as logged terminal success.
This is not equivalence, an effect size, a causal result, or a chip-level test
when the input pairs are clustered attempts.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_attempt_phase_attribution import unique_pairs
    from .audit_attempt_phase_roster import MAX_BYTES
    from .audit_paired_attempt_phase_deltas import audit as paired_audit
    from .audit_weighted_mean_power import decimal
else:
    from audit_attempt_phase_attribution import unique_pairs
    from audit_attempt_phase_roster import MAX_BYTES
    from audit_paired_attempt_phase_deltas import audit as paired_audit
    from audit_weighted_mean_power import decimal


POLICY = "clotho.mcnemar.v1:CANDIDATE_SUPERIOR;known-success=1;unknown=[0,1];other=0;tail=INCLUSIVE"


def policy_sha256(alpha):
    a = decimal(alpha)
    if not 0 < a < 1:
        raise ValueError("exact decimal alpha must be strictly between zero and one")
    return sha256(f"{POLICY}\n{a}\n".encode("ascii")).hexdigest()


def binomial_tail(candidate_only, baseline_only):
    """Inclusive upper tail; the no-discordance case returns one."""
    n, k = candidate_only + baseline_only, candidate_only
    if k == 0:
        return Fraction(1)
    # By symmetry, sum from j=0 through min(n-k,k-1), then complement if needed.
    direct = n - k <= k - 1
    last = (n - k) if direct else (k - 1)
    term, total = 1, 1
    for j in range(last):
        term = term * (n - j) // (j + 1)
        total += term
    p = Fraction(total, 1 << n)
    return p if direct else 1 - p


def _counts(pairs, *, candidate_favorable):
    c_only = b_only = 0
    for row in pairs:
        base, cand = row["baseline_outcome"], row["candidate_outcome"]
        b = (not candidate_favorable) if base == "unknown" else base == "success"
        c = candidate_favorable if cand == "unknown" else cand == "success"
        c_only += c and not b
        b_only += b and not c
    return {"candidate_only": c_only, "baseline_only": b_only,
            "discordant_pairs": c_only + b_only, "p_value": str(binomial_tail(c_only, b_only))}


def audit(receipt, *, expected_initiated_ids_sha256, alpha, expected_policy_sha256):
    pin = policy_sha256(alpha)
    if not isinstance(expected_policy_sha256, str) or expected_policy_sha256 != pin:
        raise ValueError("comparison policy does not match the external SHA-256")
    paired = paired_audit(receipt, expected_initiated_ids_sha256=expected_initiated_ids_sha256)
    rows = paired["pairs"]
    best = _counts(rows, candidate_favorable=True)
    worst = _counts(rows, candidate_favorable=False)
    lo, hi = Fraction(best["p_value"]), Fraction(worst["p_value"])
    a = decimal(alpha)
    # More candidate-only discordance cannot increase the tail at fixed
    # baseline-only count; more baseline-only cannot decrease it. The two
    # completions attain both extremes simultaneously for any pair statuses.
    decision = ("ALL_COMPLETIONS_REJECT" if hi <= a else "NO_COMPLETION_REJECTS"
                if lo > a else "COMPLETION_SENSITIVE")
    return {
        "scope": "CONDITIONAL_ONE_SIDED_EXACT_PAIRED_SUCCESS_SENSITIVITY",
        "assumptions": "INDEPENDENT_PAIRS_AND_NULL_EXCHANGEABLE_DISCORDANT_DIRECTIONS_NOT_VERIFIED",
        "initiated_id_set_sha256": paired["initiated_id_set_sha256"],
        "initiated_attempt_pairs": paired["initiated_attempt_pairs"],
        "receipt_pin_scope": paired["pin_scope"],
        "policy_sha256": pin,
        "policy": POLICY,
        "alpha": str(a),
        "unknown_outcomes": {
            role: sum(row[role + "_outcome"] == "unknown" for row in rows)
            for role in ("baseline", "candidate")},
        "candidate_favorable": best,
        "baseline_favorable": worst,
        "p_value_bounds": [str(lo), str(hi)],
        "decision": decision,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-initiated-ids-sha256", required=True)
    parser.add_argument("--alpha", required=True)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(MAX_BYTES+1)
        if len(raw) > MAX_BYTES:
            raise ValueError("oversized paired receipt")
        result = audit(json.loads(raw, object_pairs_hook=unique_pairs),
                       expected_initiated_ids_sha256=args.expected_initiated_ids_sha256,
                       alpha=args.alpha, expected_policy_sha256=args.expected_policy_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"paired terminal success audit unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
