#!/usr/bin/env python3
"""Bound a paired net-value comparison over a pinned value-per-success range.

Cost is sum of declared attempt-seconds, including unsuccessful runs. Unknown
outcomes remain unresolved independently; abort/timeout/failure do not qualify
as terminal success. This is not causal, equal quality, or an energy estimate.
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

POLICY = "clotho.attempt-value.v1:logged-success=1;unknown=[0,1];other=0;cost=attempt-seconds"


def _bounds(bounds):
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("declare exactly two decimal seconds-per-success bounds")
    lo, hi = map(decimal, bounds)
    if not 0 <= lo <= hi:
        raise ValueError("seconds-per-success bounds must be ordered and nonnegative")
    return lo, hi


def policy_sha256(bounds):
    lo, hi = _bounds(bounds)
    return sha256(f"{POLICY}\n{lo}\n{hi}\n".encode("ascii")).hexdigest()


def _preference(lo, hi):
    if lo > 0:
        return "CANDIDATE_STRICT"
    if hi < 0:
        return "BASELINE_STRICT"
    if lo == hi == 0:
        return "ALL_TIE"
    if lo == 0:
        return "CANDIDATE_WEAK"
    if hi == 0:
        return "BASELINE_WEAK"
    return "AMBIGUOUS"


def audit(receipt, *, expected_initiated_ids_sha256, success_value_bounds_s, expected_policy_sha256):
    lo, hi = _bounds(success_value_bounds_s)
    pin = policy_sha256(success_value_bounds_s)
    if not isinstance(expected_policy_sha256, str) or expected_policy_sha256 != pin:
        raise ValueError("seconds-per-success policy differs from external pin")
    paired = paired_audit(receipt, expected_initiated_ids_sha256=expected_initiated_ids_sha256)
    known_a = known_b = unknown_a = unknown_b = 0
    for pair in paired["pairs"]:
        a, b = pair["baseline_outcome"], pair["candidate_outcome"]
        known_a += a == "success"
        known_b += b == "success"
        unknown_a += a == "unknown"
        unknown_b += b == "unknown"
    dmin = known_b - known_a - unknown_a
    dmax = known_b - known_a + unknown_b
    elapsed = Fraction(paired["candidate_minus_baseline_attempt_seconds"])
    corners = [(v * d - elapsed, v, d) for v in (lo, hi) for d in (dmin, dmax)]
    worst, best = min(corners), max(corners)
    # A tie for each envelope slope is useful even if interior unknown assignments
    # can tie elsewhere; do not present these break-even points as exhaustive.
    def envelope_tie(d):
        root = elapsed / d if d else None
        return str(root) if root is not None and lo <= root <= hi else None

    def witness(corner):
        net, value, success_delta = corner
        return {"net_value_s": str(net), "seconds_per_success": str(value),
                "success_count_delta": success_delta}

    return {
        "scope": "PARTIAL_PAIRED_LOGGED_TERMINAL_VALUE_NOT_CAUSAL_QUALITY_OR_ENERGY",
        "initiated_id_set_sha256": paired["initiated_id_set_sha256"],
        "initiated_attempt_pairs": paired["initiated_attempt_pairs"],
        "receipt_pin_scope": paired["pin_scope"],
        "policy_sha256": pin,
        "policy": POLICY,
        "seconds_per_success_bounds": [str(lo), str(hi)],
        "known_successes": {"baseline": known_a, "candidate": known_b},
        "unresolved_outcomes": {"baseline": unknown_a, "candidate": unknown_b},
        "candidate_minus_baseline_elapsed_s": str(elapsed),
        "candidate_minus_baseline_success_count_bounds": [dmin, dmax],
        "candidate_minus_baseline_value_bounds_s": [str(worst[0]), str(best[0])],
        "minimum_value_witness": witness(worst),
        "maximum_value_witness": witness(best),
        "min_success_delta_envelope_tie_seconds_per_success": envelope_tie(dmin),
        "max_success_delta_envelope_tie_seconds_per_success": envelope_tie(dmax),
        "preference": _preference(worst[0], best[0]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-initiated-ids-sha256", required=True)
    parser.add_argument("--seconds-per-success", nargs=2, metavar=("LOW", "HIGH"), required=True)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("oversized paired receipt")
        result = audit(json.loads(raw, object_pairs_hook=unique_pairs),
                       expected_initiated_ids_sha256=args.expected_initiated_ids_sha256,
                       success_value_bounds_s=args.seconds_per_success,
                       expected_policy_sha256=args.expected_policy_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid paired attempt value receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
