#!/usr/bin/env python3
"""Exact affine break-even conditional on separately qualified all-in cost inputs.

Each policy has an upfront charge and a constant declared cost per initiated
attempt (successes, failures, and timeouts). The matching digests are references
to independently verified definitions; this tool does not verify their contents,
model physical energy, infer equal yield, or turn observed means into guarantees.
"""
import argparse
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs

PIN_FIELDS = {"qualification_protocol_sha256", "attempt_accounting_sha256", "cost_definition_sha256"}
POLICY_FIELDS = PIN_FIELDS | {"unit", "upfront_cost", "cost_per_initiated_attempt"}


def read_policy(policy):
    if not isinstance(policy, dict) or set(policy) != POLICY_FIELDS:
        raise ValueError("each policy requires the qualification, accounting and cost pins, unit and both costs")
    for field in PIN_FIELDS:
        if not isinstance(policy[field], str) or not re.fullmatch(r"[0-9a-f]{64}", policy[field]):
            raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    if not isinstance(policy["unit"], str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", policy["unit"]):
        raise ValueError("cost unit must be an explicit short identifier")
    upfront, recurring = map(decimal, (policy["upfront_cost"], policy["cost_per_initiated_attempt"]))
    if upfront < 0 or recurring < 0:
        raise ValueError("declared policy costs must be nonnegative")
    return upfront, recurring


def audit(receipt):
    if not isinstance(receipt, dict) or set(receipt) != {
        "qualification", "baseline", "candidate", "deployment_initiated_attempts"
    }:
        raise ValueError("expected qualification, both policies and the requested deployment scale")
    if receipt["qualification"] != "EXTERNALLY_ESTABLISHED_EQUAL_QUALIFICATION_ALL_INITIATED_ATTEMPTS":
        raise ValueError("externally established equal qualification and all initiated attempts must be declared")
    k = receipt["deployment_initiated_attempts"]
    if type(k) is not int or not 0 <= k <= 10**18:
        raise ValueError("deployment_initiated_attempts must be an integer in [0,10^18]")

    baseline, candidate = receipt["baseline"], receipt["candidate"]
    a, b = read_policy(baseline)
    c, d = read_policy(candidate)
    for field in sorted(PIN_FIELDS | {"unit"}):
        if baseline[field] != candidate[field]:
            raise ValueError(f"comparability mismatch: {field}")

    upfront_delta = c - a
    recurring_saving = b - d
    first = last = None
    tie = None
    positive_tie_status = "NONE"
    if recurring_saving:
        ratio = upfront_delta / recurring_saving
        if ratio.denominator == 1 and ratio >= 1:
            tie = int(ratio)
            positive_tie_status = "SINGLE"
    if recurring_saving > 0:
        first = max(1, ratio.numerator // ratio.denominator + 1)
        status = "STRICTLY_CHEAPER_FROM_FIRST_WIN_ONWARD"
    elif recurring_saving < 0:
        # Strict wins are positive integers strictly below the crossover.
        end = -((-ratio.numerator) // ratio.denominator) - 1
        if end >= 1:
            first, last = 1, end
        status = "EARLY_ONLY_STRICT_WINS" if first is not None else "NO_STRICT_WIN"
    elif upfront_delta < 0:
        first = 1
        status = "STRICTLY_CHEAPER_FROM_FIRST_WIN_ONWARD"
    else:
        status = "NO_STRICT_WIN"
        if upfront_delta == 0:
            positive_tie_status = "ALL_POSITIVE_HORIZONS"

    per_horizon = c + k*d - (a + k*b)
    return {
        "scope": "CONDITIONAL_AFFINE_COST_PROJECTION_ONLY",
        "unit": baseline["unit"],
        "deployment_initiated_attempts": k,
        "baseline_total_cost": str(a+k*b),
        "candidate_total_cost": str(c+k*d),
        "candidate_minus_baseline_at_deployment": str(per_horizon),
        "deployment_comparison": "CANDIDATE_STRICTLY_CHEAPER" if per_horizon < 0 else
                                 "CANDIDATE_STRICTLY_COSTLIER" if per_horizon > 0 else "EXACT_TIE",
        "candidate_incremental_upfront_cost": str(upfront_delta),
        "candidate_recurring_saving_per_initiated_attempt": str(recurring_saving),
        "positive_horizon_status": status,
        "first_strict_win_initiated_attempts": first,
        "last_strict_win_initiated_attempts": last,
        "positive_tie_status": positive_tie_status,
        "single_positive_tie_initiated_attempts": tie,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(16_385)
        if len(raw) > 16_384:
            raise ValueError("oversized comparison receipt")
        data = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid deployment cost receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(data, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
