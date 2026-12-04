#!/usr/bin/env python3
"""Exact finite-roster right-step area under a selective risk curve.

Accept score ties together, higher score first. For each newly admitted block,
multiply the increment in accepted fraction by the risk of the enlarged prefix.
Unobserved errors are binary unknowns; a frozen exact count per group is optional.
The feasible area endpoint completions are witnesses, not confidence limits.
Each prefix risk interval is sharp pointwise; endpoints at different prefixes
need not be obtained by the same completion.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, fields, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, fields, items, match, pinned, query_number

MAX_CASES = 256


def audit(plan, evidence):
    fields(plan, {"cases", "missing_error_counts"})
    fields(evidence, {"errors"})
    cases, blocks = {}, defaultdict(list)
    for row in items(plan["cases"], 1, MAX_CASES):
        fields(row, {"case_id", "group_id", "score"})
        key, group = row["case_id"], row["group_id"]
        if not match(key, IDENT) or key in cases or not match(group, IDENT):
            raise ValueError("invalid or duplicate planned case ID, or invalid group ID")
        score = query_number(row["score"])
        cases[key] = group
        blocks[score].append(key)
    binary = {}
    for row in items(evidence["errors"], 0, len(cases)):
        fields(row, {"case_id", "error"})
        key, err = row["case_id"], row["error"]
        if not match(key, IDENT) or key not in cases or key in binary:
            raise ValueError("foreign, invalid or duplicate evidence case ID")
        if err is not None and (type(err) is not int or err not in (0, 1)):
            raise ValueError("error must be exact binary or null")
        binary[key] = err
    missing = defaultdict(list)
    for key, group in cases.items():
        if binary.get(key) is None:
            missing[group].append(key)

    quota = plan["missing_error_counts"]
    if type(quota) is not dict or any(
        group not in cases.values() or type(k) is not int or not 0 <= k <= len(missing[group])
        for group, k in quota.items()
    ):
        raise ValueError("invalid frozen missing-error count")

    n, accepted, known = len(cases), 0, 0
    ordered = [(s, sorted(blocks[s])) for s in sorted(blocks, reverse=True)]
    weights, per_block, missing_prefix, steps = {}, [], Counter(), []
    for score, keys in ordered:
        step_size = len(keys)
        accepted += step_size
        known += sum(binary.get(k) == 1 for k in keys)
        missing_prefix.update(cases[k] for k in keys if binary.get(k) is None)
        lo, hi = known, known
        for group, adds in missing_prefix.items():
            if group in quota:
                lo += max(0, quota[group] - (len(missing[group]) - adds))
                hi += min(quota[group], adds)
            else:
                hi += adds
        mass = Fraction(step_size, n)
        per_block.append(mass / accepted)
        steps.append({"threshold": str(score), "newly_accepted": step_size, "accepted": accepted,
                      "coverage": str(Fraction(accepted, n)), "coverage_increment": str(mass),
                      "known_errors": known, "accepted_unresolved": missing_prefix.total(),
                      "risk_lower": str(Fraction(lo, accepted)),
                      "risk_upper": str(Fraction(hi, accepted))})

    suffix = Fraction(0)
    for (_, keys), term in zip(reversed(ordered), reversed(per_block), strict=True):
        suffix += term
        for key in keys:
            weights[key] = suffix
    fixed = sum((weights[k] for k in cases if binary.get(k) == 1), Fraction(0))
    low_keys, high_keys = [], []
    for group, keys in missing.items():
        if group not in quota:
            high_keys.extend(keys)
        else:
            asc = sorted(keys, key=lambda k: (weights[k], k))
            desc = sorted(keys, key=lambda k: (-weights[k], k))
            low_keys.extend(asc[:quota[group]])
            high_keys.extend(desc[:quota[group]])
    lo = fixed + sum((weights[k] for k in low_keys), Fraction(0))
    hi = fixed + sum((weights[k] for k in high_keys), Fraction(0))
    return {
        "scope": "EXACT_FINITE_ROSTER_RIGHT_STEP_AURC_BINARY_MISSING",
        "roster_cases": n, "unresolved_cases": sum(map(len, missing.values())),
        "area_lower": str(lo), "area_upper": str(hi),
        "lower_witness_missing_errors": sorted(low_keys),
        "upper_witness_missing_errors": sorted(high_keys),
        "steps": steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "evidence"):
        parser.add_argument(key, type=Path)
        parser.add_argument(f"--expected-{key}-sha256", required=True)
    a = parser.parse_args()
    try:
        result = audit(pinned(a.plan, a.expected_plan_sha256),
                       pinned(a.evidence, a.expected_evidence_sha256))
    except (OSError, ArithmeticError, RecursionError, ValueError) as exc:
        parser.exit(2, f"Selective risk area audit unavailable: {exc}\n")
    result.update(plan_sha256=a.expected_plan_sha256, evidence_sha256=a.expected_evidence_sha256)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
