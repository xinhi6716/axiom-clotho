#!/usr/bin/env python3
"""Quantify label-group exposure under a uniformly random fixed-size row split.

This is a design diagnostic, not a test of actual lineage or an estimate of
score inflation. Every row belongs to exactly one caller-declared group.
An exposed test row has at least one other row of its group in training.
"""
import argparse
from fractions import Fraction
import json
from math import comb
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _id, _keys, _pinned
else:
    from evaluate_curve_population_contrast import _id, _keys, _pinned

MAX_ROWS = 4096


def evaluate(plan):
    _keys(plan, ("groups", "test_rows"))
    groups = plan["groups"]
    k = plan["test_rows"]
    if type(groups) is not dict or not 1 <= len(groups) <= MAX_ROWS:
        raise ValueError("expected bounded nonempty group mapping")
    for name, size in groups.items():
        _id(name)
        if type(size) is not int or not 1 <= size <= MAX_ROWS:
            raise ValueError("group rows must be positive bounded integers")
    n = sum(groups.values())
    if type(k) is not int or not 1 <= k < n <= MAX_ROWS:
        raise ValueError("require 1 <= test_rows < total_rows <= 4096")

    # Given this row is in test, a nonexposed row requires all its siblings
    # in test. Cache by group size. All terms share a single denominator.
    denom = comb(n - 1, k - 1)
    by_size = {m: denom - (comb(n - m, k - m) if m <= k else 0)
               for m in set(groups.values())}
    numerator = sum(m * by_size[m] for m in groups.values())

    # No exposure anywhere iff the test set is a union of whole groups.
    # Each selected group specifies just one subset of its named rows.
    # Compute the coefficient of x**k in product_g (1 + x**size_g).
    # Complementing a subset preserves the count, saving work if k > n/2.
    degree = min(k, n - k)
    dp = [1] + [0] * degree
    used = 0
    for m in groups.values():
        for j in range(min(used + m, degree), m - 1, -1):
            dp[j] += dp[j - m]
        used += m
    subsets = comb(n, k)
    return {
        "scope": "UNIFORM_ROW_SPLIT_OF_DECLARED_GROUPS_NOT_PHYSICAL_LINEAGE_EVIDENCE",
        "total_rows": n, "test_rows": k,
        "expected_exposed_test_rows": str(Fraction(k * numerator, n * denom)),
        "expected_exposed_test_fraction": str(Fraction(numerator, n * denom)),
        "probability_any_exposed_test_row": str(1 - Fraction(dp[degree], subsets)),
        "no_exposure_test_subsets": str(dp[degree]),
        "total_test_subsets": str(subsets),
        "groups": {g: {"rows": m, "conditional_exposure_given_test": str(Fraction(by_size[m], denom)),
                        "expected_exposed_test_rows": str(Fraction(k * m * by_size[m], n * denom))}
                   for g, m in sorted(groups.items())},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--expected-plan-sha256", required=True)
    args = ap.parse_args(argv)
    try:
        report = evaluate(_pinned(args.plan, args.expected_plan_sha256))
    except (OSError, ValueError, RecursionError) as exc:
        ap.exit(2, f"{ap.prog}: {exc}\n")
    report["plan_sha256"] = args.expected_plan_sha256
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
