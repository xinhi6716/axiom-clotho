#!/usr/bin/env python3
"""Sharp finite-roster coverage and accepted-risk bounds for a frozen cut.

A score at the threshold is accepted. Each closed score interval and missing
binary error label can be realized independently. Risk is conditional on at
least one accepted case; zero-acceptance realizations are tracked separately.
This is not population inference or an audit of how the intervals were formed.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, fields, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, fields, items, match, pinned, query_number


def probability(value):
    q = query_number(value)
    if not 0 <= q <= 1:
        raise ValueError("confidence score must be in [0,1]")
    return q


def ids(values):
    result = set()
    for value in values:
        if not match(value, IDENT) or value in result:
            raise ValueError("invalid or duplicate case ID")
        result.add(value)
    return result


def extremum(mandatory, optional, errors, maximize):
    # Complete unknown labels in the favorable direction. Starting at the
    # mandatory ratio, adding a 0 can only lower it and a 1 can only raise it.
    # When that set is empty, admitting one opposite label attains the only
    # possible conditional extremum; no all-rejected ratio is invented.
    def incorrect(case):
        return maximize if errors[case] is None else errors[case]

    accepted = sorted(mandatory | {case for case in optional if incorrect(case) == maximize})
    if not accepted:
        accepted = [min(optional)]
    bad = [case for case in accepted if incorrect(case)]
    return {"risk": str(Fraction(len(bad), len(accepted))), "accepted_case_ids": accepted,
            "incorrect_case_ids": bad}


def audit(plan, evidence):
    fields(plan, {"threshold", "case_ids"})
    fields(evidence, {"rows"})
    threshold = probability(plan["threshold"])
    expected = ids(items(plan["case_ids"], 1, 2048))
    categories = {"definite_accept": set(), "definite_reject": set(), "boundary": set()}
    errors = {}
    for row in items(evidence["rows"], len(expected), len(expected)):
        fields(row, {"case_id", "score_lo", "score_hi", "incorrect"})
        case = row["case_id"]
        if not match(case, IDENT) or case not in expected or case in errors:
            raise ValueError("score evidence does not match frozen case roster")
        lo, hi = probability(row["score_lo"]), probability(row["score_hi"])
        error = row["incorrect"]
        if lo > hi or (error is not None and type(error) is not bool):
            raise ValueError("invalid score interval or binary error label")
        kind = "definite_accept" if lo >= threshold else "definite_reject" if hi < threshold else "boundary"
        categories[kind].add(case)
        errors[case] = error

    mandatory, optional = categories["definite_accept"], categories["boundary"]
    a, b, n = len(mandatory), len(mandatory) + len(optional), len(expected)
    return {
        "scope": "EXACT_FROZEN_CUT_INDEPENDENT_SCORE_INTERVALS_NOT_POPULATION",
        "threshold": str(threshold), "planned": n,
        "cases": {key: sorted(value) for key, value in categories.items()},
        "accepted_count_lower": a, "accepted_count_upper": b,
        "coverage_lower": str(Fraction(a, n)), "coverage_upper": str(Fraction(b, n)),
        "zero_acceptance_possible": a == 0,
        "risk_given_nonempty": None if b == 0 else {
            "lower": extremum(mandatory, optional, errors, False),
            "upper": extremum(mandatory, optional, errors, True),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("plan", "evidence"):
        parser.add_argument(label, type=Path)
        parser.add_argument(f"--expected-{label}-sha256", required=True)
    args = parser.parse_args()
    try:
        result = audit(pinned(args.plan, args.expected_plan_sha256),
                       pinned(args.evidence, args.expected_evidence_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"score uncertainty audit unavailable: {exc}\n")
    result.update(plan_sha256=args.expected_plan_sha256, evidence_sha256=args.expected_evidence_sha256)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
