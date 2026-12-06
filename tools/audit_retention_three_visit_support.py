#!/usr/bin/env python3
"""Sharp three-visit joint success counts from marginal and pair intersections.

The caller must establish that the declared counts refer to the same roster,
with a known binary success/failure at every visit. This is not an estimator
for unrelated CDFs, missing reads, or the state between observations.
"""
import argparse
import json
from pathlib import Path


def audit(data):
    """Return exact inclusive bounds and aggregate endpoint witnesses."""
    if not isinstance(data, dict):
        raise ValueError("input must be a JSON object")
    cohort = data.get("cohort_id")
    if not isinstance(cohort, str) or not cohort.strip():
        raise ValueError("cohort_id must be a nonempty string")
    if data.get("same_complete_cohort") is not True:
        raise ValueError("same_complete_cohort must be explicitly true")
    n = data.get("enrolled")
    if type(n) is not int or n < 1:
        raise ValueError("enrolled must be a positive integer")
    visits = data.get("visits")
    if (
        not isinstance(visits, list)
        or len(visits) != 3
        or any(not isinstance(x, str) or not x.strip() for x in visits)
        or len(set(visits)) != 3
    ):
        raise ValueError("visits must be three distinct, nonempty labels")

    def counts(key):
        values = data.get(key)
        if (
            not isinstance(values, list)
            or len(values) != 3
            or any(type(x) is not int or not 0 <= x <= n for x in values)
        ):
            raise ValueError(f"{key} must contain three integers in [0, enrolled]")
        return values

    a, b, c = counts("marginal_success")
    ab, ac, bc = counts("pair_success_01_02_12")
    lower = max(0, ab + ac - a, ab + bc - b, ac + bc - c)
    upper = min(ab, ac, bc, n - a - b - c + ab + ac + bc)
    if lower > upper:
        raise ValueError("counts conflict: no nonnegative integer roster table")

    def witness(t):
        return {
            "000": n - a - b - c + ab + ac + bc - t,
            "001": c - ac - bc + t,
            "010": b - ab - bc + t,
            "011": bc - t,
            "100": a - ab - ac + t,
            "101": ac - t,
            "110": ab - t,
            "111": t,
        }

    return {
        "cohort_id": cohort,
        "visits": visits,
        "enrolled": n,
        "triple_success_count": {"lower_inclusive": lower, "upper_inclusive": upper},
        "count_identified": lower == upper,
        "endpoint_witnesses": {"lower": witness(lower), "upper": witness(upper)},
        "scope": "declared complete cohort; joint success at the three visits only",
    }


def _unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON field: {key}")
        obj[key] = value
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON summary for one enrolled cohort")
    args = parser.parse_args(argv)
    try:
        result = audit(json.loads(args.input.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
