#!/usr/bin/env python3
"""Sharp three-visit joint success counts from marginal and pair intersections.

The caller must establish that the declared counts refer to the same roster,
with a known binary success/failure at every visit. This is not an estimator
for unrelated CDFs, missing reads, or the state between observations.

Supply exact AB, AC, BC as pair_success_01_02_12, or supply exact AB, BC
as pair_success_01_12 and an independently certified inclusive AC range
as pair_success_02_interval. The latter object must declare cohort_id,
visits (the ordered first and last labels), same_complete_cohort=true,
lower_inclusive, and upper_inclusive. The tool checks these declared
bindings; it does not authenticate the source or establish certification.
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

    def counts(key, size=3):
        values = data.get(key)
        if (
            not isinstance(values, list)
            or len(values) != size
            or any(type(x) is not int or not 0 <= x <= n for x in values)
        ):
            size_word = {2: "two", 3: "three"}[size]
            raise ValueError(f"{key} must contain {size_word} integers in [0, enrolled]")
        return values

    a, b, c = counts("marginal_success")
    interval_keys = {"pair_success_01_12", "pair_success_02_interval"}
    interval_mode = bool(interval_keys & data.keys())
    if interval_mode:
        if not interval_keys <= data.keys() or "pair_success_01_02_12" in data:
            raise ValueError("choose either all exact pairs or both bounded-AC fields")
        ab, bc = counts("pair_success_01_12", 2)
        interval = data["pair_success_02_interval"]
        if (
            type(interval) is not dict
            or interval.keys() != {"cohort_id", "visits", "same_complete_cohort",
                                   "lower_inclusive", "upper_inclusive"}
            or interval["cohort_id"] != cohort
            or interval["visits"] != [visits[0], visits[2]]
            or interval["same_complete_cohort"] is not True
        ):
            raise ValueError("AC interval must bind the same complete cohort and ordered endpoint visits")
        r, s = interval["lower_inclusive"], interval["upper_inclusive"]
        if type(r) is not int or type(s) is not int or not 0 <= r <= s <= n:
            raise ValueError("AC interval must have ordered inclusive integer bounds in [0, enrolled]")

        # Condition on the middle visit bit B. Place A/C independently
        # within each of the two fixed-size strata, not across different
        # rosters. In B=1 the A/C overlap is the triple count t; in B=0 it
        # is y. Their sum is AC, so projecting the integer strip for
        # r <= t + y <= s gives the exact feasible t interval.
        if not (max(0, a + b - n) <= ab <= min(a, b)
                and max(0, b + c - n) <= bc <= min(b, c)):
            raise ValueError("counts conflict: incompatible adjacent pairs")
        outside_lo = max(0, a - ab + c - bc - (n - b))
        outside_hi = min(a - ab, c - bc)
        lower = max(0, ab + bc - b, r - outside_hi)
        upper = min(ab, bc, s - outside_lo)

        def ac_for(t):
            # Construct a concrete feasible AC for this t, even when
            # neither supplied interval endpoint is itself feasible.
            return t + max(outside_lo, r - t)
    else:
        ab, ac, bc = counts("pair_success_01_02_12")
        lower = max(0, ab + ac - a, ab + bc - b, ac + bc - c)
        upper = min(ab, ac, bc, n - a - b - c + ab + ac + bc)

        def ac_for(_):
            return ac

    if lower > upper:
        raise ValueError("counts conflict: no nonnegative integer roster table")

    def witness(t):
        ac = ac_for(t)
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

    result = {
        "cohort_id": cohort,
        "visits": visits,
        "enrolled": n,
        "triple_success_count": {"lower_inclusive": lower, "upper_inclusive": upper},
        "count_identified": lower == upper,
        "endpoint_witnesses": {"lower": witness(lower), "upper": witness(upper)},
        "scope": "declared complete cohort; joint success at the three visits only",
    }

    if interval_mode:
        result["pair_success_02_interval"] = dict(interval)
    return result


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
