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
Alternatively, pair_success_01_02_12_intervals provides three such objects
ordered AB, AC, BC, each bound to its own ordered pair of visits. These are
hard constraints on one roster, not uncertainty over counts from different
rosters or assumptions of statistical independence.
"""
import argparse
import json
from pathlib import Path


def _all_pair_bounds(n, m, pairs):
    # Index each pair opposite its missing visit: BC, AC, AB.
    low, high = map(tuple, zip(*reversed(pairs)))
    ms, ls, hs = sum(m), sum(low), sum(high)
    if any(low[i] > min(m[j] for j in range(3) if j != i)
           or high[i] < ms - m[i] - n for i in range(3)):
        raise ValueError("counts conflict: incompatible pair bounds and visit counts")

    # At fixed t, impose pair-only floors e_i=max(0,L_i−t). The remaining
    # upper bounds are u_i=U_i−t−e_i and visit capacities are
    # c_i=m_i−t−sum(e_j,j!=i). Nonnegative empty count requires at least
    # K=max(0,sum(m)−n−2t−sum(e)) residual pair-only memberships.
    # Reduce any feasible residual to sum K. Then feasibility is equivalent
    # to c_i,u_i>=0, K<=sum(u), K<=u_i+c_i, and
    # (|S|−1)K<=sum(c_i,i in S) for every nonempty subset S.
    # Expanding the maxima gives the static pair checks above and these
    # direct integer bounds: singletons require t>=L_j+L_k−m_i, pairs
    # require t>=L_i+m_i−n (missing i), and the full subset t>=sum(m)−2n.
    # K<=sum(u) contributes the final upper bound. No cohort-sized loop.
    lower = max(0, ms - 2*n, *(low[i] + m[i] - n for i in range(3)),
                *(ls - low[i] - m[i] for i in range(3)))
    upper = min(*m, *high, hs - ms + n)

    def overlaps_at(t):
        e = [max(0, x - t) for x in low]
        u = [high[i] - t - e[i] for i in range(3)]
        c = [m[i] - t - (sum(e) - e[i]) for i in range(3)]
        target = max(0, ms - n - 2*t - sum(e))
        x = [max(0, target - cap) for cap in c]
        remaining = target - sum(x)
        for i in range(3):
            fill = min(remaining, u[i] - x[i])
            x[i] += fill
            remaining -= fill
        return tuple(t + e[i] + x[i] for i in (2, 1, 0))

    return lower, upper, overlaps_at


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
    all_bounds_key = "pair_success_01_02_12_intervals"
    all_bounds_mode = all_bounds_key in data
    interval_mode = bool(interval_keys & data.keys())

    def read_interval(interval, expected_visits, name):
        if (
            type(interval) is not dict
            or interval.keys() != {"cohort_id", "visits", "same_complete_cohort",
                                   "lower_inclusive", "upper_inclusive"}
            or interval["cohort_id"] != cohort
            or interval["visits"] != expected_visits
            or interval["same_complete_cohort"] is not True
        ):
            raise ValueError(f"{name} must bind the same complete cohort and ordered endpoint visits")
        r, s = interval["lower_inclusive"], interval["upper_inclusive"]
        if type(r) is not int or type(s) is not int or not 0 <= r <= s <= n:
            raise ValueError(f"{name} must have ordered inclusive integer bounds in [0, enrolled]")
        return r, s

    if all_bounds_mode:
        if interval_mode or "pair_success_01_02_12" in data:
            raise ValueError("choose one pair evidence mode")
        intervals = data[all_bounds_key]
        if type(intervals) is not list or len(intervals) != 3:
            raise ValueError(f"{all_bounds_key} must contain three ordered interval objects")
        pairs = [read_interval(obj, [visits[i], visits[j]], f"pair {i}{j} interval")
                 for obj, (i, j) in zip(intervals, ((0, 1), (0, 2), (1, 2)))]
        lower, upper, overlaps_at = _all_pair_bounds(n, (a, b, c), pairs)
    elif interval_mode:
        if not interval_keys <= data.keys() or "pair_success_01_02_12" in data:
            raise ValueError("choose either all exact pairs or both bounded-AC fields")
        ab, bc = counts("pair_success_01_12", 2)
        interval = data["pair_success_02_interval"]
        r, s = read_interval(interval, [visits[0], visits[2]], "AC interval")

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

        def overlaps_at(t):
            # Construct a concrete feasible AC for this t, even when
            # neither supplied interval endpoint is itself feasible.
            return ab, t + max(outside_lo, r - t), bc
    else:
        ab, ac, bc = counts("pair_success_01_02_12")
        lower = max(0, ab + ac - a, ab + bc - b, ac + bc - c)
        upper = min(ab, ac, bc, n - a - b - c + ab + ac + bc)

        def overlaps_at(_):
            return ab, ac, bc

    if lower > upper:
        raise ValueError("counts conflict: no nonnegative integer roster table")

    def witness(t):
        ab, ac, bc = overlaps_at(t)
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
    if all_bounds_mode:
        result[all_bounds_key] = [dict(obj) for obj in intervals]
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
