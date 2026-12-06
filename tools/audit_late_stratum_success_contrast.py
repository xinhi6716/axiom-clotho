#!/usr/bin/env python3
"""Bound a fixed two-stratum late-success rate difference, A minus B.

The observation declares one preassigned, disjoint and exhaustive two-stratum
cohort and a locked late-read target. For each stratum, report its enrolled
count, observed successes and missing binary outcomes; the remainder must
be observed failures. An optional independently certified total success
interval must be inclusive, use the identical roster and outcome scope, and
come from a distinct evidence source. These declarations are checked for
internal consistency, not authenticated. The tool does not infer outcomes
that are physically undefined, continuous retention, or causal effects.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path


MAX_BYTES = 64_000
SCOPE = ("cohort_id", "strata_assignment_id", "programme_episode_scope_id",
         "visit_id", "threshold_rule_id", "measurement_semantics_id")


def _fields(obj, required):
    if type(obj) is not dict or set(obj) != set(required):
        raise ValueError("unexpected or missing receipt fields")


def _identity(value):
    if type(value) is not str or not value.strip() or len(value) > 160:
        raise ValueError("expected bounded nonempty evidence identity")
    return value


def _count(value, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError("count outside its exact integer support")
    return value


def _strip_receipt(receipt):
    _fields(receipt, (*SCOPE, "observation_source_id", "fixed_disjoint_exhaustive_strata",
                      "missing_outcomes_are_defined_binary", "strata"))
    for name in (*SCOPE, "observation_source_id"):
        _identity(receipt[name])
    if receipt["fixed_disjoint_exhaustive_strata"] is not True:
        raise ValueError("require frozen, disjoint, exhaustive strata")
    if receipt["missing_outcomes_are_defined_binary"] is not True:
        raise ValueError("missing outcomes must be defined and binary")
    strata = receipt["strata"]
    if type(strata) is not list or len(strata) != 2:
        raise ValueError("strata must have two entries in contrast order")
    for s in strata:
        _fields(s, ("stratum_id", "enrolled", "observed_success", "missing"))
        _identity(s["stratum_id"])
        n = s["enrolled"]
        if type(n) is not int or n <= 0:
            raise ValueError("enrolled count must be positive")
        a = _count(s["observed_success"], 0, n)
        _count(s["missing"], 0, n-a)
    if strata[0]["stratum_id"] == strata[1]["stratum_id"]:
        raise ValueError("stratum identities must be distinct")
    return strata


def audit(data):
    """Return sharp exact extrema, endpoint witnesses, and strict direction."""
    if type(data) is not dict or set(data) not in ({"observed"}, {"observed", "aggregate"}):
        raise ValueError("expected observed and optional aggregate receipts")
    obs = data["observed"]
    strata = _strip_receipt(obs)
    (na, a, p), (nb, b, q) = [
        tuple(s[key] for key in ("enrolled", "observed_success", "missing")) for s in strata
    ]
    lo, hi = 0, p+q
    result = {"scope": {key: obs[key] for key in SCOPE},
              "stratum_order": [s["stratum_id"] for s in strata],
              "enrolled": [na, nb], "aggregate_source_id": None}
    if "aggregate" in data:
        ag = data["aggregate"]
        _fields(ag, (*SCOPE, "source_id", "independently_certified",
                     "lower_inclusive", "upper_inclusive"))
        if any(_identity(ag[key]) != obs[key] for key in SCOPE):
            raise ValueError("aggregate scope must match the frozen outcome and cohort")
        source = _identity(ag["source_id"])
        if source == obs["observation_source_id"] or ag["independently_certified"] is not True:
            raise ValueError("aggregate must declare an independent evidence source")
        tlo = _count(ag["lower_inclusive"], 0, na+nb)
        thi = _count(ag["upper_inclusive"], tlo, na+nb)
        lo, hi = max(0, tlo-a-b), min(p+q, thi-a-b)
        if lo > hi:
            raise ValueError("counts conflict: no compatible total success")
        result["aggregate_source_id"] = source

    # With M additional successes fixed, A's additional successes range
    # from max(0,M-q) to min(p,M). The rate contrast increases in that
    # allocation. Its upper envelope peaks at M=p; its lower envelope
    # bottoms at M=q. Clip each turnover to the feasible total interval.
    upper_m = max(lo, min(hi, p))
    lower_m = max(lo, min(hi, q))

    def witness(m, x):
        y = m-x
        return (Fraction(a+x, na)-Fraction(b+y, nb),
                {"missing_success": [x, y], "total_success": a+b+m})

    lower, lower_witness = witness(lower_m, max(0, lower_m-q))
    upper, upper_witness = witness(upper_m, min(p, upper_m))
    result.update(
        feasible_total_success=[a+b+lo, a+b+hi],
        contrast_bounds={"lower_inclusive": str(lower), "upper_inclusive": str(upper)},
        direction="A_GREATER" if lower > 0 else "B_GREATER" if upper < 0 else None,
        endpoint_witnesses={"lower": lower_witness, "upper": upper_witness},
    )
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
    parser.add_argument("input", type=Path, help="JSON evidence receipts")
    args = parser.parse_args(argv)
    try:
        with args.input.open("rb") as handle:
            raw = handle.read(MAX_BYTES+1)
        if len(raw) > MAX_BYTES:
            raise ValueError("input exceeds receipt byte limit")
        report = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields))
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
