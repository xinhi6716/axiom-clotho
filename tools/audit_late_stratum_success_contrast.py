#!/usr/bin/env python3
"""Bound a fixed two-stratum late-success rate difference, A minus B.

The observation declares one preassigned, disjoint and exhaustive two-stratum
cohort and a locked late-read target. For each stratum, report its enrolled
count, observed successes and missing binary outcomes; the remainder must
be observed failures. An optional independently certified total success
interval must be inclusive, use the identical roster and outcome scope, and
come from a distinct evidence source. These declarations are checked for
internal consistency, not authenticated. As an alternative, paired counters
may certify an A subtotal and combined total with signed report-minus-truth
errors. An optional separately qualified bound on their error difference
constrains B, without replacing either individual bound. A complementary
subtotal from separately declared evidence can additionally constrain B on
the same frozen roster. Jointly incompatible hard bounds are rejected.
Optional evidence sensitivity drops a specified constraint at a time, or
drops the paired source and all constraints derived from its readings.
Direction surviving a removal does not validate that evidence. Optionally
enumerate inclusion-minimal groups that preserve a strict full-evidence
direction, always retaining the observed hard counts. A differential uses
both paired readings and cannot stand on its own. The separately qualified
one-group fault model reports the union extrema over all allowed omissions
and does not replace the baseline, rescue incompatible baseline evidence,
or imply probabilistic confidence. The extrema are not a dense support. The tool does not infer outcomes
that are physically undefined, continuous retention, or causal effects.
"""

import argparse
from fractions import Fraction
from itertools import combinations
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


def _counter(entry, n):
    _fields(entry, ("reported", "error_lower", "error_upper"))
    report = _count(entry["reported"], 0, n)
    lower = _count(entry["error_lower"], -n, n)
    upper = _count(entry["error_upper"], lower, n)
    return report, report-upper, report-lower


def _paired_bounds(pair, obs, strata, data):
    required = (*SCOPE, "source_id", "independently_certified", "subtotal_stratum_id",
                "a_subtotal", "combined_total")
    if type(pair) is not dict:
        raise ValueError("expected paired counter object")
    _fields(pair, (*required, "differential_error") if "differential_error" in pair else required)
    if any(_identity(pair[key]) != obs[key] for key in SCOPE):
        raise ValueError("paired counters must match the frozen outcome and cohort")
    source = _identity(pair["source_id"])
    if source == obs["observation_source_id"] or pair["independently_certified"] is not True:
        raise ValueError("paired counters must declare evidence independent of observation")
    if _identity(pair["subtotal_stratum_id"]) != strata[0]["stratum_id"]:
        raise ValueError("subtotal must correspond to the first frozen stratum")

    (na, nb) = (s["enrolled"] for s in strata)
    ra, al, ah = _counter(pair["a_subtotal"], na)
    rt, tl, th = _counter(pair["combined_total"], na+nb)
    a, b = (s["observed_success"] for s in strata)
    qualification = None
    b_intervals = {}
    if "differential_error" in pair:
        diff = pair["differential_error"]
        _fields(diff, ("qualification_id", "error_lower", "error_upper"))
        qualification = _identity(diff["qualification_id"])
        if qualification in (source, obs["observation_source_id"]):
            raise ValueError("differential bound requires distinct qualification evidence")
        cap = 2*na+nb
        dl = _count(diff["error_lower"], -cap, cap)
        dh = _count(diff["error_upper"], dl, cap)
        # (R_T - (A+B)) - (R_A - A) = R_T - R_A - B.
        b_intervals["differential_error"] = (rt-ra-dh, rt-ra-dl)

    complementary_source = {}
    if "complementary_subtotal" in data:
        extra = data["complementary_subtotal"]
        _fields(extra, (*SCOPE, "source_id", "independently_certified", "subtotal_stratum_id",
                        "b_subtotal"))
        if any(_identity(extra[key]) != obs[key] for key in SCOPE):
            raise ValueError("complementary subtotal must match the frozen outcome and cohort")
        if _identity(extra["subtotal_stratum_id"]) != strata[1]["stratum_id"]:
            raise ValueError("complementary subtotal must match the second frozen stratum")
        extra_source = _identity(extra["source_id"])
        if (extra["independently_certified"] is not True
                or extra_source in (obs["observation_source_id"], source, qualification)):
            raise ValueError("complementary subtotal must declare separate certified evidence")
        _, extra_lo, extra_hi = _counter(extra["b_subtotal"], nb)
        b_intervals["complementary_subtotal"] = (extra_lo, extra_hi)
        complementary_source["complementary_subtotal_source_id"] = extra_source

    def solve(omit=()):
        a_lo, a_hi = a, a+strata[0]["missing"]
        b_lo, b_hi = b, b+strata[1]["missing"]
        t_lo, t_hi = (0, na+nb) if "combined_total" in omit else (tl, th)
        if "a_subtotal" not in omit:
            a_lo, a_hi = max(a_lo, al), min(a_hi, ah)
        for name, (left, right) in b_intervals.items():
            if name not in omit:
                b_lo, b_hi = max(b_lo, left), min(b_hi, right)
        return _paired_support(na, nb, a, b, a_lo, a_hi, b_lo, b_hi, t_lo, t_hi)

    result = solve()
    result.update(paired_counter_source_id=source, differential_qualification_id=qualification,
                  **complementary_source)
    if data.get("report_evidence_sensitivity"):
        names = ("a_subtotal", "combined_total", *b_intervals)
        deletions = {name: (name,) for name in names}
        deletions["paired_source"] = tuple(name for name in names
                                          if name != "complementary_subtotal")
        arms = {}
        for name, omit in deletions.items():
            other = solve(omit)
            arms[name] = {k: other[k] for k in ("contrast_bounds", "direction",
                                               "endpoint_witnesses")}
            arms[name].update(
                same_direction=other["direction"] == result["direction"],
                same_contrast_bounds=other["contrast_bounds"] == result["contrast_bounds"])
        result["evidence_sensitivity"] = arms
    groups = {"paired_source": ("a_subtotal", "combined_total")}
    if "differential_error" in b_intervals:
        groups["differential_qualification"] = ("differential_error",)
    if "complementary_subtotal" in b_intervals:
        groups["complementary_source"] = ("complementary_subtotal",)
    if data.get("report_minimal_evidence"):
        minimal = []
        if result["direction"] is not None:
            # Small fixed lattice (at most six admissible subsets). A set
            # of available evidence can supply the differential only with
            # both original reports; trust no inferred replacement.
            for n in range(len(groups)+1):
                for chosen in combinations(groups, n):
                    if ("differential_qualification" in chosen
                            and "paired_source" not in chosen):
                        continue
                    if any(set(record["groups"]).issubset(chosen) for record in minimal):
                        continue
                    dropped = tuple(bound for group, group_bounds in groups.items()
                                    if group not in chosen for bound in group_bounds)
                    trial = solve(dropped)
                    if trial["direction"] == result["direction"]:
                        minimal.append(dict(groups=list(chosen),
                                            **{k: trial[k] for k in ("contrast_bounds",
                                                                   "direction",
                                                                   "endpoint_witnesses")}))
        result["minimal_direction_evidence"] = minimal
    if "source_fault_model" in data:
        model = data["source_fault_model"]
        _fields(model, (*SCOPE, "qualification_id", "may_fail", "max_failed_groups"))
        if any(_identity(model[key]) != obs[key] for key in SCOPE):
            raise ValueError("source fault model must match the frozen outcome and cohort")
        fault_id = _identity(model["qualification_id"])
        if fault_id in (obs["observation_source_id"], source, qualification,
                        complementary_source.get("complementary_subtotal_source_id")):
            raise ValueError("source fault model requires separate qualification evidence")
        _count(model["max_failed_groups"], 1, 1)
        may_fail = model["may_fail"]
        if (type(may_fail) is not list or not 1 <= len(may_fail) <= len(groups)
                or any(type(g) is not str or g not in groups for g in may_fail)
                or len(set(may_fail)) != len(may_fail)):
            raise ValueError("source fault model needs unique, available source groups")
        branches = []
        for name in (None, *(g for g in groups if g in may_fail)):
            dropped = () if name is None else groups[name]
            if name == "paired_source":
                # Even a still-available qualification cannot constrain a
                # difference when the readings it refers to were withdrawn.
                dropped += groups.get("differential_qualification", ())
            branch = result if name is None else solve(dropped)
            branches.append(dict(omitted_group=name,
                                 **{k: branch[k] for k in ("contrast_bounds", "direction",
                                                           "endpoint_witnesses")}))
        extrema, witnesses = {}, {}
        for side, pick in (("lower", min), ("upper", max)):
            edge = side+"_inclusive"
            selected = pick(branches, key=lambda branch: Fraction(branch["contrast_bounds"][edge]))
            extrema[edge] = selected["contrast_bounds"][edge]
            witnesses[side] = dict(omitted_group=selected["omitted_group"],
                                   **selected["endpoint_witnesses"][side])
        lower, upper = (Fraction(extrema[k]) for k in ("lower_inclusive", "upper_inclusive"))
        result["source_fault_sensitivity"] = dict(
            qualification_id=fault_id, max_failed_groups=1, contrast_bounds=extrema,
            direction="A_GREATER" if lower > 0 else "B_GREATER" if upper < 0 else None,
            endpoint_witnesses=witnesses, branches=branches)
    return result


def _paired_support(na, nb, a, b, al, ah, bl, bh, tl, th):
    if al > ah or bl > bh or max(tl, al+bl) > min(th, ah+bh):
        raise ValueError("counts conflict: no compatible paired counters")
    at_min, at_max = max(al, tl-bh), min(ah, th-bl)
    bt_min, bt_max = max(bl, tl-ah), min(bh, th-al)
    # Increasing B cannot increase the largest feasible A (and decreasing B
    # cannot decrease the smallest feasible A). So each extremum occurs at
    # a B projection endpoint, with its feasible extreme A.
    low_pair = max(al, tl-bt_max), bt_max
    high_pair = min(ah, th-bt_min), bt_min

    def witness(point):
        x, y = point
        return (Fraction(x, na)-Fraction(y, nb),
                {"missing_success": [x-a, y-b], "total_success": x+y})

    lower, lw = witness(low_pair)
    upper, uw = witness(high_pair)
    return dict(feasible_total_success=[max(tl, al+bl), min(th, ah+bh)],
                feasible_stratum_success=[[at_min, at_max], [bt_min, bt_max]],
                contrast_bounds={"lower_inclusive": str(lower), "upper_inclusive": str(upper)},
                direction="A_GREATER" if lower > 0 else "B_GREATER" if upper < 0 else None,
                endpoint_witnesses={"lower": lw, "upper": uw})


def audit(data):
    """Return sharp exact extrema, endpoint witnesses, and strict direction."""
    keys = set(data) if type(data) is dict else set()
    flags = {"report_evidence_sensitivity": "evidence sensitivity",
             "report_minimal_evidence": "minimal evidence"}
    for key, label in flags.items():
        if key in keys:
            if "paired_counters" not in keys or type(data[key]) is not bool:
                raise ValueError(f"{label} must be a boolean used with paired counters")
            keys.remove(key)
    if "source_fault_model" in keys:
        if "paired_counters" not in keys:
            raise ValueError("source fault model requires paired counters")
        keys.remove("source_fault_model")
    if keys not in ({"observed"}, {"observed", "aggregate"},
                                                          {"observed", "paired_counters"},
                                                          {"observed", "paired_counters",
                                                           "complementary_subtotal"}):
        raise ValueError("expected observed, optional aggregate or paired counters, and complementary only with paired counters")
    obs = data["observed"]
    strata = _strip_receipt(obs)
    (na, a, p), (nb, b, q) = [
        tuple(s[key] for key in ("enrolled", "observed_success", "missing")) for s in strata
    ]
    lo, hi = 0, p+q
    result = {"scope": {key: obs[key] for key in SCOPE},
              "stratum_order": [s["stratum_id"] for s in strata],
              "enrolled": [na, nb], "aggregate_source_id": None}
    if "paired_counters" in data:
        result.update(_paired_bounds(data["paired_counters"], obs, strata, data))
        return result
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
