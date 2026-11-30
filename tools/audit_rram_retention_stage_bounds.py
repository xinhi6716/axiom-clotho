"""Exact missing-disposition bounds for first observed threshold failure."""
import argparse
from collections.abc import Mapping
import json
from math import lcm
import sys


def identified_bounds(attempted, ramp_failures, ramp_unknown, later_failures, later_unknown,
                      later_failures_with_unknown_ramp=0, later_clear_with_unknown_ramp=0,
                      *, verified_ramp_survivors=None, verified_final_failures=None):
    """Return sharp rational interval endpoints over admissible stage completions.

    An optional verified survivor total constrains the same attempted cohort
    without attributing survival to individual unknown-ramp records. An optional
    verified any-stage failure total conditions the same cohort jointly.
    """
    counts = (attempted, ramp_failures, ramp_unknown, later_failures, later_unknown,
              later_failures_with_unknown_ramp, later_clear_with_unknown_ramp)
    if any(type(value) is not int or value < 0 for value in counts) or not attempted:
        raise ValueError("counts must be nonnegative integers and attempted must be positive")
    survivors = attempted - ramp_failures - ramp_unknown
    if survivors < 0:
        raise ValueError("ramp failures and unknowns exceed the attempted cohort")
    if later_failures + later_unknown > survivors:
        raise ValueError("later failures and unknowns exceed documented ramp survivors")

    if later_failures_with_unknown_ramp + later_clear_with_unknown_ramp > ramp_unknown:
        raise ValueError("later failures and clear dispositions with unknown ramp exceed unknown ramp dispositions")

    def interval(lo, hi, denominator):
        return {"lower_numerator": lo, "upper_numerator": hi, "denominator": denominator}

    conditional = None
    if survivors:
        # Lower witnessed by assigning later-observed failures with unknown
        # ramp to ramp failures, and other ramp unknowns to nonfailing survivors.
        # Including one such failure as a survivor adds one to numerator and
        # denominator, which cannot lower a probability. For the upper bound,
        # assign every ramp unknown not known later-clear and every later
        # unknown to survival then failure. Exclude the known later-clear
        # units from the survivor cohort by assigning them to ramp failure.
        min_risk_survivors = survivors + ramp_unknown - later_failures_with_unknown_ramp
        max_risk_survivors = survivors + ramp_unknown - later_clear_with_unknown_ramp
        denominator = lcm(min_risk_survivors, max_risk_survivors)
        conditional = interval(
            later_failures * (denominator // min_risk_survivors),
            (later_failures + later_unknown + ramp_unknown - later_clear_with_unknown_ramp)
            * (denominator // max_risk_survivors),
            denominator,
        )
    report = {
        "schema": "clotho.rram_retention_stage_bounds.v1",
        "estimand": "first observed threshold failure across disjoint stages",
        "attempted": attempted,
        "ramp_failures": ramp_failures,
        "ramp_unknown": ramp_unknown,
        "documented_ramp_survivors": survivors,
        "later_failures_among_documented_ramp_survivors": later_failures,
        "later_unknown_among_documented_ramp_survivors": later_unknown,
        "attempted_cohort_bounds": interval(
            ramp_failures + later_failures + later_failures_with_unknown_ramp,
            ramp_failures + later_failures + later_unknown + ramp_unknown,
            attempted,
        ),
        "conditional_on_actual_ramp_survival_bounds": conditional,
        "conditional_status": ("defined_with_documented_ramp_survivors" if survivors
                               else "nonempty_survivor_cohort_not_established"),
    }
    if later_failures_with_unknown_ramp:
        report["later_failures_with_unknown_ramp"] = later_failures_with_unknown_ramp
    if later_clear_with_unknown_ramp:
        report["later_clear_with_unknown_ramp"] = later_clear_with_unknown_ramp
    if survivors and (later_failures_with_unknown_ramp or later_clear_with_unknown_ramp):
        report["conditional_bound_extremizing_survivor_counts"] = {
            "at_lower_bound_witness": min_risk_survivors,
            "at_upper_bound_witness": max_risk_survivors,
        }
    if verified_ramp_survivors is not None:
        if (type(verified_ramp_survivors) is not int
                or not survivors <= verified_ramp_survivors <= survivors + ramp_unknown):
            raise ValueError("verified ramp survivor total conflicts with documented ramp outcomes")
        new_survivors = verified_ramp_survivors - survivors
        # Assign the subset slots to nonfailures whenever possible to minimize
        # later failures, and to anything but the later-clear subset to maximize.
        # Both endpoints can be attained without assigning any individual ID.
        new_late_min = max(0, new_survivors - (ramp_unknown - later_failures_with_unknown_ramp))
        new_late_max = min(new_survivors, ramp_unknown - later_clear_with_unknown_ramp)
        late_min = later_failures + new_late_min
        late_max = later_failures + later_unknown + new_late_max
        actual_ramp_failures = ramp_failures + ramp_unknown - new_survivors
        report["verified_ramp_survivors"] = verified_ramp_survivors
        report["attempted_cohort_bounds"] = interval(
            actual_ramp_failures + late_min, actual_ramp_failures + late_max, attempted)
        report["conditional_on_actual_ramp_survival_bounds"] = (
            interval(late_min, late_max, verified_ramp_survivors) if verified_ramp_survivors else None)
        report["conditional_status"] = ("defined_with_verified_ramp_survivors" if verified_ramp_survivors
                                        else "verified_empty_survivor_cohort")
        if verified_ramp_survivors and (later_failures_with_unknown_ramp or later_clear_with_unknown_ramp):
            report["conditional_bound_extremizing_survivor_counts"] = {
                "at_lower_bound_witness": verified_ramp_survivors,
                "at_upper_bound_witness": verified_ramp_survivors,
            }
    if verified_final_failures is not None:
        f = verified_final_failures
        if type(f) is not int:
            raise ValueError("verified final failure total must be an integer")
        baseline = ramp_failures + later_failures
        if not baseline + later_failures_with_unknown_ramp <= f <= baseline + later_unknown + ramp_unknown:
            raise ValueError("verified final failure total conflicts with documented outcomes")

        # With k newly resolved survivors, the attainable final failure
        # totals are an unbroken integer interval. Its lower endpoint is
        # baseline + max(U-k, observed-failed); its upper endpoint is
        # baseline + later-unknown + U - max(0,k-(U-observed-clear)).
        k_min = max(0, baseline + ramp_unknown - f)
        k_max = min(ramp_unknown, baseline + later_unknown + 2*ramp_unknown
                    - later_clear_with_unknown_ramp - f)
        if verified_ramp_survivors is not None:
            k = verified_ramp_survivors - survivors
            k_min, k_max = max(k_min, k), min(k_max, k)
        if k_min > k_max:
            raise ValueError("verified final failure total conflicts with verified ramp survivors")
        s_lo, s_hi = survivors + k_min, survivors + k_max
        report["verified_final_failures"] = f
        report["compatible_ramp_survivors"] = {"minimum": s_lo, "maximum": s_hi}
        report["attempted_cohort_bounds"] = interval(f, f, attempted)
        report.pop("conditional_bound_extremizing_survivor_counts", None)
        report["conditional_on_actual_ramp_survival_bounds"] = None
        if s_hi:
            s_first = max(1, s_lo)
            # Conditional risk is 1 - (N-F)/S, nondecreasing for S>0.
            denominator = lcm(s_first, s_hi)
            report["conditional_on_actual_ramp_survival_bounds"] = interval(
                (f - attempted + s_first) * (denominator // s_first),
                (f - attempted + s_hi) * (denominator // s_hi),
                denominator,
            )
            report["conditional_status"] = ("defined_with_verified_final_failures" if s_lo
                                            else "defined_only_in_nonempty_survivor_completions")
            report["conditional_bound_extremizing_survivor_counts"] = {
                "at_lower_bound_witness": s_first, "at_upper_bound_witness": s_hi}
        else:
            report["conditional_status"] = "verified_empty_survivor_cohort"
    return report


_REQUIRED_COUNTS = ("attempted", "ramp_failures", "ramp_unknown", "later_failures", "later_unknown")
_OPTIONAL_COUNTS = ("later_failures_with_unknown_ramp", "later_clear_with_unknown_ramp",
                    "verified_ramp_survivors", "verified_final_failures")


def paired_identified_bounds(*, variant, comparator, verified_pooled_final_failures):
    """Bound signed cumulative observed failure risk on two fixed disjoint rosters.

    Each arm uses the counts in `identified_bounds`. Their attempted rosters
    must be disjoint and exhaustive for the independently verified pooled
    failure total, with the same threshold, endpoint window and disposition
    rules. Count inputs alone cannot verify these design requirements. The
    bounds do not assume common risk, equal roster sizes, missing-at-random
    dispositions, or matched device pairs. This is a descriptive contrast,
    not a causal effect or confidence interval.
    """
    if type(verified_pooled_final_failures) is not int or verified_pooled_final_failures < 0:
        raise ValueError("verified pooled final failure total must be a nonnegative integer")

    def arm_range(arm, label):
        if (not isinstance(arm, Mapping) or not all(k in arm for k in _REQUIRED_COUNTS)
                or any(k not in (*_REQUIRED_COUNTS, *_OPTIONAL_COUNTS) for k in arm)):
            raise ValueError(f"{label} must provide one complete set of arm stage counts")
        try:
            b = identified_bounds(**arm)["attempted_cohort_bounds"]
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        return b["lower_numerator"], b["upper_numerator"], b["denominator"]

    v_lo, v_hi, nv = arm_range(variant, "variant")
    c_lo, c_hi, nc = arm_range(comparator, "comparator")
    f = verified_pooled_final_failures
    # Each arm's attainable integer cumulative counts form a contiguous
    # interval. With a fixed survivor count, later failures are the sum of
    # the contiguous new-survivor and documented-survivor counts; without
    # a fixed survivor count each eligible unresolved record may independently
    # contribute zero or one cumulative failure. A verified arm count is a point.
    lo, hi = max(v_lo, f - c_hi), min(v_hi, f - c_lo)
    if lo > hi:
        raise ValueError("verified pooled final failure total conflicts with the two arm rosters")
    denominator = lcm(nv, nc)
    wv, wc = denominator // nv, denominator // nc

    def witness(v):
        return {"variant_final_failures": v, "comparator_final_failures": f - v}

    # The signed risk difference increases with the count allocated to the
    # variant, since that count simultaneously decreases the comparator count.
    return {
        "schema": "clotho.rram_retention_pooled_final_risk_difference.v1",
        "estimand": "variant minus comparator cumulative observed threshold failure risk",
        "variant_attempted": nv,
        "comparator_attempted": nc,
        "verified_pooled_final_failures": f,
        "risk_difference_bounds": {
            "lower_numerator": lo * wv - (f - lo) * wc,
            "upper_numerator": hi * wv - (f - hi) * wc,
            "denominator": denominator,
        },
        "allocation_witnesses": {"at_lower_bound": witness(lo), "at_upper_bound": witness(hi)},
    }


def pooled_survivor_conditional_bounds(*, variant, comparator, verified_pooled_ramp_survivors):
    """Sharp signed later observed risk conditional on actual ramp survival.

    Requires independent arm final-failure counts and a pooled ramp-survivor
    count on disjoint exhaustive attempted rosters under equal disposition,
    endpoint-window and threshold definitions. Counts do not verify that design.
    Arms need not have equal roster sizes or common risk. No matching, causal
    effect, statistical confidence or latent failure time is inferred.
    """
    if type(verified_pooled_ramp_survivors) is not int or verified_pooled_ramp_survivors < 0:
        raise ValueError("verified pooled ramp survivor total must be a nonnegative integer")

    def arm_support(arm, label):
        if (not isinstance(arm, Mapping) or not all(k in arm for k in _REQUIRED_COUNTS)
                or any(k not in (*_REQUIRED_COUNTS, *_OPTIONAL_COUNTS) for k in arm)
                or type(arm.get("verified_final_failures")) is not int):
            raise ValueError(f"{label} must provide stage counts and a verified final failure total")
        try:
            support = identified_bounds(**arm)["compatible_ramp_survivors"]
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        return (support["minimum"], support["maximum"], arm["attempted"],
                arm["verified_final_failures"])

    v_min, v_max, nv, fv = arm_support(variant, "variant")
    c_min, c_max, nc, fc = arm_support(comparator, "comparator")
    s = verified_pooled_ramp_survivors
    lo, hi = max(v_min, s - c_max), min(v_max, s - c_min)
    if lo > hi:
        raise ValueError("verified pooled ramp survivor total conflicts with the two arm rosters")

    # The number of survivors compatible with each arm's fixed final total
    # is a contiguous integer interval. The pooled total induces a unique
    # complement for every possible variant allocation.
    undefined = [arm for arm, empty in (
        ("variant", lo == 0), ("comparator", hi == s)) if empty]
    first, last = max(1, lo), min(s - 1, hi)

    def witness(v):
        c = s - v
        return {
            "variant_survivors": v,
            "comparator_survivors": c,
            "variant_later_failures": fv - nv + v,
            "comparator_later_failures": fc - nc + c,
        }

    report = {
        "schema": "clotho.rram_retention_pooled_survivor_conditional_risk_difference.v1",
        "estimand": "variant minus comparator later observed failure risk conditional on actual ramp survival",
        "verified_pooled_ramp_survivors": s,
        "variant_attempted": nv,
        "comparator_attempted": nc,
        "variant_verified_final_failures": fv,
        "comparator_verified_final_failures": fc,
        "compatible_variant_survivors": {"minimum": lo, "maximum": hi},
        "possibly_empty_survivor_arms": undefined,
        "risk_difference_bounds": None,
        "allocation_witnesses": None,
    }
    if first > last:
        report["conditional_status"] = "undefined_in_all_completions"
        return report

    # Late risk is 1 - (N-F)/S. If variant S increases, its risk
    # cannot fall and the comparator risk cannot rise. The two extreme
    # allocations with positive denominators therefore attain the bounds.
    denominator = lcm(first, s-first, last, s-last)

    def contrast(v):
        return (nc - fc) * (denominator // (s-v)) - (nv - fv) * (denominator // v)

    report.update(
        conditional_status=("defined_only_when_both_arms_have_survivors" if undefined
                            else "defined_in_all_completions"),
        risk_difference_bounds={"lower_numerator": contrast(first),
                                "upper_numerator": contrast(last), "denominator": denominator},
        allocation_witnesses={"at_lower_bound": witness(first), "at_upper_bound": witness(last)},
    )
    return report


def _add_arm_arguments(parser, arm=""):
    flag_prefix = f"{arm}-" if arm else ""
    optional = {
        "later_failures_with_unknown_ramp": (
            0, "subset of ramp unknowns with a documented later failure, without known first stage"),
        "later_clear_with_unknown_ramp": (
            0, "disjoint subset with resolved clear later disposition; not proof of ramp survival"),
        "verified_ramp_survivors": (
            None, "independently verified ramp survivors in the same attempted roster"),
        "verified_final_failures": (
            None, "independently verified any-stage failures in the same attempted roster"),
    }
    for field in _REQUIRED_COUNTS:
        parser.add_argument(f"--{flag_prefix}{field.replace('_', '-')}", type=int, required=True)
    for field, (default, help_text) in optional.items():
        parser.add_argument(f"--{flag_prefix}{field.replace('_', '-')}", type=int,
                            default=default, help=help_text)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    mode = argv[0] if argv and argv[0] in {"paired", "conditional"} else None
    if mode == "conditional":
        parser = argparse.ArgumentParser(
            prog=f"{sys.argv[0]} conditional",
            description="Exact signed late risk contrast under a verified pooled ramp-survivor count.",
            epilog="Each arm also requires its own verified final failure total. "
                   "Use fixed disjoint rosters and common threshold, window, and rules.",
        )
        _add_arm_arguments(parser, "variant")
        _add_arm_arguments(parser, "comparator")
        parser.add_argument("--verified-pooled-ramp-survivors", required=True, type=int)
    elif mode == "paired":
        parser = argparse.ArgumentParser(
            prog=f"{sys.argv[0]} paired",
            description="Exact signed cumulative risk difference from verified pooled failures.",
            epilog="Use disjoint fixed attempted rosters and the same threshold, window, and disposition rules.",
        )
        _add_arm_arguments(parser, "variant")
        _add_arm_arguments(parser, "comparator")
        parser.add_argument("--verified-pooled-final-failures", type=int, required=True)
    else:
        parser = argparse.ArgumentParser(description=__doc__, epilog=(
            "Use a fixed attempted roster. Later counts apply only to documented ramp survivors. "
            "Intervals are partial identification bounds, not confidence intervals or evidence about latent crossing. "
            "Use 'paired --help' for cumulative risk or 'conditional --help' for late risk on two rosters."
        ))
        _add_arm_arguments(parser)
    args = vars(parser.parse_args(argv[1:] if mode else argv))
    try:
        if mode:
            arms = {arm: {field: args[f"{arm}_{field}"]
                          for field in (*_REQUIRED_COUNTS, *_OPTIONAL_COUNTS)}
                    for arm in ("variant", "comparator")}
            if mode == "conditional":
                report = pooled_survivor_conditional_bounds(
                    **arms, verified_pooled_ramp_survivors=args["verified_pooled_ramp_survivors"])
            else:
                report = paired_identified_bounds(
                    **arms, verified_pooled_final_failures=args["verified_pooled_final_failures"])
        else:
            report = identified_bounds(**args)
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
