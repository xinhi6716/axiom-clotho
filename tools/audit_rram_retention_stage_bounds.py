"""Exact missing-disposition bounds for first observed threshold failure."""
import argparse
import json
from math import lcm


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Use a fixed attempted roster. Later counts apply only to documented ramp survivors. "
        "Intervals are partial identification bounds, not confidence intervals or evidence about latent crossing."
    ))
    for option in ("attempted", "ramp-failures", "ramp-unknown", "later-failures", "later-unknown"):
        parser.add_argument(f"--{option}", type=int, required=True)
    parser.add_argument("--later-failures-with-unknown-ramp", type=int, default=0,
                        help="subset of ramp unknowns with a documented later failure, without known first stage")
    parser.add_argument("--later-clear-with-unknown-ramp", type=int, default=0,
                        help=("disjoint subset of ramp unknowns with a resolved clear later-stage disposition; "
                              "a clear later disposition does not establish ramp survival"))
    parser.add_argument("--verified-ramp-survivors", type=int,
                        help="independently verified total ramp survivors in the same attempted cohort (including documented survivors)")
    parser.add_argument("--verified-final-failures", type=int,
                        help="independently verified any-stage failure total in the same attempted cohort")
    args = parser.parse_args()
    try:
        report = identified_bounds(**vars(args))
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
