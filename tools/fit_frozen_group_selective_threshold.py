#!/usr/bin/env python3
"""Select a score threshold using only pinned, frozen calibration groups.

Every device in the calibration roster contributes to coverage. Accept all
scores >= a proposed threshold, including ties; unknown accepted outcomes count
as errors for the conservative risk constraint. This is an empirical
calibration policy, not an out-of-sample or statistical confidence guarantee.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, items, match, pinned, query_number

MAX_DEVICES = 2048
MAX_THRESHOLDS = 128


def fields(value, expected, name):
    if type(value) is not dict or value.keys() != expected:
        raise ValueError(f"invalid {name} fields")


def probability(value):
    number = query_number(value)
    if not 0 <= number <= 1:
        raise ValueError("threshold, coverage, risk, and confidence must lie in [0, 1]")
    return number


def identity(value):
    if not match(value, IDENT):
        raise ValueError("invalid frozen identifier")
    return value


def read_plan(plan):
    fields(plan, {"thresholds", "min_overall_coverage", "min_stratum_coverage",
                  "max_worst_group_error", "calibration", "held_device_ids"}, "plan")
    thresholds = list(map(probability, items(plan["thresholds"], 1, MAX_THRESHOLDS)))
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("duplicate candidate threshold")
    held = list(map(identity, items(plan["held_device_ids"], 0, MAX_DEVICES)))
    held_set = set(held)
    if len(held_set) != len(held):
        raise ValueError("duplicate held device")
    roster = {}
    for row in items(plan["calibration"], 1, MAX_DEVICES):
        fields(row, {"device_id", "group", "stratum"}, "calibration roster row")
        device, group, stratum = (identity(row[k]) for k in ("device_id", "group", "stratum"))
        if device in roster or device in held_set:
            raise ValueError("duplicate calibration device or overlap with held devices")
        roster[device] = group, stratum
    limits = plan["min_stratum_coverage"]
    fields(limits, {s for _, s in roster.values()}, "stratum coverage")
    return (roster, held_set, thresholds, probability(plan["min_overall_coverage"]),
            {s: probability(v) for s, v in limits.items()},
            probability(plan["max_worst_group_error"]))


def read_evidence(evidence, roster, held):
    fields(evidence, {"rows"}, "evidence")
    observations = {}
    for row in items(evidence["rows"], 0, MAX_DEVICES):
        fields(row, {"device_id", "confidence", "incorrect"}, "evidence row")
        device = identity(row["device_id"])
        if device in held or device not in roster or device in observations:
            raise ValueError("held, extra, or duplicate evidence device")
        wrong = row["incorrect"]
        if wrong is not None and type(wrong) is not bool:
            raise ValueError("incorrect must be a JSON boolean or null")
        observations[device] = probability(row["confidence"]), wrong
    if roster.keys() != observations.keys():
        raise ValueError("evidence does not cover the exact calibration roster")
    return observations


def fit(plan, evidence):
    roster, held, thresholds, overall_min, stratum_min, risk_max = read_plan(plan)
    observations = read_evidence(evidence, roster, held)
    groups = Counter(g for g, _ in roster.values())
    strata = Counter(s for _, s in roster.values())
    reports, choice, best = [], None, None
    for threshold in sorted(thresholds):
        by_stratum, by_group, errors, unknown = Counter(), Counter(), Counter(), Counter()
        for device, (score, wrong) in observations.items():
            if score >= threshold:
                group, stratum = roster[device]
                by_stratum[stratum] += 1
                by_group[group] += 1
                if wrong is True:
                    errors[group] += 1
                elif wrong is None:
                    unknown[group] += 1
        accepted = by_group.total()
        overall = Fraction(accepted, len(roster))
        stratum_cov = {s: Fraction(by_stratum[s], strata[s]) for s in sorted(strata)}
        group_upper = {g: Fraction(errors[g] + unknown[g], by_group[g])
                       for g in sorted(groups) if by_group[g]}
        defined = len(group_upper) == len(groups)
        worst_upper = max(group_upper.values()) if defined else None
        mean_upper = sum(group_upper.values()) / len(groups) if defined else None
        failures = []
        if overall < overall_min:
            failures.append("OVERALL_COVERAGE")
        if any(stratum_cov[s] < stratum_min[s] for s in strata):
            failures.append("STRATUM_COVERAGE")
        if not defined:
            failures.append("GROUP_WITH_NO_ACCEPTED_DEVICE")
        elif worst_upper > risk_max:
            failures.append("WORST_GROUP_ERROR")
        report = {
            "threshold": str(threshold), "accepted": accepted, "overall_coverage": str(overall),
            "worst_group_upper_error": None if worst_upper is None else str(worst_upper),
            "mean_group_upper_error": None if mean_upper is None else str(mean_upper),
            "failures": failures,
            "strata": [{"stratum": s, "accepted": by_stratum[s], "planned": strata[s],
                         "coverage": str(cov)} for s, cov in stratum_cov.items()],
        }
        reports.append(report)
        if failures:
            continue
        key = (-accepted, worst_upper, mean_upper, -threshold)
        if best is None or key < best:
            best = key
            choice = {**report,
                      "groups": [{"group": g, "accepted": by_group[g], "planned": groups[g],
                                  "known_errors": errors[g], "unresolved": unknown[g],
                                  "lower_error": str(Fraction(errors[g], by_group[g])),
                                  "upper_error": str(upper)}
                                 for g, upper in group_upper.items()]}
    return {
        "scope": "EMPIRICAL_FROZEN_CALIBRATION_ONLY_NOT_A_GENERALIZATION_GUARANTEE",
        "status": "SELECTED" if choice is not None else "HOLD",
        "selection_policy": "MAX_COVERAGE_THEN_MIN_WORST_UPPER_THEN_MIN_MEAN_UPPER_THEN_HIGHER_THRESHOLD",
        "comparison": "ACCEPT_SCORE_GREATER_THAN_OR_EQUAL_TO_THRESHOLD",
        "calibration_devices": len(roster), "candidates": reports, "selected": choice,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "evidence"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args()
    try:
        result = fit(pinned(args.plan, args.expected_plan_sha256),
                     pinned(args.evidence, args.expected_evidence_sha256))
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"selective threshold fit unavailable: {exc}\n")
    result.update(plan_sha256=args.expected_plan_sha256, evidence_sha256=args.expected_evidence_sha256)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return int(result["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
