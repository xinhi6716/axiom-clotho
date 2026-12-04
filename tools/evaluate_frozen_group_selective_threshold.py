#!/usr/bin/env python3
"""Evaluate one already-selected threshold on an independently pinned held roster.

Confidence ties at the threshold are accepted; a device with no score cannot
receive a prediction but remains in the coverage denominator. Missing binary
outcomes on accepted devices give sharp finite-roster risk bounds. Neither
byte pins nor declared disjoint IDs prove physical identity or generalization.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, PIN, fields, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, PIN, fields, items, match, pinned, query_number

LIMIT = 2048
FIT_SCOPE = "EMPIRICAL_FROZEN_CALIBRATION_ONLY_NOT_A_GENERALIZATION_GUARANTEE"
COMPARISON = "ACCEPT_SCORE_GREATER_THAN_OR_EQUAL_TO_THRESHOLD"
POLICY = "MAX_COVERAGE_THEN_MIN_WORST_UPPER_THEN_MIN_MEAN_UPPER_THEN_HIGHER_THRESHOLD"
CANDIDATE_FIELDS = {"threshold", "accepted", "overall_coverage", "worst_group_upper_error",
                    "mean_group_upper_error", "failures", "strata"}


def identifier(s):
    if not match(s, IDENT):
        raise ValueError("invalid declared identifier")
    return s


def probability(s):
    v = query_number(s)
    if not 0 <= v <= 1:
        raise ValueError("score or threshold outside [0, 1]")
    return v


def roster(records):
    out = {}
    for r in items(records, 1, LIMIT):
        fields(r, {"device_id", "group", "stratum"})
        d, group, stratum = (identifier(r[k]) for k in ("device_id", "group", "stratum"))
        if d in out:
            raise ValueError("duplicate declared device identifier")
        out[d] = group, stratum
    return out


def read_threshold(calibration_plan, fit, plan_sha256, held):
    fields(calibration_plan, {"thresholds", "min_overall_coverage", "min_stratum_coverage",
                              "max_worst_group_error", "calibration", "held_device_ids"})
    calibration = roster(calibration_plan["calibration"])
    declared = list(map(identifier, items(calibration_plan["held_device_ids"], 1, LIMIT)))
    declared_set = set(declared)
    if len(declared_set) != len(declared) or held.keys() != declared_set:
        raise ValueError("held roster differs from exact frozen calibration-plan allowlist")
    if declared_set.intersection(calibration):
        raise ValueError("held device identifier overlaps with calibration")
    fields(fit, {"scope", "status", "selection_policy", "comparison", "calibration_devices",
                 "candidates", "selected", "plan_sha256", "evidence_sha256"})
    if (fit["scope"] != FIT_SCOPE or fit["comparison"] != COMPARISON
        or fit["selection_policy"] != POLICY
        or not match(plan_sha256, PIN) or fit["plan_sha256"] != plan_sha256
        or not match(fit["evidence_sha256"], PIN) or type(fit["calibration_devices"]) is not int
        or fit["calibration_devices"] != len(calibration)):
        raise ValueError("fit does not bind to the supplied calibration plan and scope")
    thresholds = list(map(probability, items(calibration_plan["thresholds"], 1, 128)))
    by_threshold = {}
    for candidate in items(fit["candidates"], len(thresholds), len(thresholds)):
        fields(candidate, CANDIDATE_FIELDS)
        t = probability(candidate["threshold"])
        if t in by_threshold or type(candidate["failures"]) is not list:
            raise ValueError("duplicated or malformed threshold candidate")
        by_threshold[t] = candidate
    if len(set(thresholds)) != len(thresholds) or set(thresholds) != by_threshold.keys():
        raise ValueError("candidate thresholds differ from the frozen calibration plan")
    selected = fit["selected"]
    if fit["status"] == "HOLD" and selected is None and all(r["failures"] for r in by_threshold.values()):
        return None
    if fit["status"] != "SELECTED":
        raise ValueError("invalid calibrated status or selected threshold")
    fields(selected, CANDIDATE_FIELDS | {"groups"})
    t = probability(selected["threshold"])
    if (t not in by_threshold or selected["failures"] != []
        or by_threshold[t] != {k: selected[k] for k in CANDIDATE_FIELDS}
        or type(selected["accepted"]) is not int or not 1 <= selected["accepted"] <= len(calibration)):
        raise ValueError("selected threshold is not an eligible frozen candidate")
    # Check the stated ordering on the fitted summaries only, not on held
    # scores/outcomes (and not by replaying calibration labels).
    admissible = []
    for threshold, row in by_threshold.items():
        if row["failures"]:
            continue
        accepted = row["accepted"]
        if type(accepted) is not int or not 1 <= accepted <= len(calibration):
            raise ValueError("invalid fitted candidate acceptance count")
        if probability(row["overall_coverage"]) != Fraction(accepted, len(calibration)):
            raise ValueError("fitted candidate coverage count disagrees")
        admissible.append((-accepted, probability(row["worst_group_upper_error"]),
                           probability(row["mean_group_upper_error"]), -threshold))
    if -min(admissible)[-1] != t:
        raise ValueError("selected threshold disagrees with declared fitted-summary ordering")
    return t


def evidence_for(held, evidence):
    fields(evidence, {"rows"})
    observed = {}
    for row in items(evidence["rows"], 0, LIMIT):
        fields(row, {"device_id", "confidence", "incorrect"})
        d = identifier(row["device_id"])
        if d not in held or d in observed:
            raise ValueError("foreign or duplicate held evidence device")
        y, score = row["incorrect"], row["confidence"]
        if y is not None and type(y) is not bool:
            raise ValueError("incorrect must be a JSON boolean or null")
        observed[d] = (None if score is None else probability(score), y)
    return observed


def summarize(rows):
    accepted = [r for r in rows if r["decision"] == "ACCEPTED"]
    n, a = len(rows), len(accepted)
    k = sum(r["incorrect"] is True for r in accepted)
    u = sum(r["incorrect"] is None for r in accepted)
    return {"planned": n, "accepted": a,
            "rejected": sum(r["decision"] == "REJECTED" for r in rows),
            "unavailable": sum(r["decision"] == "NO_SCORE" for r in rows),
            "not_evaluated": sum(r["decision"] == "NO_CALIBRATED_THRESHOLD" for r in rows),
            "known_errors": k, "unresolved": u,
            "coverage": str(Fraction(a, n)),
            "error_bounds": [str(Fraction(k, a)), str(Fraction(k+u, a))] if a else None}


def evaluate(calibration_plan, fit, held_plan, held_evidence, *, calibration_plan_sha256):
    fields(held_plan, {"rows"})
    held = roster(held_plan["rows"])
    t = read_threshold(calibration_plan, fit, calibration_plan_sha256, held)
    observed = evidence_for(held, held_evidence)
    devices, groups, strata = {}, defaultdict(list), defaultdict(list)
    for d, (g, s) in sorted(held.items()):
        score, truth = observed.get(d, (None, None))
        state = ("NO_CALIBRATED_THRESHOLD" if t is None else "NO_SCORE" if score is None
                 else "ACCEPTED" if score >= t else "REJECTED")
        row = {"group": g, "stratum": s, "decision": state,
               "confidence": None if score is None else str(score),
               "incorrect": truth}
        devices[d] = row
        groups[g].append(row)
        strata[s].append(row)
    overall = summarize(list(devices.values()))
    group_stats = {g: summarize(rows) for g, rows in sorted(groups.items())}
    endpoints = [tuple(map(Fraction, g["error_bounds"])) for g in group_stats.values()
                 if g["error_bounds"] is not None]
    all_groups = len(endpoints) == len(group_stats)
    return {"scope": "FROZEN_HELD_SELECTIVE_RISK_NOT_A_GENERALIZATION_GUARANTEE",
            "status": ("HOLD_NO_CALIBRATED_THRESHOLD" if t is None else
                       "HOLD_NO_ACCEPTED_DEVICES" if not overall["accepted"] else "EVALUATED"),
            "threshold": None if t is None else str(t),
            "comparison": COMPARISON, "missing_score_policy": "ABSTAIN_KEEP_IN_ROSTER",
            "overall": overall, "groups": group_stats,
            "strata": {s: summarize(rows) for s, rows in sorted(strata.items())},
            "devices": devices,
            "equal_group_error_bounds": [str(sum(col) / len(endpoints)) for col in zip(*endpoints)]
            if all_groups else None,
            "worst_group_error_bounds": [str(max(col)) for col in zip(*endpoints)] if all_groups else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("calibration-plan", "fit", "held-plan", "held-evidence")
    for name in names:
        parser.add_argument(name.replace("-", "_"), type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args()
    names = tuple(n.replace("-", "_") for n in names)
    pins = {f"{n}_sha256": getattr(args, f"expected_{n}_sha256") for n in names}
    try:
        result = evaluate(*(pinned(getattr(args, n), pins[f"{n}_sha256"]) for n in names),
                          calibration_plan_sha256=pins["calibration_plan_sha256"])
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"held threshold evaluation unavailable: {exc}\n")
    print(json.dumps({**result, **pins}, sort_keys=True, separators=(",", ":")))
    return int(result["status"] != "EVALUATED")


if __name__ == "__main__":
    raise SystemExit(main())
