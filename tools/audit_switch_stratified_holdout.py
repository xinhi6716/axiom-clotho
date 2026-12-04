#!/usr/bin/env python3
"""Score frozen process-stratified and pooled first-switch PMFs on held chips.

The separately sealed held plan assigns a process and wafer to every chip
before scoring. Each chip contributes one observed interval to both models.
Unknown strata follow the fitted artifact's unchanged POOL or ABSTAIN policy.
A covered-only score does not imply a whole-roster result. Log likelihood
uses the observed interval event, conditional on common admissible coarsening;
it is not a model refit, a causal estimate, or a proof of physical provenance.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import audit_paired_current_dwell as exact
    from .audit_switch_baseline_holdout import MAX_HELD, MAX_HORIZONS, MAX_ROSTER, _id, _load, _prefix, _roster
else:
    import audit_paired_current_dwell as exact
    from audit_switch_baseline_holdout import MAX_HELD, MAX_HORIZONS, MAX_ROSTER, _id, _load, _prefix, _roster


def _score(rows):
    product = Fraction(1)
    missing = zero_pooled = zero_candidate = 0
    for probs in rows:
        if probs is None:
            missing += 1
            continue
        pooled, candidate = probs
        zero_pooled += pooled == 0
        zero_candidate += candidate == 0
        if pooled and candidate:
            product *= candidate / pooled
            exact.budget(product)
    arg, winner = None, None
    status = "COMPARABLE"
    if not rows:
        status = "NO_ELIGIBLE_CHIPS"
    elif missing:
        status = "HOLD_MISSING_OBSERVATION"
    elif zero_pooled and zero_candidate:
        status = "HOLD_BOTH_MODELS_INFINITE_MEAN_LOG_LOSS"
    elif zero_pooled:
        arg, winner = "+INF", "CANDIDATE"
    elif zero_candidate:
        arg, winner = "0", "POOLED"
    else:
        arg = str(product)
        winner = "CANDIDATE" if product > 1 else "POOLED" if product < 1 else "TIE"
    return {
        "status": status,
        "chip_count": len(rows),
        "missing_observations": missing,
        "winner": winner,
        "mean_pooled_minus_candidate_log_loss": {
            "log_argument": arg, "divide_log_by": len(rows) if arg is not None else None,
        },
    }


def audit(artifact_raw, train_raw, held_plan_raw, outcomes_raw, *,
          expected_artifact_sha256, expected_train_sha256,
          expected_held_plan_sha256, expected_outcomes_sha256):
    artifact = _load(artifact_raw, expected_artifact_sha256,
                     {"horizons", "pooled_pmf", "stratum_pmfs", "fallback",
                      "training_roster_canonical_sha256"}, "artifact")
    train = _roster(_load(train_raw, expected_train_sha256, {"chips"}, "train")["chips"], MAX_ROSTER)
    roster_bytes = json.dumps({"chips": train}, sort_keys=True, separators=(",", ":")).encode()
    if artifact["training_roster_canonical_sha256"] != sha256(roster_bytes).hexdigest():
        raise ValueError("fitted artifact training roster does not match the supplied roster")
    plan = _roster(_load(held_plan_raw, expected_held_plan_sha256, {"chips"}, "held plan")["chips"], MAX_HELD)
    outcomes = _roster(_load(outcomes_raw, expected_outcomes_sha256,
                             {"chips"}, "outcomes")["chips"], MAX_HELD)
    if plan.keys() != outcomes.keys():
        raise ValueError("outcomes must have the exact held roster, using explicit null for missing")
    if train.keys() & plan.keys():
        raise ValueError("declared physical chip overlaps between train and holdout")
    train_wafers = {_id(w) for w in train.values()}

    horizons = artifact["horizons"]
    if type(horizons) is not list or not 1 <= len(horizons) <= MAX_HORIZONS:
        raise ValueError("invalid frozen horizon grid length")
    h = list(map(exact.number, horizons))
    if h[0] < 0 or any(a >= b for a, b in zip(h, h[1:])):
        raise ValueError("horizons must be nonnegative and strictly increasing")
    n = len(h)
    pooled = _prefix(artifact["pooled_pmf"], n)
    strata = artifact["stratum_pmfs"]
    if type(strata) is not dict or len(strata) > MAX_ROSTER:
        raise ValueError("expected frozen stratum PMF map")
    strata = {_id(key): _prefix(values, n) for key, values in strata.items()}
    fallback = artifact["fallback"]
    if fallback not in ("POOL", "ABSTAIN"):
        raise ValueError("fallback must be POOL or ABSTAIN")

    native, served = [], []
    wafer_ids = set()
    native_chips = fallback_chips = abstained_chips = missing_total = 0
    for chip, row in sorted(plan.items()):
        if type(row) is not dict or row.keys() != {"wafer_id", "stratum"}:
            raise ValueError("held plan requires wafer_id and stratum per chip")
        wafer, stratum = _id(row["wafer_id"]), _id(row["stratum"])
        if wafer in train_wafers:
            raise ValueError("declared physical wafer overlaps between train and holdout")
        wafer_ids.add(wafer)
        result = outcomes[chip]
        if result is None:
            missing_total += 1
        elif (type(result) is not list or len(result) != 2
              or any(type(x) is not int for x in result) or not 0 <= result[0] <= result[1] <= n):
            raise ValueError("expected inclusive held first-switch interval or explicit null")
        candidate = strata.get(stratum)
        is_native = candidate is not None
        if is_native:
            native_chips += 1
        elif fallback == "POOL":
            candidate = pooled
            fallback_chips += 1
        else:
            abstained_chips += 1
            continue
        probs = None
        if result is not None:
            lo, hi = result
            probs = (pooled[hi+1] - pooled[lo], candidate[hi+1] - candidate[lo])
        served.append(probs)
        if is_native:
            native.append(probs)

    served_score = _score(served)
    whole = ({"status": "HOLD_ABSTAINED_CHIPS", "chip_count": len(plan),
              "missing_observations": missing_total, "winner": None,
              "mean_pooled_minus_candidate_log_loss": {"log_argument": None, "divide_log_by": None}}
             if abstained_chips else dict(served_score))
    return {
        "scope": "FROZEN_PROCESS_SWITCH_PMF_HELD_EQUAL_CHIP_CONDITIONAL_NO_FIT",
        "fits_performed": 0,
        "artifact_sha256": expected_artifact_sha256,
        "training_roster_sha256": expected_train_sha256,
        "held_plan_sha256": expected_held_plan_sha256,
        "outcomes_sha256": expected_outcomes_sha256,
        "coverage": {"held_chips": len(plan), "held_wafers": len(wafer_ids),
                     "native_chips": native_chips, "fallback_chips": fallback_chips,
                     "abstained_chips": abstained_chips, "missing_observations": missing_total},
        "native_only_score": _score(native),
        "served_score": served_score,
        "whole_roster_score": whole,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    keys = ("artifact", "train", "held-plan", "outcomes")
    for key in keys:
        parser.add_argument(key.replace("-", "_"), type=Path)
        parser.add_argument(f"--expected-{key}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        blobs, pins = [], {}
        for key in keys:
            key = key.replace("-", "_")
            with getattr(args, key).open("rb") as source:
                blobs.append(source.read(exact.MAX_BYTES+1))
            pins[f"expected_{key}_sha256"] = getattr(args, f"expected_{key}_sha256")
        result = audit(*blobs, **pins)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"frozen stratified holdout unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["whole_roster_score"]["status"] != "COMPARABLE")


if __name__ == "__main__":
    raise SystemExit(main())
