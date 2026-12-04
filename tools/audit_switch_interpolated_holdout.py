#!/usr/bin/env python3
"""Score sealed interpolation predictions against the same pooled law.

One frozen first-switch interval per chip; log scores assume common
admissible coarsening. Native, served, and full-roster scores have separate
denominators; the full roster is withheld for any abstention or missing
outcome. Seals attest declared identities and bytes, not actual acquisition
or that external callers created predictions before exposing outcomes.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from . import audit_paired_current_dwell as exact
    from .audit_switch_baseline_holdout import MAX_HELD, MAX_HORIZONS, MAX_ROSTER, _id, _load, _roster
    from .audit_switch_stratified_holdout import _score
else:
    import audit_paired_current_dwell as exact
    from audit_switch_baseline_holdout import MAX_HELD, MAX_HORIZONS, MAX_ROSTER, _id, _load, _roster
    from audit_switch_stratified_holdout import _score


EXPORTED = re.compile(r"[0-9]+(?:/[1-9][0-9]*)?\Z")


def _prefix(data, n):
    if type(data) is not list or len(data) != n + 1:
        raise ValueError("expected full frozen PMF; pooled reference is required for scoring")
    values = [Fraction()]
    for value in data:
        # Public covariate tokens are short, but interpolation can produce
        # longer exact rationals. Accept the bounded exported format too.
        if type(value) is str and len(value) <= 3700 and EXPORTED.fullmatch(value):
            q = Fraction(value)
        else:
            q = exact.number(value)
        values.append(values[-1]+q)
        exact.budget(q,values[-1])
        if q<0:
            raise ValueError("PMF must be nonnegative")
    if values[-1]!=1:
        raise ValueError("PMF must sum exactly to one")
    return values


def audit(predictions_raw, train_raw, held_raw, outcomes_raw, *,
          expected_predictions_sha256, expected_train_sha256,
          expected_held_sha256, expected_outcomes_sha256):
    predictions = _load(predictions_raw, expected_predictions_sha256,
                        {"scope", "artifact_sha256", "covariates_sha256", "training_roster_canonical_sha256",
                         "process_unit", "pooled_pmf", "horizons", "fits_performed", "coverage", "chips"},
                        "predictions")
    if type(predictions["fits_performed"]) is not int or predictions["fits_performed"] != 0:
        raise ValueError("predictions must declare a no-fit route")
    train = _roster(_load(train_raw, expected_train_sha256, {"chips"}, "train")["chips"], MAX_ROSTER)
    held = _roster(_load(held_raw, expected_held_sha256, {"chips"}, "held")["chips"], MAX_HELD)
    observed = _roster(_load(outcomes_raw, expected_outcomes_sha256, {"chips"}, "outcomes")["chips"], MAX_HELD)
    routes = _roster(predictions["chips"], MAX_HELD)
    if routes.keys() != held.keys() or observed.keys() != held.keys():
        raise ValueError("predictions and outcomes must have the exact held roster; null for missing")
    if held.keys() & train.keys():
        raise ValueError("declared physical chip overlaps between train and holdout")
    train_wafers = {_id(x) for x in train.values()}
    held_wafers = {_id(x) for x in held.values()}
    if train_wafers & held_wafers:
        raise ValueError("declared physical wafer overlaps between train and holdout")
    canonical = json.dumps({"chips": train}, sort_keys=True, separators=(",", ":")).encode()
    if predictions["training_roster_canonical_sha256"] != sha256(canonical).hexdigest():
        raise ValueError("predictions are not bound to the supplied training roster")

    horizons = predictions["horizons"]
    if type(horizons) is not list or not 1 <= len(horizons) <= MAX_HORIZONS:
        raise ValueError("invalid frozen horizon count")
    ts = list(map(exact.number, horizons))
    if ts[0] < 0 or any(a >= b for a, b in zip(ts, ts[1:])):
        raise ValueError("horizons must be nonnegative and strictly increasing")
    n = len(ts)
    pooled = _prefix(predictions["pooled_pmf"], n)
    native, served = [], []
    coverage = dict(held_chips=len(held), held_wafers=len(held_wafers),
                    anchor_chips=0, interpolated_chips=0, fallback_chips=0,
                    abstained_chips=0, missing_observations=0)
    labels = {"exact_anchor": "anchor_chips", "interpolated": "interpolated_chips",
              "pooled_fallback": "fallback_chips", "abstained": "abstained_chips"}
    for chip in sorted(held):
        row = routes[chip]
        if (type(row) is not dict or row.keys() != {
                "route", "reason", "process_value", "anchor_pair", "upper_weight", "pmf"}
                or type(row["route"]) is not str or row["route"] not in labels):
            raise ValueError("invalid frozen routing row")
        route, data = row["route"], row["pmf"]
        coverage[labels[route]] += 1
        datum = observed[chip]
        if datum is None:
            coverage["missing_observations"] += 1
        elif (type(datum) is not list or len(datum) != 2
              or any(type(j) is not int for j in datum) or not 0 <= datum[0] <= datum[1] <= n):
            raise ValueError("expected inclusive held interval or explicit null")
        if route == "abstained":
            if data is not None:
                raise ValueError("abstention must not have a candidate PMF")
            continue
        candidate = _prefix(data, n)
        if route == "pooled_fallback" and candidate != pooled:
            raise ValueError("fallback must exactly equal the frozen pooled PMF")
        probs = None
        if datum is not None:
            lo, hi = datum
            probs = (pooled[hi+1]-pooled[lo], candidate[hi+1]-candidate[lo])
        served.append(probs)
        if route in ("exact_anchor", "interpolated"):
            native.append(probs)
    served_score = _score(served)
    whole = ({"status": "HOLD_ABSTAINED_CHIPS", "chip_count": len(held),
              "missing_observations": coverage["missing_observations"], "winner": None,
              "mean_pooled_minus_candidate_log_loss": {"log_argument": None, "divide_log_by": None}}
             if coverage["abstained_chips"] else dict(served_score))
    return {"scope": "FROZEN_INTERPOLATED_SWITCH_PMF_EQUAL_CHIP_HELD_NO_FIT",
            "fits_performed": 0, "predictions_sha256": expected_predictions_sha256,
            "training_roster_sha256": expected_train_sha256, "held_roster_sha256": expected_held_sha256,
            "outcomes_sha256": expected_outcomes_sha256, "coverage": coverage,
            "native_only_score": _score(native), "served_score": served_score, "whole_roster_score": whole}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "train", "held", "outcomes"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    argv = parser.parse_args(argv)
    try:
        raw, seals = [], {}
        for name in ("predictions", "train", "held", "outcomes"):
            with getattr(argv, name).open("rb") as f:
                raw.append(f.read(exact.MAX_BYTES+1))
            seals[f"expected_{name}_sha256"] = getattr(argv, f"expected_{name}_sha256")
        result = audit(*raw, **seals)
    except (OSError, ValueError, RecursionError) as e:
        parser.exit(2, f"interpolated holdout unavailable: {e}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["whole_roster_score"]["status"] != "COMPARABLE")


if __name__ == "__main__":
    raise SystemExit(main())
