#!/usr/bin/env python3
"""Exact one-sided paired wafer randomization test for a sharp null.

Requires a separately pinned pre-outcome design with externally established
independent fair wafer swaps, no interference, and a fixed endpoint roster;
the gate records that assertion, it does not reconstruct randomization.
Design: {assignment, alpha, pairs:{pair_id:{candidate, baseline}}}; each arm
has {wafer_id, chips:{chip_id:[repeat_id,...]}}. Outcomes: {repeat_id:value}.
The endpoint must be oriented so greater is better for the candidate.
Every planned endpoint must be available; no complete-case reanalysis.
"""
import argparse
from bisect import bisect_left
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
else:
    from audit_paired_current_dwell import number, unique_fields


MAX_BYTES = 1_500_000
MAX_PAIRS = 30
MAX_ROWS = 10000
MAX_BITS = 4096
IDENTIFIER = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
ASSIGNMENT = "EXTERNALLY_VERIFIED_INDEPENDENT_FAIR_WITHIN_PAIR_WAFER_SWAPS"


def _parse(raw):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("require a nonempty bounded JSON receipt")
    return json.loads(raw, object_pairs_hook=unique_fields)


def _fields(obj, keys):
    if type(obj) is not dict or obj.keys() != keys:
        raise ValueError("unexpected receipt fields")


def _unique_id(item, seen, name):
    if not isinstance(item, str) or not IDENTIFIER.fullmatch(item) or item in seen:
        raise ValueError(f"invalid or repeated {name} ID")
    seen.add(item)


def _design(doc):
    _fields(doc, {"assignment", "alpha", "pairs"})
    if doc["assignment"] != ASSIGNMENT:
        raise ValueError("fair independent paired wafer assignment must be verified externally")
    alpha = number(doc["alpha"])
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    pairs = doc["pairs"]
    if type(pairs) is not dict or not 1 <= len(pairs) <= MAX_PAIRS:
        raise ValueError("require 1 to 30 randomized pairs")
    wafers, chip_ids, repeat_ids, pair_ids = set(), set(), set(), set()
    for pair_id, pair in pairs.items():
        _unique_id(pair_id, pair_ids, "pair")
        _fields(pair, {"candidate", "baseline"})
        for arm in pair.values():
            _fields(arm, {"wafer_id", "chips"})
            _unique_id(arm["wafer_id"], wafers, "physical wafer")
            chips = arm["chips"]
            if type(chips) is not dict or not chips:
                raise ValueError("each wafer requires a nonempty planned chip roster")
            for chip_id, repeats in chips.items():
                _unique_id(chip_id, chip_ids, "physical chip")
                if type(repeats) is not list or not repeats:
                    raise ValueError("each chip requires planned repeat IDs")
                for repeat_id in repeats:
                    _unique_id(repeat_id, repeat_ids, "repeat")
                    if len(repeat_ids) > MAX_ROWS:
                        raise ValueError("planned repeats exceed row cap")
    return alpha, pairs, repeat_ids


def _enforce_budget(value):
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_BITS:
        raise ValueError("exact arithmetic budget exceeded")
    return value


def _mean(values):
    total = Fraction(0)
    for n, value in enumerate(values, start=1):
        total = _enforce_budget(total + value)
    return _enforce_budget(total / n)


def _signed_sums(values):
    sums = [Fraction(0)]
    for value in values:
        sums = [_enforce_budget(x + value) for x in sums] + [
            _enforce_budget(x - value) for x in sums]
    return sums


def _tail(deltas, observed):
    cut = len(deltas) // 2
    left = _signed_sums(deltas[:cut])
    right = sorted(_signed_sums(deltas[cut:]))
    return sum(len(right) - bisect_left(right, observed - x) for x in left)


def audit(design_raw, outcomes_raw, *, expected_design_sha256):
    doc = _parse(design_raw)
    pin = sha256(design_raw).hexdigest()
    if pin != expected_design_sha256:
        raise ValueError("design differs from the external SHA-256")
    alpha, pairs, repeat_ids = _design(doc)
    outcomes = _parse(outcomes_raw)
    if type(outcomes) is not dict or outcomes.keys() != repeat_ids:
        raise ValueError("outcomes must exactly cover the planned repeat roster")
    outcomes = {k: number(v) for k, v in outcomes.items()}
    results, deltas = [], []
    for pair_id, pair in sorted(pairs.items()):
        scores = {key: _mean(_mean(outcomes[r] for r in repeats)
                             for repeats in row["chips"].values())
                  for key, row in pair.items()}
        delta = _enforce_budget(scores["candidate"] - scores["baseline"])
        deltas.append(delta)
        results.append({
            "pair_id": pair_id,
            "candidate_wafer_mean": str(scores["candidate"]),
            "baseline_wafer_mean": str(scores["baseline"]),
            "candidate_minus_baseline": str(delta),
        })
    observed = _enforce_budget(sum(deltas, Fraction(0)))
    tail = _tail(deltas, observed)
    population = 1 << len(deltas)
    p = Fraction(tail, population)
    nonzero = sum(d != 0 for d in deltas)
    return {
        "scope": "SHARP_NULL_CONDITIONAL_ON_EXTERNALLY_VERIFIED_WAFER_ASSIGNMENT",
        "assignment_unit": "PHYSICAL_WAFER",
        "design_sha256": pin,
        "outcomes_sha256": sha256(outcomes_raw).hexdigest(),
        "statistic": "SUM_CANDIDATE_MINUS_BASELINE_PAIRED_WAFER_MEANS",
        "direction": "GREATER_CANDIDATE_ENDPOINT",
        "pairs": results,
        "observed_sum": str(observed),
        "assignment_count": population,
        "tail_assignment_count_including_ties": tail,
        "p_value": str(p),
        "nonzero_pair_differences": nonzero,
        "minimum_p_given_absolute_differences": str(Fraction(1, 1 << nonzero)),
        "alpha": str(alpha),
        "decision": "REJECT_SHARP_NULL" if p <= alpha else "DO_NOT_REJECT_SHARP_NULL",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("outcomes", type=Path)
    parser.add_argument("--expected-design-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.design.open("rb") as stream:
            design = stream.read(MAX_BYTES+1)
        with args.outcomes.open("rb") as stream:
            outcomes = stream.read(MAX_BYTES+1)
        result = audit(design, outcomes, expected_design_sha256=args.expected_design_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"paired wafer randomization unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
