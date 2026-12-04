#!/usr/bin/env python3
"""Quantify sharp differential false-alert rates compatible with equal dwell risk.

Assume both arms have the same latent probability p and a fixed common
false-negative rate beta. For each arm q = (1-p)*alpha + p*(1-beta). The
observed rates, optional latent range, and informative arm-specific
false-positive boxes are exact declared constraints, not sampling uncertainty,
transport evidence, or proof that the latent effects are equal.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _keys, _num, _pinned, _enforce_budget
else:
    from evaluate_curve_population_contrast import _keys, _num, _pinned, _enforce_budget

ARMS = ("short", "long")


def probability(value):
    x = _num(value)
    if not 0 <= x <= 1:
        raise ValueError("probability outside [0,1]")
    return x


def probability_box(raw):
    if type(raw) is not list or len(raw) != 2:
        raise ValueError("expected two probability endpoints")
    lo, hi = map(probability, raw)
    if lo > hi:
        raise ValueError("probability box reversed")
    return lo, hi


def evaluate(spec):
    fields = {"common_false_negative", "observed_positive", "false_positive"}
    if type(spec) is dict and "common_latent" in spec:
        fields.add("common_latent")
    _keys(spec, fields)
    q, alpha = spec["observed_positive"], spec["false_positive"]
    _keys(q, ARMS)
    _keys(alpha, ARMS)
    q = {arm: probability(q[arm]) for arm in ARMS}
    alpha = {arm: probability_box(alpha[arm]) for arm in ARMS}
    s = 1 - probability(spec["common_false_negative"])
    low, high = probability_box(spec.get("common_latent", [0, 1]))
    for arm in ARMS:
        a, b = alpha[arm]
        if b >= s:
            raise ValueError("every declared false-positive rate must be below sensitivity")
        # q_min(p) <= q <= q_max(p); the two slopes are positive.
        low = max(low, _enforce_budget((q[arm] - b) / (s - b)))
        high = min(high, _enforce_budget((q[arm] - a) / (s - a)))
    result = {
        "scope": "EXACT_EQUAL_LATENT_COMPATIBILITY_NOT_EFFECT_IDENTIFICATION",
        "status": "HOLD",
        "reason": "NO_COMMON_LATENT_RATE_COMPATIBLE_WITH_DECLARED_BOXES",
        "common_latent_interval": None,
        "long_minus_short_false_positive_interval": None,
        "minimum_witness": None,
        "maximum_witness": None,
        "all_event_singular": False,
    }
    if low > high:
        return result

    if high == 1:
        # With strictly informative detectors, exact q=s forces p=1.
        assert low == 1
        first = (Fraction(1), alpha["short"][1], alpha["long"][0])
        last = (Fraction(1), alpha["short"][0], alpha["long"][1])
    else:
        def at(p):
            return (p, *(_enforce_budget((q[arm] - s * p) / (1 - p)) for arm in ARMS))

        # Delta alpha(p) = Delta q/(1-p) is monotone, with its
        # extremizer order reversed when the observed contrast is negative.
        first, last = map(at, (high, low) if q["long"] < q["short"] else (low, high))

    def report_witness(w):
        p, short, long = w
        return {"common_latent": str(p), "false_positive": {"short": str(short), "long": str(long)}}

    result.update(
        status="PASS", reason=None, all_event_singular=high == 1,
        common_latent_interval=[str(low), str(high)],
        long_minus_short_false_positive_interval=[
            str(_enforce_budget(w[2] - w[1])) for w in (first, last)
        ],
        minimum_witness=report_witness(first), maximum_witness=report_witness(last),
    )
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec", type=Path)
    ap.add_argument("--expected-spec-sha256", required=True)
    args = ap.parse_args(argv)
    try:
        result = evaluate(_pinned(args.spec, args.expected_spec_sha256))
        result["spec_sha256"] = args.expected_spec_sha256
    except (OSError, ValueError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
