#!/usr/bin/env python3
"""Invert arm-specific binary detection error for a two-dwell risk contrast.

Within each arm q = alpha + (1-alpha-beta)*p, with alpha=P(flag|no event)
and beta=P(no flag|event). An arm's declared alpha/beta box may differ from
the other arm's. The output is sharp for the supplied Cartesian sets, not a
confidence interval or proof of detector transport to the target devices.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _keys, _num, _pinned
else:
    from evaluate_curve_population_contrast import _keys, _num, _pinned

ARMS = ("short", "long")


def probability_box(x):
    if type(x) is not list or len(x) != 2:
        raise ValueError("expected a two-endpoint probability box")
    lo, hi = map(_num, x)
    if not 0 <= lo <= hi <= 1:
        raise ValueError("reversed or out-of-range probability box")
    return lo, hi


def pair(x):
    return [str(q) for q in x]


def evaluate(spec):
    _keys(spec, ARMS)
    by_arm = {}
    observed = []
    latent = []
    for arm in ARMS:
        d = spec[arm]
        _keys(d, ("observed_positive", "false_positive", "false_negative"))
        ql, qh = probability_box(d["observed_positive"])
        al, ah = probability_box(d["false_positive"])
        bl, bh = probability_box(d["false_negative"])
        if ah + bh >= 1:
            raise ValueError("each declared detector must be better than random in orientation")
        # Given p, q is monotone in each marginal detector error. The
        # complete attainable interval between these corners is attained by
        # continuity on the rectangular box.
        low = max(Fraction(), (ql - ah) / (1 - ah - bl))
        high = min(Fraction(1), (qh - al) / (1 - al - bh))
        feasible = low <= high
        by_arm[arm] = {"status": "FEASIBLE" if feasible else "INFEASIBLE",
                       "latent_event_probability": pair((low, high)) if feasible else None}
        observed.append((ql, qh))
        latent.append((low, high) if feasible else None)

    result = {"scope": "CARTESIAN_CONDITIONAL_BINARY_DETECTORS_NOT_TRANSFER_PROOF",
              "status": "HOLD", "arms": by_arm,
              "observed_long_minus_short": pair((observed[1][0] - observed[0][1],
                                                  observed[1][1] - observed[0][0])),
              "latent_long_minus_short": None, "sign": None}
    if None not in latent:
        lo = latent[1][0] - latent[0][1]
        hi = latent[1][1] - latent[0][0]
        result.update(status="PASS", latent_long_minus_short=pair((lo, hi)),
                      sign="POSITIVE" if lo > 0 else "NEGATIVE" if hi < 0
                      else "ZERO" if lo == hi == 0 else "UNRESOLVED")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec", type=Path)
    ap.add_argument("--expected-spec-sha256", required=True)
    args = ap.parse_args(argv)
    try:
        out = evaluate(_pinned(args.spec, args.expected_spec_sha256))
    except (ValueError, OSError, RecursionError) as exc:
        ap.exit(2, f"{ap.prog}: {exc}\n")
    out["spec_sha256"] = args.expected_spec_sha256
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
