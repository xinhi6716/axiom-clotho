#!/usr/bin/env python3
"""Bound recorded onset latency under declared metrology corrections.

Both observed interior onset boundaries use the same positive affine clock
scale and origin. The common origin cancels; arm offsets and aperture
corrections are independent additive closed bounds in corrected seconds.
This does not align clocks, infer a physical event, establish the bounds, or
reclassify observation-window topology. Strict exceedance is not attained at
its infimum. By default incomplete window coverage withholds latency. With
--use-supported-prefix, two interior first onsets identified before either
arm's first coverage gap can support a correction, without claiming complete
window coverage. A later supported island cannot establish a first onset
after an earlier gap, and censored boundaries are never imputed.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import sys

if __package__:
    from . import audit_paired_current_dwell as dwell
    from . import audit_paired_current_wave_onset as onset
else:
    import audit_paired_current_dwell as dwell
    import audit_paired_current_wave_onset as onset

FIELDS = ("shared_scale", "arm_a_offset_s", "arm_b_offset_s",
          "arm_a_aperture_s", "arm_b_aperture_s")
POLICY = "clotho.onset-clock.v1:common-positive-scale;independent-additive-closed"


def _bounds(policy):
    if not isinstance(policy, dict) or set(policy) != set(FIELDS):
        raise ValueError("expected exact clock policy fields")
    out = {}
    for name in FIELDS:
        pair = policy[name]
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("expected a two-element closed bound")
        lo, hi = map(dwell.number, pair)
        if lo > hi or (name == "shared_scale" and lo <= 0):
            raise ValueError("bounds must be ordered and scale strictly positive")
        out[name] = (lo, hi)
    return out


def policy_sha256(clock_policy):
    bounds = _bounds(clock_policy)
    values = [[key, str(lo), str(hi)] for key, (lo, hi) in bounds.items()]
    return sha256(json.dumps([POLICY, values], separators=(",", ":")).encode("ascii")).hexdigest()


def audit(receipt, *, expected_policy_sha256, use_supported_prefix=False):
    if not isinstance(receipt, dict) or receipt.keys() != {"paired_receipt", "clock_policy"}:
        raise ValueError("expected paired_receipt and clock_policy")
    policy = receipt["clock_policy"]
    pin = policy_sha256(policy)
    if pin != expected_policy_sha256:
        raise ValueError("clock policy differs from external SHA-256")
    bounds = _bounds(policy)
    recorded = onset.audit(receipt["paired_receipt"], audit_prefix=use_supported_prefix)
    observed = recorded["complete_window_onset"]
    support = "COMPLETE_WINDOW"
    if observed is None and use_supported_prefix:
        observed = recorded["supported_prefix_onset"]
        support = "SUPPORTED_PREFIX_ONLY"
    raw = observed["b_minus_a_onset_s"] if observed is not None else None
    result = {
        "scope": "DECLARED_CORRECTIONS_FOR_RECORDED_ONSET_LATENCY_NOT_ANALOG",
        "policy_sha256": pin,
        "policy_pin_scope": "CORRECTION_POLICY_ONLY_NOT_WAVEFORM_OR_METROLOGY_VALIDITY",
        "recorded_onset": recorded,
        "latency_s_bounds": None,
        "possible_orders": [],
        "robust_order": None,
        "strict_reversal_possible": False,
        "extremal_corrections": None,
    }
    if use_supported_prefix:
        result["onset_support"] = support if raw is not None else "NO_IDENTIFIED_PAIRED_ONSET"
    if raw is None:
        return result
    delta = Fraction(raw)
    index_min, index_max = (0, 1) if delta >= 0 else (1, 0)
    low = [index_min, 1, 0, 1, 0]
    high = [index_max, 0, 1, 0, 1]

    def evaluate(indices):
        witness = {key: bounds[key][i] for key, i in zip(FIELDS, indices)}
        v = (witness["shared_scale"] * delta
             + witness["arm_b_offset_s"] - witness["arm_a_offset_s"]
             + witness["arm_b_aperture_s"] - witness["arm_a_aperture_s"])
        dwell.budget(v)
        return v, {k: str(x) for k, x in witness.items()}

    lo, wlo = evaluate(low)
    hi, whi = evaluate(high)
    # Continuity of the affine expression across the connected closed box
    # makes every order allowed by these extrema attainable.
    orders = (["B_FIRST"] if lo < 0 else []) + (["TIED"] if lo <= 0 <= hi else []) + (
        ["A_FIRST"] if hi > 0 else [])
    result.update(latency_s_bounds=[str(lo), str(hi)], possible_orders=orders,
                  robust_order=orders[0] if len(orders) == 1 else None,
                  strict_reversal_possible=lo < 0 < hi,
                  extremal_corrections={"lower": wlo, "upper": whi})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-policy-sha256", required=True)
    parser.add_argument("--use-supported-prefix", action="store_true",
                        help="correct two identified first onsets before later gaps")
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.buffer.read(dwell.MAX_BYTES + 1)
        if len(raw) > dwell.MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        report = audit(json.loads(raw, object_pairs_hook=dwell.unique_fields),
                       expected_policy_sha256=args.expected_policy_sha256,
                       use_supported_prefix=args.use_supported_prefix)
    except (ValueError, RecursionError) as exc:
        print(f"paired onset clock audit unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(report["latency_s_bounds"] is None)


if __name__ == "__main__":
    raise SystemExit(main())
