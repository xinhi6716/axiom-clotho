#!/usr/bin/env python3
"""Sharp paired signed-charge bounds under declared Lipschitz slope caps.

The cap is an external assumption, not inferred from observed slopes. The
current values are assumed exact on the common time coordinate. Each arm
keeps its original maximum admissible sampling gap. This does not establish
continuity, clock alignment, instrument bandwidth or a physical safety limit.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import sys

if __package__:
    from . import audit_paired_current_dwell as dwell
else:
    import audit_paired_current_dwell as dwell


def _caps(values):
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError("need [A cap, B cap] as nonnegative exact slopes")
    caps = tuple(map(dwell.number, values))
    if min(caps) < 0:
        raise ValueError("current slope caps must be nonnegative")
    return caps


def policy_sha256(slope_caps_a_per_s):
    values = _caps(slope_caps_a_per_s)
    return sha256("\n".join(map(str, ("clotho.current-slope-envelope.v1", *values, "")))
                  .encode("ascii")).hexdigest()


def _arm(trace, lo, hi, cap):
    times, current, gap_cap = trace
    if lo not in times or hi not in times:
        return {"status": "HOLD_MISSING_EXACT_WINDOW_ANCHOR"}
    start, end = times.index(lo), times.index(hi)
    nominal = excess = Fraction()
    for j in range(start, end):
        t, u = times[j:j+2]
        a, b = current[j:j+2]
        width, delta = u-t, b-a
        if width > gap_cap:
            return {"status": "HOLD_ORIGINAL_ADJACENCY_GAP", "first_interval_s": list(map(str, (t, u)))}
        if abs(delta) > cap*width:
            return {"status": "HOLD_ANCHORS_CONTRADICT_SLOPE_CAP", "first_interval_s": list(map(str, (t, u)))}
        nominal += width*(a+b)/2
        if cap:
            excess += ((cap*width)**2-delta**2)/(4*cap)
        dwell.budget(nominal, excess)
    # Over each interval the upper extremizer is min(a+cap*s,b+cap*(width-s)),
    # and the lower extremizer is the corresponding max of descending cones.
    # Their excess/deficit from the chord is a triangle of area above. At
    # samples both extremizers meet the anchors, so concatenation is feasible
    # with the same global Lipschitz cap. Zero cap forces a constant trace.
    return {"status": "BOUNDED", "interval_count": end-start,
            "chord_integral_c": str(nominal), "max_abs_excursion_integral_c": str(excess),
            "signed_charge_bounds_c": list(map(str, (nominal-excess, nominal+excess)))}


def audit(receipt, *, expected_policy_sha256):
    fields = {"time_basis", "window_s", "arm_a", "arm_b", "slope_caps_a_per_s"}
    if not isinstance(receipt, dict) or receipt.keys() != fields:
        raise ValueError("invalid paired slope-envelope receipt fields")
    policy = policy_sha256(receipt["slope_caps_a_per_s"])
    if policy != expected_policy_sha256:
        raise ValueError("slope caps differ from external SHA-256 policy")
    if receipt["time_basis"] != dwell.BASIS:
        raise ValueError("shared time coordinate must be established externally")
    window = receipt["window_s"]
    if not isinstance(window, list) or len(window) != 2:
        raise ValueError("expected [start_s, end_s] window")
    lo, hi = map(dwell.number, window)
    if hi <= lo:
        raise ValueError("require strictly positive window length")
    caps = _caps(receipt["slope_caps_a_per_s"])
    arms = {key: _arm(dwell.arm(receipt[key]), lo, hi, cap)
            for key, cap in zip(("arm_a", "arm_b"), caps)}
    result = {"scope": "SIGNED_CHARGE_LIPSCHITZ_ENVELOPE_CONDITIONAL_NOT_ANALOG_VERIFICATION",
              "policy_sha256": policy, "slope_caps_a_per_s": list(map(str, caps)),
              "window_s": list(map(str, (lo, hi))), "arms": arms,
              "b_minus_a_signed_charge_bounds_c": None, "ordering": None, "status": "HOLD"}
    a, b = arms["arm_a"], arms["arm_b"]
    if a["status"] != "BOUNDED" or b["status"] != "BOUNDED":
        return result
    al, ah = map(Fraction, a["signed_charge_bounds_c"])
    bl, bh = map(Fraction, b["signed_charge_bounds_c"])
    low, high = bl-ah, bh-al
    dwell.budget(low, high)
    order = ("B_ALWAYS_HIGHER" if low > 0 else "A_ALWAYS_HIGHER" if high < 0 else
             "ALWAYS_EQUAL" if low == high == 0 else "B_NEVER_LOWER" if low == 0 else
             "A_NEVER_LOWER" if high == 0 else "EITHER_STRICT_ORDER")
    result.update(b_minus_a_signed_charge_bounds_c=list(map(str, (low, high))),
                  ordering=order, status="BOUNDED")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.buffer.read(dwell.MAX_BYTES+1)
        if len(raw) > dwell.MAX_BYTES:
            raise ValueError("receipt exceeds byte cap")
        receipt = json.loads(raw, object_pairs_hook=dwell.unique_fields)
        result = audit(receipt, expected_policy_sha256=args.expected_policy_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        print(f"paired charge slope envelope unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
