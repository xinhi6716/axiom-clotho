#!/usr/bin/env python3
"""Sharp signed energy even through an affine voltage zero between current anchors.

On each original current adjacency, voltage must be affine across all known
voltage knots. The optimal current slope is selected by a threshold on the
primitive of voltage, with its duration fixed by the actual current anchors.
Both extrema are realizable under the stated Lipschitz model. They do not
validate analog energy or hardware safety.
"""
import argparse
from bisect import bisect_left, bisect_right
from fractions import Fraction
import json
import sys

if __package__:
    from . import audit_paired_current_dwell as dwell
    from . import audit_paired_voltage_slew_energy as previous
else:
    import audit_paired_current_dwell as dwell
    import audit_paired_voltage_slew_energy as previous


def _maximum(width, current_l, current_r, v0, v1, cap):
    # F(t)=v0*t+s*t*t/2, with t restarted at zero. Integrate by parts:
    # E=current_r*F(width) - integral(F*I'). For max E set I'=+cap on
    # the lowest-F set of length q and -cap elsewhere. Any alternate
    # slope arrangement has integral >= this by subtracting the boundary
    # F level and comparing the signs of the pointwise differences.
    s = (v1-v0)/width
    full = v0*width**2/2+s*width**3/6
    term = current_r*width*(v0+v1)/2
    if not cap:
        return term
    q = (width+(current_r-current_l)/cap)/2

    def primitive(t):
        return v0*t*t/2+s*t**3/6

    def window(length):
        start = min(max(Fraction(), -v0/s-length/2), width-length)
        return primitive(start+length)-primitive(start)

    if s > 0:  # F convex: nearest points to its vertex.
        lowest = window(q)
    elif s < 0:  # F concave: outside the highest interval.
        lowest = full-window(width-q)
    elif v0 >= 0:  # F affine monotone (ties if flat).
        lowest = primitive(q)
    else:
        lowest = full-primitive(width-q)
    return term+cap*(full-2*lowest)


def _arm(item, lo, hi, cap):
    if not isinstance(item, dict) or item.keys() != {"current", "voltage"}:
        raise ValueError("each arm needs current and voltage traces")
    it, current, igap = dwell.arm(item["current"])
    vt, volts, vgap = dwell.arm(item["voltage"])
    if not all(t in ts for ts in (it, vt) for t in (lo, hi)):
        return {"status": "HOLD_MISSING_EXACT_WINDOW_ANCHOR"}
    i0, i1 = it.index(lo), it.index(hi)
    v0, v1 = vt.index(lo), vt.index(hi)
    for j in range(v0, v1):
        if vt[j+1]-vt[j] > vgap:
            return {"status": "HOLD_ORIGINAL_VOLTAGE_GAP",
                    "first_interval_s": list(map(str, vt[j:j+2]))}
    low = high = nominal = Fraction()
    sign_crossings = 0
    for j in range(i0, i1):
        a, b = it[j:j+2]
        x, y = current[j:j+2]
        width = b-a

        def hold(reason):
            return {"status": reason, "first_interval_s": list(map(str, (a,b)))}

        if width > igap:
            return hold("HOLD_ORIGINAL_CURRENT_GAP")
        if abs(y-x) > cap*width:
            return hold("HOLD_ANCHORS_CONTRADICT_SLEW_CAP")
        left, right = (previous._pwl(t, vt, volts) for t in (a,b))
        for k in range(bisect_right(vt, a), bisect_left(vt, b)):
            if volts[k]*width != (b-vt[k])*left+(vt[k]-a)*right:
                return hold("HOLD_VOLTAGE_NOT_AFFINE_ON_CURRENT_ADJACENCY")
        low -= _maximum(width,x,y,-left,-right,cap)
        high += _maximum(width,x,y,left,right,cap)
        nominal += previous._product(width,left,right,x,y)
        sign_crossings += left*right < 0
        dwell.budget(low, high, nominal)
    return {"status": "BOUNDED", "current_interval_count": i1-i0,
            "strict_voltage_crossing_count": sign_crossings,
            "signed_energy_bounds_j": list(map(str, (low,high))),
            "current_chord_energy_j": str(nominal)}


def audit(receipt, *, expected_policy_sha256):
    fields = {"time_basis", "window_s", "arm_a", "arm_b", "slope_caps_a_per_s"}
    if not isinstance(receipt, dict) or receipt.keys() != fields:
        raise ValueError("invalid paired affine-voltage energy receipt fields")
    caps = receipt["slope_caps_a_per_s"]
    policy = previous.policy_sha256(caps)
    if policy != expected_policy_sha256:
        raise ValueError("current slope caps differ from external SHA-256 policy")
    if receipt["time_basis"] != dwell.BASIS:
        raise ValueError("shared time coordinate must be established externally")
    window = receipt["window_s"]
    if not isinstance(window, list) or len(window) != 2:
        raise ValueError("expected [start_s, end_s] window")
    lo, hi = map(dwell.number, window)
    if lo >= hi:
        raise ValueError("require strictly positive window length")
    arms = {k: _arm(receipt[k], lo, hi, cap)
            for k, cap in zip(("arm_a", "arm_b"), previous._caps(caps))}
    result = {"scope": "SHARP_AFFINE_VOLTAGE_SLEW_CURRENT_CONDITIONAL",
              "policy_sha256": policy, "window_s": list(map(str,(lo,hi))),
              "arms": arms, "status": "HOLD", "b_minus_a_signed_energy_bounds_j": None}
    a,b = arms["arm_a"],arms["arm_b"]
    if a["status"] == b["status"] == "BOUNDED":
        al,ah = map(Fraction,a["signed_energy_bounds_j"])
        bl,bh = map(Fraction,b["signed_energy_bounds_j"])
        low,high = bl-ah,bh-al
        dwell.budget(low,high)
        result.update(status="BOUNDED",b_minus_a_signed_energy_bounds_j=list(map(str,(low,high))))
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
        parser.exit(2, f"affine voltage-slew energy unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
