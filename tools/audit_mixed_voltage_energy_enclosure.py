#!/usr/bin/env python3
"""Conditional paired energy enclosure for PWL voltage of either polarity.

Use the exact observed current anchors and the externally pinned slope caps
to bound current pointwise. This imposes no new current observation at a
voltage crossing. If polarity changes inside an original current adjacency,
the pointwise extremizers may not glue to an attainable current trajectory.
The resulting outer enclosure need not be sharp; the chord is a separate,
attainable comparator under the stated model. Not analog/safety validation.
"""
import argparse
from bisect import bisect_left, bisect_right
from fractions import Fraction
import json
import sys

if __package__:
    from . import audit_paired_voltage_slew_energy as sharp
else:
    import audit_paired_voltage_slew_energy as sharp

dwell = sharp.dwell
policy_sha256 = sharp.policy_sha256


def _arm(item, lo, hi, cap):
    if not isinstance(item, dict) or item.keys() != {"current", "voltage"}:
        raise ValueError("each arm needs current and voltage traces")
    it, currents, igap = dwell.arm(item["current"])
    vt, volts, vgap = dwell.arm(item["voltage"])
    if not all(t in ts for ts in (it, vt) for t in (lo, hi)):
        return {"status": "HOLD_MISSING_EXACT_WINDOW_ANCHOR"}
    i0, i1 = it.index(lo), it.index(hi)
    v0, v1 = vt.index(lo), vt.index(hi)
    for j in range(v0, v1):
        if vt[j+1]-vt[j] > vgap:
            return {"status": "HOLD_ORIGINAL_VOLTAGE_GAP",
                    "first_interval_s": list(map(str, vt[j:j+2]))}
    low = high = chord = Fraction()
    mixed = 0
    for j in range(i0, i1):
        a, b = it[j:j+2]
        x, y = currents[j:j+2]
        dt = b-a
        interval = list(map(str, (a, b)))
        if dt > igap:
            return {"status": "HOLD_ORIGINAL_CURRENT_GAP", "first_interval_s": interval}
        if abs(x-y) > cap*dt:
            return {"status": "HOLD_ANCHORS_CONTRADICT_SLEW_CAP", "first_interval_s": interval}
        knots = [a, *vt[bisect_right(vt, a):bisect_left(vt, b)], b]
        vs = [sharp._pwl(t, vt, volts) for t in knots]
        mixed += int(min(vs) < 0 < max(vs))
        cuts = set(knots)
        for l, r, u, v in zip(knots, knots[1:], vs, vs[1:]):
            if (u < 0 < v) or (v < 0 < u):
                cuts.add(l-u*(r-l)/(v-u))
        if cap:
            cuts.update(((a+b)/2+(y-x)/(2*cap), (a+b)/2+(x-y)/(2*cap)))
        ts = sorted(cuts)

        def values(t):
            d = t-a
            return (sharp._pwl(t, vt, volts),
                    max(x-cap*d, y-cap*(b-t)),
                    min(x+cap*d, y+cap*(b-t)),
                    x+(y-x)*d/dt)

        p = values(ts[0])
        for l, r in zip(ts, ts[1:]):
            q = values(r)
            below = sharp._product(r-l, p[0], q[0], p[1], q[1])
            above = sharp._product(r-l, p[0], q[0], p[2], q[2])
            low += min(below, above)
            high += max(below, above)
            chord += sharp._product(r-l, p[0], q[0], p[3], q[3])
            dwell.budget(low, high, chord)
            p = q
    return {"status": "BOUNDED", "current_interval_count": i1-i0,
            "mixed_polarity_current_interval_count": mixed,
            "signed_energy_enclosure_j": list(map(str, (low, high))),
            "current_chord_energy_j": str(chord)}


def audit(receipt, *, expected_policy_sha256):
    fields = {"time_basis", "window_s", "arm_a", "arm_b", "slope_caps_a_per_s"}
    if not isinstance(receipt, dict) or receipt.keys() != fields:
        raise ValueError("invalid paired energy receipt fields")
    caps = receipt["slope_caps_a_per_s"]
    policy = policy_sha256(caps)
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
            for k, cap in zip(("arm_a", "arm_b"), sharp._caps(caps))}
    out = {"scope": "CONDITIONAL_PWL_VOLTAGE_SLEW_CURRENT_NOT_ANALOG_VALIDATION",
           "policy_sha256": policy, "window_s": list(map(str, (lo, hi))),
           "arms": arms, "status": "HOLD", "bound_kind": None,
           "b_minus_a_signed_energy_enclosure_j": None,
           "b_minus_a_attainable_chord_energy_j": None}
    a, b = arms["arm_a"], arms["arm_b"]
    if a["status"] == b["status"] == "BOUNDED":
        al, ah = map(Fraction, a["signed_energy_enclosure_j"])
        bl, bh = map(Fraction, b["signed_energy_enclosure_j"])
        lower, upper = bl-ah, bh-al
        chord = Fraction(b["current_chord_energy_j"])-Fraction(a["current_chord_energy_j"])
        dwell.budget(lower, upper, chord)
        mixed = (a["mixed_polarity_current_interval_count"]
                 + b["mixed_polarity_current_interval_count"])
        out.update(status="BOUNDED",
                   bound_kind=("POINTWISE_OUTER_NOT_CERTIFIED_SHARP" if mixed
                               else "SHARP_UNDER_STATED_MODEL"),
                   b_minus_a_signed_energy_enclosure_j=list(map(str, (lower, upper))),
                   b_minus_a_attainable_chord_energy_j=str(chord))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.buffer.read(dwell.MAX_BYTES+1)
        if len(raw) > dwell.MAX_BYTES:
            raise ValueError("receipt exceeds byte cap")
        result = audit(json.loads(raw, object_pairs_hook=dwell.unique_fields),
                       expected_policy_sha256=args.expected_policy_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        print(f"mixed voltage energy enclosure unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
