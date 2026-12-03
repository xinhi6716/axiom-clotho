#!/usr/bin/env python3
"""Sharp signed energy bounds for exact recorded PWL voltage and slew-bounded current.

Each arm has independent feasible currents on an externally synchronized
window with exact current and voltage boundary anchors. A current interval
where the recorded voltage takes both signs is withheld; current must not be
re-anchored at voltage zeros inferred by interpolation. Bounds are conditional
on the stated signal model, not analog energy, bandwidth, or hardware safety.
"""
import argparse
from bisect import bisect_left, bisect_right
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
        raise ValueError("need two exact current slope caps")
    caps = tuple(map(dwell.number, values))
    if min(caps) < 0:
        raise ValueError("slope caps must be nonnegative")
    return caps


def policy_sha256(caps):
    data = "\n".join(map(str, ("clotho.paired-voltage-slew-energy.v1", *_caps(caps), "")))
    return sha256(data.encode("ascii")).hexdigest()


def _pwl(x, times, samples):
    j = min(len(times)-2, bisect_right(times, x)-1)
    return samples[j] + (x-times[j])*(samples[j+1]-samples[j])/(times[j+1]-times[j])


def _product(width, a, b, u, v):
    """Exact integral of the product of two affine interpolants."""
    return width*(2*a*u+a*v+b*u+2*b*v)/6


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
    lower = upper = nominal = Fraction()
    for j in range(i0, i1):
        a, b = it[j:j+2]
        x, y = currents[j:j+2]
        width = b-a
        if width > igap:
            return {"status": "HOLD_ORIGINAL_CURRENT_GAP",
                    "first_interval_s": list(map(str, (a, b)))}
        if abs(x-y) > cap*width:
            return {"status": "HOLD_ANCHORS_CONTRADICT_SLEW_CAP",
                    "first_interval_s": list(map(str, (a, b)))}
        cuts = {a, b, *vt[bisect_right(vt, a):bisect_left(vt, b)]}
        vv = [_pwl(t, vt, volts) for t in cuts]
        pos, neg = max(vv) > 0, min(vv) < 0
        if pos and neg:
            return {"status": "HOLD_VOLTAGE_CHANGES_SIGN_WITHIN_CURRENT_ADJACENCY",
                    "first_interval_s": list(map(str, (a, b)))}
        if cap:
            # The two envelopes are k-Lipschitz and glue at exact anchors.
            # Voltage sign selects which envelope extremizes signed energy.
            # Different selections across intervals glue at observed current
            # anchors with the same slew bound by the triangle inequality.
            # Split at both cone intersections and every original voltage knot.
            mid = (a+b)/2
            cuts.update((mid+(y-x)/(2*cap), mid+(x-y)/(2*cap)))
        ts = sorted(cuts)

        def at(t):
            left, right = t-a, b-t
            low = max(x-cap*left, y-cap*right)
            high = min(x+cap*left, y+cap*right)
            return low, high, x+(y-x)*left/width, _pwl(t, vt, volts)

        p = at(ts[0])
        for l, r in zip(ts, ts[1:]):
            q = at(r)
            elo = _product(r-l, p[3], q[3], p[0], q[0])
            ehi = _product(r-l, p[3], q[3], p[1], q[1])
            lower += ehi if neg else elo
            upper += elo if neg else ehi
            nominal += _product(r-l, p[3], q[3], p[2], q[2])
            dwell.budget(lower, upper, nominal)
            p = q
    return {"status": "BOUNDED", "current_interval_count": i1-i0,
            "signed_energy_bounds_j": list(map(str, (lower, upper))),
            "current_chord_energy_j": str(nominal)}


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
            for k, cap in zip(("arm_a", "arm_b"), _caps(caps))}
    result = {"scope": "EXACT_PWL_VOLTAGE_SLEW_CURRENT_CONDITIONAL_NOT_ANALOG_VALIDATION",
              "policy_sha256": policy, "window_s": list(map(str, (lo, hi))),
              "arms": arms, "status": "HOLD", "b_minus_a_signed_energy_bounds_j": None}
    a, b = arms["arm_a"], arms["arm_b"]
    if a["status"] == b["status"] == "BOUNDED":
        al, ah = map(Fraction, a["signed_energy_bounds_j"])
        bl, bh = map(Fraction, b["signed_energy_bounds_j"])
        low, high = bl-ah, bh-al
        dwell.budget(low, high)
        result.update(status="BOUNDED", b_minus_a_signed_energy_bounds_j=list(map(str, (low, high))))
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
        print(f"paired voltage-slew energy unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
