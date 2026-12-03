#!/usr/bin/env python3
"""Bound squared mismatch of two current interpolants with one shared B gain.

The recorded time coordinate and original sampling-gap caps must already be
justified. The specified positive B gain is constant over the complete common
window. This does not fit gain, establish instrument calibration, or bound
the unsampled analog signal. CLI receives JSON on stdin.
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


def _policy(gain_b, max_squared_integral_a2s):
    if not isinstance(gain_b, list) or len(gain_b) != 2:
        raise ValueError("expected an exact positive [lower,upper] B gain")
    lo, hi = map(dwell.number, gain_b)
    tol = dwell.number(max_squared_integral_a2s)
    if not 0 < lo <= hi or tol < 0:
        raise ValueError("require ordered positive gain and nonnegative mismatch tolerance")
    return lo, hi, tol


def policy_sha256(gain_b, max_squared_integral_a2s):
    lo, hi, tol = _policy(gain_b, max_squared_integral_a2s)
    return sha256(f"clotho.paired-current-gain.v1\n{lo}\n{hi}\n{tol}\n"
                  .encode("ascii")).hexdigest()


def audit(receipt, *, expected_policy_sha256):
    fields = {"time_basis", "window_s", "arm_a", "arm_b", "gain_b", "max_squared_integral_a2s"}
    if not isinstance(receipt, dict) or receipt.keys() != fields:
        raise ValueError("invalid paired current gain receipt")
    pin = policy_sha256(receipt["gain_b"], receipt["max_squared_integral_a2s"])
    if pin != expected_policy_sha256:
        raise ValueError("gain and tolerance do not match external policy SHA-256")
    gl, gh, tol = _policy(receipt["gain_b"], receipt["max_squared_integral_a2s"])
    if receipt["time_basis"] != dwell.BASIS:
        raise ValueError("shared time coordinate must be established externally")
    bounds = receipt["window_s"]
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("expected [start,end] time bounds")
    lo, hi = map(dwell.number, bounds)
    if lo >= hi:
        raise ValueError("require positive window duration")
    traces = [dwell.arm(receipt[k]) for k in ("arm_a", "arm_b")]
    cuts = sorted({lo, hi} | {t for ts, _, _ in traces for t in ts if lo < t < hi})
    common = Fraction()
    atoms = []
    for left, right in zip(cuts, cuts[1:]):
        a, b = [dwell.span(t, left, right)[1] for t in traces]
        if a is not None and b is not None:
            dt = right-left
            common += dt
            dwell.budget(common)
            atoms.append((dt, a, b))
    complete = common == hi-lo
    mismatch = None
    if complete:
        aa = ab = bb = Fraction()
        for dt, (a0, a1), (b0, b1) in atoms:
            aa += dt*(a0*a0+a0*a1+a1*a1)/3
            ab += dt*(2*a0*b0+a0*b1+a1*b0+2*a1*b1)/6
            bb += dt*(b0*b0+b0*b1+b1*b1)/3
            dwell.budget(aa, ab, bb)

        def cost(g):
            q = (bb*g-2*ab)*g+aa
            dwell.budget(q, g)
            return q

        candidates = {gl, gh}
        if bb:
            vertex = ab/bb
            if gl < vertex < gh:
                candidates.add(vertex)
        low, lg = min((cost(g), g) for g in candidates)
        high, hg = max((cost(g), -g) for g in (gl, gh))
        mismatch = {"squared_integral_bounds_a2s": [str(low), str(high)],
                    "minimum_gain_b": str(lg), "maximum_gain_b": str(-hg),
                    "decision": ("ALL_GAINS_MATCH" if high <= tol else
                                 "NO_GAIN_MATCHES" if low > tol else "GAIN_SENSITIVE")}
    return {"scope": "RECORDED_INTERPOLANT_SHARED_GAIN_NOT_ANALOG_OR_CALIBRATION",
            "policy_sha256": pin, "window_s": [str(lo),str(hi)],
            "gain_b": [str(gl),str(gh)], "max_squared_integral_a2s": str(tol),
            "common_admitted_s": str(common), "complete_window": complete,
            "complete_window_mismatch": mismatch}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.buffer.read(dwell.MAX_BYTES+1)
        if len(raw) > dwell.MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        out = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=dwell.unique_fields),
                    expected_policy_sha256=args.expected_policy_sha256)
    except (ValueError, RecursionError) as e:
        print(f"paired gain audit unavailable: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    result = out["complete_window_mismatch"]
    return int(result is None or result["decision"] != "ALL_GAINS_MATCH")


if __name__ == "__main__":
    raise SystemExit(main())
