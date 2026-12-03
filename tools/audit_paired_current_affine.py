#!/usr/bin/env python3
"""Audit recorded current mismatch under one shared gain and DC offset.

One pair (g, c) transforms every candidate sample to g*B+c. Neither the
common time basis nor the calibration rectangle is verified by this result.
Exact affine interpolation within each arm's original sampling cap only;
the policy pin does not attest waveform bytes or the continuous analog signal.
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


def _interval(values, name):
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"expected [lower,upper] for {name}")
    lo, hi = map(dwell.number, values)
    if lo > hi:
        raise ValueError(f"unordered {name} bounds")
    return lo, hi


def _policy(gain_b, offset_b_a, max_squared_integral_a2s):
    gl, gh = _interval(gain_b, "B gain")
    cl, ch = _interval(offset_b_a, "B offset")
    t = dwell.number(max_squared_integral_a2s)
    if gl <= 0 or t < 0:
        raise ValueError("require positive gain and nonnegative mismatch tolerance")
    return gl, gh, cl, ch, t


def policy_sha256(gain_b, offset_b_a, max_squared_integral_a2s):
    policy = _policy(gain_b, offset_b_a, max_squared_integral_a2s)
    canonical = "\n".join(map(str, ("clotho.paired-current-affine.v1", *policy, "")))
    return sha256(canonical.encode("ascii")).hexdigest()


def _mismatch(atoms, duration, gl, gh, cl, ch, tol):
    ia = ib = aa = ab = bb = Fraction()
    for dt, (a0, a1), (b0, b1) in atoms:
        ia += dt*(a0+a1)/2
        ib += dt*(b0+b1)/2
        aa += dt*(a0*a0+a0*a1+a1*a1)/3
        ab += dt*(2*a0*b0+a0*b1+a1*b0+2*a1*b1)/6
        bb += dt*(b0*b0+b0*b1+b1*b1)/3
        dwell.budget(ia, ib, aa, ab, bb)

    def cost(g, c):
        q = aa-2*g*ab-2*c*ia+g*g*bb+2*g*c*ib+c*c*duration
        dwell.budget(q, g, c)
        return q

    def clip(x, lo, hi):
        return max(lo, min(x, hi))

    corners = {(g, c) for g in (gl, gh) for c in (cl, ch)}
    candidates = corners | {(g, clip((ia-g*ib)/duration, cl, ch)) for g in (gl, gh)}
    if bb:
        candidates |= {(clip((ab-c*ib)/bb, gl, gh), c) for c in (cl, ch)}
    det = bb*duration-ib*ib
    dwell.budget(det)
    if det:
        g, c = (duration*ab-ib*ia)/det, (bb*ia-ib*ab)/det
        dwell.budget(g, c)
        if gl <= g <= gh and cl <= c <= ch:
            candidates.add((g, c))
    # Convex quadratic: max is attained at a corner. For singular Hessian
    # any interior stationary point lies on a line of minima reaching an
    # edge, so the edge candidates suffice even with constant/zero B.
    low, lg, lc = min((cost(g,c), g, c) for g,c in candidates)
    high, hg, hc = max((cost(g,c), -g, -c) for g,c in corners)
    return {
        "squared_integral_bounds_a2s": [str(low), str(high)],
        "minimum_calibration": [str(lg), str(lc)],
        "maximum_calibration": [str(-hg), str(-hc)],
        "decision": ("ALL_CALIBRATIONS_MATCH" if high <= tol else
                     "NO_CALIBRATION_MATCHES" if low > tol else "CALIBRATION_SENSITIVE"),
    }


def audit(receipt, *, expected_policy_sha256):
    keys = {"time_basis", "window_s", "arm_a", "arm_b", "gain_b", "offset_b_a",
            "max_squared_integral_a2s"}
    if not isinstance(receipt, dict) or receipt.keys() != keys:
        raise ValueError("invalid paired current affine receipt fields")
    inputs = [receipt[k] for k in ("gain_b", "offset_b_a", "max_squared_integral_a2s")]
    pin = policy_sha256(*inputs)
    if pin != expected_policy_sha256:
        raise ValueError("gain, offset and tolerance do not match external policy SHA-256")
    gl, gh, cl, ch, tol = _policy(*inputs)
    if receipt["time_basis"] != dwell.BASIS:
        raise ValueError("shared time coordinate must be established externally")
    lo, hi = _interval(receipt["window_s"], "time window")
    if lo == hi:
        raise ValueError("require positive window duration")
    traces = [dwell.arm(receipt[k]) for k in ("arm_a", "arm_b")]
    cuts = sorted({lo,hi} | {t for ts, _, _ in traces for t in ts if lo < t < hi})
    common, atoms = Fraction(), []
    for left, right in zip(cuts, cuts[1:]):
        a, b = [dwell.span(tr, left, right)[1] for tr in traces]
        if a is not None and b is not None:
            common += right-left
            dwell.budget(common)
            atoms.append((right-left,a,b))
    complete = common == hi-lo
    return {"scope": "RECORDED_INTERPOLANT_SHARED_GAIN_OFFSET_NOT_ANALOG_OR_CALIBRATION",
            "policy_sha256": pin, "window_s": [str(lo),str(hi)],
            "gain_b": [str(gl),str(gh)], "offset_b_a": [str(cl),str(ch)],
            "max_squared_integral_a2s": str(tol), "common_admitted_s": str(common),
            "complete_window": complete,
            "complete_window_mismatch": (_mismatch(atoms, common, gl, gh, cl, ch, tol)
                                         if complete else None)}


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
    except (ValueError, RecursionError) as exc:
        print(f"paired affine audit unavailable: {exc}",file=sys.stderr)
        return 2
    print(json.dumps(out,sort_keys=True))
    result = out["complete_window_mismatch"]
    return int(result is None or result["decision"] != "ALL_CALIBRATIONS_MATCH")


if __name__ == "__main__":
    raise SystemExit(main())
