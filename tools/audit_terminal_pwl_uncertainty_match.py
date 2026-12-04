#!/usr/bin/env python3
"""Compare two signed voltage tubes on an independently established common clock.

Each observed trace supplies ordered {"t_s": t, "voltage_v": [lo,hi]}
knots. Both enclosing limits are piecewise linear on segments complying with
the original gap cap. Bounds are over arbitrary continuous in-tube
selections, with no cross-sample or between-trace restrictions beyond those
tubes. They are not bounds inferred from unsupported analog behavior.

The nearest feasible difference to zero is continuous and jointly attains
both lower metrics. The upper sup norm is attained; the upper L1 is a sharp
supremum, not necessarily attained if the farther sign changes. Continuity
allows arbitrarily small transition regions there. A pair of tight radii is
not evidence that two waveforms have the same underlying channel error.
"""
import argparse
from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import number, unique_fields, budget
else:
    from audit_paired_current_dwell import number, unique_fields, budget

MAX_BYTES = 1_800_000
MAX_KNOTS = 10000
ZERO = Fraction()


def _bounds(raw):
    if type(raw) is not list or len(raw) != 2:
        raise ValueError("expected two endpoints for closed interval")
    lo, hi = map(number, raw)
    if lo > hi:
        raise ValueError("closed interval is reversed")
    return lo, hi


class _Tube:
    def __init__(self, rows, cap):
        if type(rows) is not list or not 2 <= len(rows) <= MAX_KNOTS or cap <= 0:
            raise ValueError("tube requires bounded nonempty segments and positive gap cap")
        self.cap = cap
        self.ts, self.vs = [], []
        for row in rows:
            if type(row) is not dict or row.keys() != {"t_s", "voltage_v"}:
                raise ValueError("invalid tube knot")
            self.ts.append(number(row["t_s"]))
            self.vs.append(_bounds(row["voltage_v"]))
        if any(a >= b for a, b in zip(self.ts, self.ts[1:])):
            raise ValueError("tube times must strictly increase")

    def piece(self, a, b):
        j = bisect_right(self.ts, a) - 1
        if j < 0 or j + 1 == len(self.ts):
            return None
        t, u = self.ts[j:j+2]
        if b > u or u - t > self.cap:
            return None
        left, right = self.vs[j:j+2]
        return tuple(tuple(v+(x-t)*(w-v)/(u-t) for v, w in zip(left, right))
                     for x in (a, b))


def _envelope(lines, width):
    # Here each tuple is the value of one candidate affine function at
    # normalized u=0 and 1. The maximum is convex and linear between cuts.
    cuts = {ZERO, Fraction(1)}
    for i, (l, r) in enumerate(lines):
        for x, y in lines[:i]:
            dl, dr = l-x, r-y
            if dl * dr < 0:
                cuts.add(dl/(dl-dr))
    xs = sorted(cuts)
    ys = [max(l+(r-l)*t for l, r in lines) for t in xs]
    return max(ys), width*sum((b-a)*(p+q)/2
                              for a,b,p,q in zip(xs,xs[1:],ys,ys[1:]))


def audit(payload):
    fields = {"observed_a","observed_b","window_s","max_gap_a_s","max_gap_b_s",
              "max_linf_v","max_abs_integral_vs"}
    if type(payload) is not dict or payload.keys() != fields:
        raise ValueError("unexpected or missing uncertainty-match fields")
    start, stop = _bounds(payload["window_s"])
    caps = [number(payload[f"max_gap_{role}_s"]) for role in "ab"]
    tolerances = tuple(number(payload[key]) for key in ("max_linf_v","max_abs_integral_vs"))
    if start >= stop or min(tolerances) < 0:
        raise ValueError("positive-duration window and nonnegative tolerances required")
    a,b = [_Tube(payload[f"observed_{role}"], c) for role,c in zip("ab",caps)]
    xs = sorted({start,stop} | {x for x in a.ts+b.ts if start < x < stop})
    admitted = ZERO
    low_peak = high_peak = low_area = high_area = ZERO
    for lo,hi in zip(xs,xs[1:]):
        pa,pb = a.piece(lo,hi),b.piece(lo,hi)
        if pa is None or pb is None:
            continue
        width = hi-lo
        admitted += width
        (al,ah),(bl,bh) = tuple((u[0]-v[1],u[1]-v[0]) for u,v in zip(pa,pb))
        lower = _envelope(((ZERO,ZERO),(al,bl),(-ah,-bh)),width)
        upper = _envelope(((ZERO,ZERO),(-al,-bl),(ah,bh)),width)
        low_peak = max(low_peak,lower[0])
        high_peak = max(high_peak,upper[0])
        low_area += lower[1]
        high_area += upper[1]
        budget(admitted,low_peak,high_peak,low_area,high_area)
    out = {"scope":"DECLARED_COMMON_CLOCK_PWL_TUBES_UNRESTRICTED_CONTINUOUS_SELECTIONS",
           "admitted_s":str(admitted),"required_s":str(stop-start)}
    if admitted != stop-start:
        return {**out,"status":"HOLD","reason":"INCOMPLETE_COMMON_SUPPORT",
                "linf_v":None,"abs_integral_vs":None}
    below = low_peak <= tolerances[0] and low_area <= tolerances[1]
    robust = high_peak <= tolerances[0] and high_area <= tolerances[1]
    return {**out,"status":"PASS" if robust else "HOLD" if below else "FAIL",
            "linf_v":list(map(str,(low_peak,high_peak))),
            "abs_integral_vs":list(map(str,(low_area,high_area)))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--expected-sha256",required=True)
    args = p.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            raw = f.read(MAX_BYTES+1)
        if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != args.expected_sha256:
            raise ValueError("receipt size or externally pinned digest mismatch")
        out = audit(json.loads(raw.decode(),object_pairs_hook=unique_fields))
    except (OSError,ValueError,ArithmeticError,RecursionError) as exc:
        out = {"status":"HOLD","reason":str(exc)}
    print(json.dumps(out,sort_keys=True))
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
