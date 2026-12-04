#!/usr/bin/env python3
"""Find the exact B-minus-A boxcar terminal mean contrast under one clock shift.

Fixed windows A and B are in the drive-clock coordinates. A single shift
delta obeys drive time = reference time + delta for both windows. The
terminal waveform is D(t)-R(t-delta) under the declared signed PWL model.
No extrapolation, missing-segment bridging, or per-window realignment.
The result describes the model and a uniform boxcar, not the actual
instrument kernel, interpolation error, synchronization or path drops.
"""
import argparse
from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import MAX_BYTES, number, arm, budget, unique_fields
else:
    from audit_paired_current_dwell import MAX_BYTES, number, arm, budget, unique_fields


def _interval(value, name, positive=False):
    if type(value) is not list or len(value) != 2:
        raise ValueError(f"{name} requires a pair")
    a, b = map(number, value)
    if b < a or (positive and b == a):
        raise ValueError(f"bad {name} interval")
    return a, b


class _Trace:
    def __init__(self, samples, cap):
        self.ts, self.vs, cap = arm({"samples": samples, "max_adjacent_gap_s": cap})
        self.prefix = [Fraction()]
        self.gaps = []
        for t, u, a, b in zip(self.ts, self.ts[1:], self.vs, self.vs[1:]):
            d = u-t
            if d > cap:
                self.gaps.append((t,u))
                area = Fraction()
            else:
                area = d*(a+b)/2
            value = self.prefix[-1]+area
            budget(value)
            self.prefix.append(value)

    def covers(self, a, b):
        return (self.ts[0] <= a <= b <= self.ts[-1] and not any(
            a < u and t < b for t,u in self.gaps))

    def integral_at(self, t):
        j = bisect_right(self.ts, t)-1
        rem = t-self.ts[j]
        if not rem:
            return self.prefix[j]
        value = self.prefix[j] + rem*(self.vs[j] + rem*(
            self.vs[j+1]-self.vs[j])/(2*(self.ts[j+1]-self.ts[j])))
        budget(value)
        return value

    def average(self, a, b):
        return (self.integral_at(b)-self.integral_at(a))/(b-a)


def audit(payload):
    keys = {"drive_samples", "reference_samples", "aperture_a_s", "aperture_b_s",
            "offset_s", "max_adjacent_gap_s"}
    if type(payload) is not dict or payload.keys() != keys:
        raise ValueError("unexpected contrast fields")
    a, b = (_interval(payload[k], k, positive=True) for k in ("aperture_a_s", "aperture_b_s"))
    lo, hi = _interval(payload["offset_s"], "offset")
    cap = payload["max_adjacent_gap_s"]
    drive, ref = (_Trace(payload[k], cap) for k in ("drive_samples","reference_samples"))
    for name, (l,r) in zip(("A","B"), (a,b)):
        if not drive.covers(l,r):
            return {"status":"HOLD","reason":f"drive support or gap failure in {name}"}
        if not ref.covers(l-hi,r-lo):
            return {"status":"HOLD","reason":f"reference swept support or gap failure in {name}"}
    d = drive.average(*b)-drive.average(*a)
    def at(o):
        x = ref.average(b[0]-o,b[1]-o)-ref.average(a[0]-o,a[1]-o)
        budget(x)
        return x
    # Reference integrals are quadratic between these knots. Use normalized
    # coordinates and three samples to recover each exact quadratic.
    endpoints = set(a+b)
    cuts = sorted({lo,hi} | {s-t for s in endpoints for t in ref.ts if lo < s-t < hi})
    boundary_values = [(at(x),x) for x in cuts]
    values = boundary_values.copy()
    for left,right in zip(boundary_values,boundary_values[1:]):
        fl,l = left
        fr,r = right
        fm = at((l+r)/2)
        q = 2*(fl+fr-2*fm)
        p = fr-fl-q
        if q:
            u = -p/(2*q)
            if 0 < u < 1:
                x = l+u*(r-l)
                budget(x)
                values.append((at(x),x))
    low, at_low = min(values)
    high, neg_at_high = max((value,-x) for value,x in values)
    result = d-high,d-low
    budget(d,*result)
    return {"status":"BOUNDED","scope":"PWL_BOXCAR_SHARED_SHIFT_MODEL_ONLY",
            "contrast_b_minus_a_v":list(map(str,result)),
            "offset_witness_s":[str(-neg_at_high),str(at_low)],
            "drive_contrast_v":str(d),"reference_contrast_v":[str(low),str(high)]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--expected-sha256", required=True)
    args = p.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            raw = f.read(MAX_BYTES+1)
        if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != args.expected_sha256:
            raise ValueError("receipt size or external SHA-256 mismatch")
        out = audit(json.loads(raw.decode(),object_pairs_hook=unique_fields))
    except (OSError,ValueError,ArithmeticError,RecursionError) as exc:
        out = {"status":"HOLD","reason":str(exc)}
    print(json.dumps(out,sort_keys=True))
    return 0 if out["status"] == "BOUNDED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
