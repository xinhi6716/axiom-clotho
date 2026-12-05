#!/usr/bin/env python3
"""Find the exact B-minus-A boxcar terminal mean contrast under one clock shift.

Fixed windows A and B are in the drive-clock coordinates. A single shift
delta obeys drive time = reference time + delta for both windows. The
terminal waveform is D(t)-R(t-delta) under the declared signed PWL model.
No extrapolation, missing-segment bridging, or per-window realignment.
Supply offset_s for a closed interval, or offset_regions_s for an externally
justified, sorted union of separated closed intervals (including points).
Each permitted region must be fully covered, but excluded offsets need not
be. Only the contrast extrema are returned, not its disconnected image.
The result describes the model and a uniform boxcar, not the actual
instrument kernel, interpolation error, or synchronization. An optional
explicit model adds signed current I(t-delta) in amperes on the same
declared reference clock. The terminal model subtracts R*I, where one
positive, time-invariant R (ohms) is shared across both windows; its bound
and delta form a Cartesian box. The current trace participates in the
same offset optimization, not a separately projected voltage drop.
Use max_adjacent_gaps_s for independently declared per-trace gap caps if
channels have different acquisition cadences, or max_adjacent_gap_s for
one common cap. Neither matching timestamps nor this audit establishes physical alignment,
wiring polarity, or that real path drop follows a resistor law.
"""
import argparse
from bisect import bisect_left, bisect_right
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


BURDEN_MODEL = "DECLARED_SIGNED_REFERENCE_CLOCK_CURRENT_TIMES_SHARED_RESISTANCE"


def _extrema(at, cuts):
    # Each boxcar contrast is piecewise quadratic in the single offset.
    boundary_values = [(at(x), x) for x in cuts]
    candidates = boundary_values.copy()
    for (fl, l), (fr, r) in zip(boundary_values, boundary_values[1:]):
        fm = at((l+r)/2)
        q = 2*(fl+fr-2*fm)
        p = fr-fl-q
        if q:
            u = -p/(2*q)
            if 0 < u < 1:
                x = l+u*(r-l)
                budget(x)
                candidates.append((at(x), x))
    low, at_low = min(candidates)
    high, neg_at_high = max((value, -x) for value, x in candidates)
    return (low, at_low), (high, -neg_at_high)


MAX_OFFSET_REGIONS = 128


def _regions(payload):
    if "offset_s" in payload:
        return [_interval(payload["offset_s"], "offset")]
    values = payload["offset_regions_s"]
    if type(values) is not list or not 1 <= len(values) <= MAX_OFFSET_REGIONS:
        raise ValueError("need 1 to 128 closed offset regions")
    regions = [_interval(value, "offset region") for value in values]
    if any(hi >= lo for (_, hi), (lo, _) in zip(regions, regions[1:])):
        raise ValueError("closed offset regions must be sorted and separated")
    return regions


def _union_extrema(at, cuts_by_region):
    extrema = [_extrema(at, cuts) for cuts in cuts_by_region]
    return (min(low for low, _ in extrema),
            min((high for _, high in extrema), key=lambda pair: (-pair[0], pair[1])))


def _gap_caps(payload):
    roles = {"drive", "reference"}
    if "series_burden" in payload:
        roles.add("current")
    if "max_adjacent_gap_s" in payload:
        return {role: payload["max_adjacent_gap_s"] for role in roles}
    caps = payload["max_adjacent_gaps_s"]
    if type(caps) is not dict or caps.keys() != roles:
        raise ValueError("per-trace gap caps must name exactly the active traces")
    if any(number(value) <= 0 for value in caps.values()):
        raise ValueError("per-trace gap caps must be positive")
    return caps


def audit(payload):
    keys = {"drive_samples", "reference_samples", "aperture_a_s", "aperture_b_s"}
    if type(payload) is not dict:
        raise ValueError("unexpected contrast fields")
    offsets = payload.keys() & {"offset_s", "offset_regions_s"}
    gap_fields = payload.keys() & {"max_adjacent_gap_s", "max_adjacent_gaps_s"}
    if (len(offsets) != 1 or len(gap_fields) != 1 or
        payload.keys() - offsets - gap_fields not in (keys, keys | {"series_burden"})):
        raise ValueError("unexpected contrast fields")
    a, b = (_interval(payload[k], k, positive=True) for k in ("aperture_a_s", "aperture_b_s"))
    regions = _regions(payload)
    caps = _gap_caps(payload)
    drive, ref = (_Trace(payload[f"{role}_samples"], caps[role])
                  for role in ("drive", "reference"))
    current = None
    if "series_burden" in payload:
        burden = payload["series_burden"]
        if (type(burden) is not dict or
            burden.keys() != {"model", "reference_clock_current_samples_a", "resistance_ohm"} or
            burden["model"] != BURDEN_MODEL):
            raise ValueError("expected declared signed reference-clock series burden model")
        resistance = _interval(burden["resistance_ohm"], "series resistance")
        if resistance[0] <= 0:
            raise ValueError("series resistance must be positive")
        current = _Trace(burden["reference_clock_current_samples_a"], caps["current"])
    for name, (l,r) in zip(("A","B"), (a,b)):
        if not drive.covers(l,r):
            return {"status":"HOLD","reason":f"drive support or gap failure in {name}"}
        for i, (lo, hi) in enumerate(regions, 1):
            for trace, label in ((ref, "reference"), (current, "current")):
                if trace is not None and not trace.covers(l-hi, r-lo):
                    suffix = f" for offset region {i}" if "offset_regions_s" in payload else ""
                    return {"status":"HOLD","reason":
                            f"{label} swept support or gap failure in {name}{suffix}"}
    d = drive.average(*b)-drive.average(*a)

    def difference(trace, offset):
        x = trace.average(b[0]-offset,b[1]-offset)-trace.average(a[0]-offset,a[1]-offset)
        budget(x)
        return x

    def knots(traces):
        out = []
        for lo, hi in regions:
            cuts = {lo, hi}
            for s in a+b:
                for trace in traces:
                    ts = trace.ts
                    cuts.update(s-t for t in ts[bisect_right(ts, s-hi):bisect_left(ts, s-lo)])
            out.append(sorted(cuts))
        return out

    (low, at_low), (high, at_high) = _union_extrema(lambda o: difference(ref, o), knots([ref]))
    extra = {}
    scope = "PWL_BOXCAR_SHARED_SHIFT_MODEL_ONLY"
    if current is not None:
        cuts = knots([ref, current])
        # For every fixed offset the objective is affine in resistance.
        # Both global extremes therefore occur at resistance endpoints.
        minima, maxima = [], []
        for r in sorted(set(resistance)):
            def combined(o):
                x = difference(ref, o) + r*difference(current, o)
                budget(x)
                return x
            lower, upper = _union_extrema(combined, cuts)
            minima.append((*lower, r))
            maxima.append((*upper, r))
        sum_low, at_low, r_at_low = min(minima)
        sum_high, at_high, r_at_high = min(maxima, key=lambda x: (-x[0], x[1], x[2]))
        result = d-sum_high, d-sum_low
        scope = "PWL_BOXCAR_SHARED_SHIFT_AND_SIGNED_SHARED_SERIES_RESISTOR"
        extra = {"resistance_witness_ohm":[str(r_at_high),str(r_at_low)],
                 "reference_plus_burden_contrast_v":[str(sum_low),str(sum_high)]}
    else:
        result = d-high,d-low
    if "offset_regions_s" in payload:
        extra["evaluated_offset_regions_s"] = [[str(lo), str(hi)] for lo, hi in regions]
    if "max_adjacent_gaps_s" in payload:
        extra["evaluated_max_adjacent_gaps_s"] = {role: str(number(cap))
                                                 for role, cap in caps.items()}
    budget(d,*result)
    return {"status":"BOUNDED","scope":scope,
            "contrast_b_minus_a_v":list(map(str,result)),
            "offset_witness_s":[str(at_high),str(at_low)],
            "drive_contrast_v":str(d),"reference_contrast_v":[str(low),str(high)],**extra}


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
