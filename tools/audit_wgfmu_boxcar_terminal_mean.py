#!/usr/bin/env python3
"""Bound one attained terminal boxcar mean under a common clock translation.

Use separate calibrated node traces in seconds and volts, each [[time,value],
...]. The reference clock is mapped to the drive clock as t_drive=t_ref+δ,
where δ belongs to the supplied closed offset_s interval. aperture_s is a
fixed positive duration in the drive clock. Each original interpolated
segment must satisfy max_adjacent_gap_s; if any admissible δ would require
extrapolation or cross a gap, the whole requested comparison is HOLD.

These extrema are sharp for the stated exact piecewise-linear traces, constant
translation, and boxcar average. This does not synchronize instruments,
establish interpolation between real samples, or infer the averaging kernel,
path drops, clock drift or measurement uncertainties. CLI uses strict JSON.
"""

import argparse
from bisect import bisect_left, bisect_right
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import MAX_BYTES, arm, budget, number, unique_fields
else:
    from audit_paired_current_dwell import MAX_BYTES, arm, budget, number, unique_fields


def _interval(values):
    if type(values) is not list or len(values) != 2:
        raise ValueError("expected a two-endpoint interval")
    lo, hi = map(number, values)
    if hi < lo:
        raise ValueError("interval endpoints are reversed")
    return lo, hi


class _Trace:
    """A bounded PWL support fragment with exact prefix integrals."""

    def __init__(self, times, values):
        self.t, self.v = times, values
        self.slopes, self.prefix = [], [0]
        for a, b, va, vb in zip(times, times[1:], values, values[1:]):
            slope = (vb-va)/(b-a)
            self.slopes.append(slope)
            integral = self.prefix[-1] + (b-a)*(va+vb)/2
            budget(slope, integral)
            self.prefix.append(integral)

    def value(self, x):
        j = bisect_right(self.t, x)-1
        if j == len(self.slopes):
            return self.v[-1]
        out = self.v[j]+self.slopes[j]*(x-self.t[j])
        budget(out)
        return out

    def integral_to(self, x):
        j = bisect_right(self.t, x)-1
        if j == len(self.slopes):
            return self.prefix[-1]
        d = x-self.t[j]
        out = self.prefix[j]+d*(self.v[j] + d*self.slopes[j]/2)
        budget(out)
        return out


def _fragment(trace, lo, hi):
    times, vals, cap = trace
    if lo < times[0] or hi > times[-1]:
        return None
    first, last = bisect_right(times,lo)-1, bisect_left(times,hi)
    if any(times[j+1]-times[j] > cap for j in range(first,last)):
        return None
    return _Trace(times[first:last+1], vals[first:last+1])


def audit(payload):
    expected = {"drive_samples", "reference_samples", "aperture_s", "offset_s",
                "max_adjacent_gap_s"}
    if type(payload) is not dict or payload.keys() != expected:
        raise ValueError("unexpected boxcar receipt fields")
    left, right = _interval(payload["aperture_s"])
    lo, hi = _interval(payload["offset_s"])
    width = right-left
    if width <= 0:
        raise ValueError("boxcar aperture must have positive duration")
    traces = [arm({"samples":payload[k],
                   "max_adjacent_gap_s":payload["max_adjacent_gap_s"]})
              for k in ("drive_samples","reference_samples")]
    drive = _fragment(traces[0], left, right)
    # Union of aperture ranges under all offsets is a connected interval;
    # its support must be valid before optimizing any individual offset.
    ref = _fragment(traces[1], left-hi, right-lo)
    scope = "EXACT_PWL_BOXCAR_UNDER_DECLARED_CONSTANT_CLOCK_SHIFT"
    if drive is None or ref is None:
        return {"status":"HOLD", "scope":scope, "reason":"INCOMPLETE_MEASURED_SUPPORT",
                "unsupported_traces":[label for label, trace
                                      in [("DRIVE",drive),("REFERENCE",ref)] if trace is None]}

    drive_mean = (drive.integral_to(right)-drive.integral_to(left))/width
    # On each cell between crossings of a shifted endpoint and a reference
    # knot, g(δ)=derivative of the terminal integral is affine. The integral
    # is quadratic there; only interior zeros and cell endpoints can extremize.
    # No division by width is needed to find the derivative's zero.
    pins = sorted({lo,hi} | {edge-t for edge in (left,right) for t in ref.t
                            if lo < edge-t < hi})
    slopes = [ref.value(right-d)-ref.value(left-d) for d in pins]
    candidates = list(pins)
    for a,b,ga,gb in zip(pins,pins[1:],slopes,slopes[1:]):
        if (ga<0<gb) or (gb<0<ga):
            root = a-ga*(b-a)/(gb-ga)
            budget(root)
            candidates.append(root)

    results = []
    for d in candidates:
        ref_mean = (ref.integral_to(right-d)-ref.integral_to(left-d))/width
        terminal = drive_mean-ref_mean
        budget(drive_mean, ref_mean, terminal)
        results.append((terminal,d,ref_mean))
    lower = min(results, key=lambda p:(p[0],p[1]))
    upper = max(results, key=lambda p:(p[0],-p[1]))
    return {"status":"BOUNDED", "scope":scope, "candidate_count":len(candidates),
            "drive_mean_v":str(drive_mean), "terminal_mean_v":[str(lower[0]),str(upper[0])],
            "reference_mean_v":[str(upper[2]),str(lower[2])],
            "offset_witness_s":[str(lower[1]),str(upper[1])]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as handle:
            raw = handle.read(MAX_BYTES+1)
        if not 0 < len(raw) <= MAX_BYTES:
            raise ValueError("expected bounded nonempty receipt")
        out = audit(json.loads(raw, object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as exc:
        out = {"status":"HOLD", "reason":str(exc)}
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"] == "BOUNDED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
