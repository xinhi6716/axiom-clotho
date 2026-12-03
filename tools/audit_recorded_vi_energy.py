#!/usr/bin/env python3
"""Exact energy of separate affine V and I interpolants on common time records.

The segment product is quadratic: Simpson's rule is exact for signed energy
(NIST DLMF 3.5.6). The endpoint-power trapezoid error is dt*dV*dI/6.
The model is not evidence of instantaneous ADC pairing, true analog energy,
device dissipation or an upper bound on unsampled excursions.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs


def segment_energy(v0, i0, v1, i1, dt):
    values = (v0, i0, v1, i1, dt)
    if any(type(x) not in (int, Fraction) for x in values):
        raise ValueError("segment requires exact rational inputs")
    v0, i0, v1, i1, dt = map(Fraction, values)
    if dt <= 0:
        raise ValueError("timestamps must increase strictly in recorded order")
    dv, di = v1-v0, i1-i0
    a, b, c = v0*i0, v0*di+i0*dv, dv*di
    cuts = {Fraction(0), Fraction(1)}
    for offset, slope in ((v0,dv), (i0,di)):
        if slope:
            r = -offset / slope
            if 0 < r < 1:
                cuts.add(r)
    cuts = sorted(cuts)

    def primitive(x):
        return x*(a+x*(b/2+x*c/3))*dt

    pieces = [primitive(y)-primitive(x) for x,y in zip(cuts,cuts[1:])]
    return (sum(x for x in pieces if x > 0),
            -sum(x for x in pieces if x < 0), dt*c/6)


def audit(receipt):
    required = {"pairing", "ordered_time_voltage_current_samples"}
    if not isinstance(receipt, dict) or set(receipt) != required:
        raise ValueError("expected pairing and ordered_time_voltage_current_samples")
    if receipt["pairing"] != "EXTERNALLY_ESTABLISHED_COMMON_TIMEPOINTS":
        raise ValueError("same terminal waveform and paired timepoints must be declared")
    raw = receipt["ordered_time_voltage_current_samples"]
    if not isinstance(raw, list) or not 2 <= len(raw) <= 10_000:
        raise ValueError("provide 2–10000 ordered [time_s, voltage_v, current_a] records")
    rows = []
    for row in raw:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("expected [time_s, voltage_v, current_a]")
        rows.append(tuple(map(decimal, row)))
    positive = negative = bias = Fraction(0)
    for (t0,v0,i0),(t1,v1,i1) in zip(rows,rows[1:]):
        p,n,g = segment_energy(v0,i0,v1,i1,t1-t0)
        positive += p
        negative += n
        bias += g
        if max(max(x.numerator.bit_length(), x.denominator.bit_length())
               for x in (positive,negative,bias)) > 6000:
            raise ValueError("exact accumulated energy exceeded arithmetic budget")
    return {
        "scope": "PAIRED_PIECEWISE_AFFINE_INTERPOLANTS_ONLY",
        "segment_count": len(rows)-1,
        "signed_energy_j": str(positive-negative),
        "positive_energy_j": str(positive),
        "negative_energy_magnitude_j": str(negative),
        "absolute_energy_j": str(positive+negative),
        "endpoint_power_trapezoid_minus_exact_j": str(bias),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as f:
            raw = f.read(2_600_001)
        if len(raw) > 2_600_000:
            raise ValueError("oversized V–I energy receipt")
        result = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid V–I energy receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result,sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
