#!/usr/bin/env python3
"""Certify feasible and outer paired energy bounds for known PWL voltage.

In each original current interval, exactly optimize over currents whose
derivative is constant on a dyadic subdivision of the voltage segments.
The mesh contains every voltage knot but creates no current observations.
The underlying continuous model is conditional, not analog validation.
"""
import argparse
from bisect import bisect_left, bisect_right
from fractions import Fraction
from hashlib import sha256
import json
import sys

if __package__:
    from . import audit_affine_voltage_slew_energy as affine
    from . import audit_mixed_voltage_energy_enclosure as mixed
else:
    import audit_affine_voltage_slew_energy as affine
    import audit_mixed_voltage_energy_enclosure as mixed

sharp = mixed.sharp
dwell = mixed.dwell
MAX_DEPTH = 8
MAX_CELLS = 50000


def policy_sha256(caps, depth):
    if type(depth) is not int or not 0 <= depth <= MAX_DEPTH:
        raise ValueError("mesh_depth must be an integer in [0,8]")
    old_pin = sharp.policy_sha256(caps)
    return sha256(f"clotho.mesh-voltage-energy.v1\n{old_pin}\n{depth}\n"
                  .encode("ascii")).hexdigest()


def _allocate(cells, q):
    # Fractional knapsack with one global endpoint constraint: the amount
    # of +cap allocation, after allowing an intermediate slope on one cell.
    score = Fraction()
    for average, width in cells:
        if not q:
            break
        chosen = min(q, width)
        score += chosen*average
        q -= chosen
        dwell.budget(score, q)
    return score


def _interval(knots, volts, x, y, cap, depth):
    width = knots[-1]-knots[0]
    if not cap or abs(y-x) == cap*width:
        # Anchors force the same constant derivative everywhere.
        energy = sum(sharp._product(b-a, v, w, x+(y-x)*(a-knots[0])/width,
                                   x+(y-x)*(b-knots[0])/width)
                     for a, b, v, w in zip(knots, knots[1:], volts, volts[1:]))
        return energy, energy, Fraction()
    q = (width+(y-x)/cap)/2
    cells = []
    F = J = error = Fraction()
    n = 1 << depth
    for a, b, v, w in zip(knots, knots[1:], volts, volts[1:]):
        h = (b-a)/n
        step = (w-v)/n
        for j in range(n):
            vl = v+j*step
            vr = vl+step
            average = F+h*(2*vl+vr)/6
            cells.append((average, h))
            F += h*(vl+vr)/2
            J += average*h
            # F' = V; integral |F-mean(F)| <= max|V| h^2 / 3
            # by averaging the pointwise bound M*|t-s| over the cell.
            error += max(abs(vl),abs(vr))*h*h/3
            dwell.budget(F,J,error)
    cells.sort()
    baseline = y*F+cap*J
    lo = baseline-2*cap*_allocate(reversed(cells), q)
    hi = baseline-2*cap*_allocate(cells, q)
    return lo, hi, cap*error


def _format(inner, outer):
    low, high = inner
    ol, oh = outer
    return {"attainable_interval_j": list(map(str, inner)),
            "outer_interval_j": list(map(str, outer)),
            "minimum_bracket_j": list(map(str, (ol, low))),
            "maximum_bracket_j": list(map(str, (high, oh))),
            "exact_under_stated_model": inner == outer}


def _arm(item, lo, hi, cap, depth):
    # Reuse original sample, gap, clock-adjacency and contradictory-anchor
    # gate as well as the independent pointwise outer certificate.
    checked = mixed._arm(item, lo, hi, cap)
    if checked["status"] != "BOUNDED":
        return checked
    current_t, current, _ = dwell.arm(item["current"])
    voltage_t, voltage, _ = dwell.arm(item["voltage"])
    i0, i1 = current_t.index(lo), current_t.index(hi)
    v0, v1 = voltage_t.index(lo), voltage_t.index(hi)
    if ((i1-i0)+(v1-v0)-1)*(1 << depth) > MAX_CELLS:
        raise ValueError("combined original and mesh knots exceed cell budget")
    totals = [[Fraction(), Fraction(), Fraction()] for _ in range(depth+1)]
    for j in range(i0,i1):
        a,b = current_t[j:j+2]
        knots = [a,*voltage_t[bisect_right(voltage_t,a):bisect_left(voltage_t,b)],b]
        volts = [sharp._pwl(t,voltage_t,voltage) for t in knots]
        for d, totals_d in enumerate(totals):
            for k, val in enumerate(_interval(knots,volts,*current[j:j+2],cap,d)):
                totals_d[k] += val
            dwell.budget(*totals_d)
    il, ih, err = totals[-1]
    pl, ph = map(Fraction, checked["signed_energy_enclosure_j"])
    ol = max(pl, *(l-e for l, _, e in totals))
    oh = min(ph, *(h+e for _, h, e in totals))
    affine_bound = affine._arm(item, lo, hi, cap)
    if affine_bound["status"] == "BOUNDED":
        al, ah = map(Fraction, affine_bound["signed_energy_bounds_j"])
        ol, oh = max(ol, al), min(oh, ah)
    return {"status": "BOUNDED", **_format((il,ih),(ol,oh)),
            "mesh_discretization_error_bound_j": str(err),
            "intersected_sharp_affine_prior": affine_bound["status"] == "BOUNDED",
            "current_interval_count": i1-i0}


def audit(receipt, *, expected_policy_sha256):
    fields = {"time_basis", "window_s", "arm_a", "arm_b",
              "slope_caps_a_per_s", "mesh_depth"}
    if not isinstance(receipt, dict) or receipt.keys() != fields:
        raise ValueError("invalid mesh energy receipt fields")
    depth, caps = receipt["mesh_depth"], receipt["slope_caps_a_per_s"]
    pin = policy_sha256(caps,depth)
    if pin != expected_policy_sha256:
        raise ValueError("mesh depth or slope caps differ from external SHA-256")
    if receipt["time_basis"] != dwell.BASIS:
        raise ValueError("shared time coordinate must be established externally")
    raw = receipt["window_s"]
    if not isinstance(raw,list) or len(raw) != 2:
        raise ValueError("expected [start_s, end_s] window")
    lo, hi = map(dwell.number,raw)
    if lo >= hi:
        raise ValueError("require strictly positive window")
    arms = {key: _arm(receipt[key],lo,hi,cap,depth)
            for key,cap in zip(("arm_a","arm_b"),sharp._caps(caps))}
    out = {"scope": "CONDITIONAL_ENERGY_CERTIFICATE_NOT_ANALOG_VALIDATION",
           "status": "HOLD", "mesh_depth": depth, "policy_sha256": pin,
           "window_s": list(map(str,(lo,hi))), "arms": arms,
           "b_minus_a_attainable_interval_j": None,
           "b_minus_a_outer_interval_j": None,
           "b_minus_a_minimum_bracket_j": None,
           "b_minus_a_maximum_bracket_j": None}
    a,b = arms["arm_a"],arms["arm_b"]
    if a["status"] == b["status"] == "BOUNDED":
        def diff(key):
            al,ah = map(Fraction,a[key])
            bl,bh = map(Fraction,b[key])
            extremes = bl-ah,bh-al
            dwell.budget(*extremes)
            return extremes
        intervals = _format(diff("attainable_interval_j"),diff("outer_interval_j"))
        out.update(status="BOUNDED", **{"b_minus_a_"+k:v for k,v in intervals.items()})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.buffer.read(dwell.MAX_BYTES+1)
        if len(raw) > dwell.MAX_BYTES:
            raise ValueError("receipt exceeds byte cap")
        out = audit(json.loads(raw,object_pairs_hook=dwell.unique_fields),
                    expected_policy_sha256=args.expected_policy_sha256)
    except (ValueError,OSError,RecursionError) as exc:
        parser.exit(2,f"mesh voltage-energy certificate unavailable: {exc}\n")
    print(json.dumps(out,sort_keys=True))
    return int(out["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
