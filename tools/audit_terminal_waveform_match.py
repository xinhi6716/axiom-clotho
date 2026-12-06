#!/usr/bin/env python3
"""Audit two terminal voltage interpolants on a declared common time window.

Inputs are exact decimal strings in SI units, already in a common time
coordinate. This does not align clocks, bound the analog signal between
samples, or infer a device's internal voltage. An opt-in can certify a
mismatch from the observed common subset even when full window coverage
is unavailable. Only nonnegative lower bounds are used; missing support
cannot certify a match. Optional per-sample validity retains rejected
timestamps as barriers: adjacent spans with a rejected endpoint cannot
be interpolated and their duration is reported separately. Exit 0 for accepted, 1 for
incomplete or failing the declared tolerances, and 2 for malformed input.
"""
import argparse
from bisect import bisect_right
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_trace_split_digests import read_bounded
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_trace_split_digests import read_bounded
    from audit_weighted_mean_power import decimal, unique_pairs

FIELDS = {"observed_a", "observed_b", "window_s", "max_gap_a_s",
          "max_gap_b_s", "max_linf_v", "max_abs_integral_vs"}
CAP_BYTES = 1_800_000
MAX_ROWS = 10_000
MAX_BITS = 6000
ZERO = Fraction(0)


def _pair(pair):
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError("expected an exact pair")
    return tuple(map(decimal, pair))


def _rows(raw):
    if not isinstance(raw, list) or not 2 <= len(raw) <= MAX_ROWS:
        raise ValueError("each arm requires 2 to 10000 samples")
    points = list(map(_pair, raw))
    if any(a[0] >= b[0] for a, b in zip(points, points[1:])):
        raise ValueError("timestamps must strictly increase in each arm")
    return points


def _span(rows, index, cap, valid=None):
    if index < 0 or index + 1 >= len(rows):
        return "outside", None
    if valid is not None and not (valid[index] and valid[index + 1]):
        return "invalid_endpoint", None
    t0, v0 = rows[index]
    t1, v1 = rows[index + 1]
    dt = t1 - t0
    if dt > cap:
        return "over_gap", None
    return "admitted", (t0, v0, t1, v1)


def _voltage(span, t):
    t0, v0, t1, v1 = span
    return v0 + (v1 - v0) * (t - t0) / (t1 - t0)


def _abs_area(a, b, width):
    if a * b >= 0:
        return width * (abs(a) + abs(b)) / 2
    return width * (a * a + b * b) / (2 * abs(b - a))


def _above(a, b, threshold, width):
    a, b = sorted((a, b))
    if a > threshold:
        return width
    if b <= threshold:
        return ZERO
    return width * (b - threshold) / (b - a)


def _budget(*values):
    if any(max(x.numerator.bit_length(), x.denominator.bit_length()) > MAX_BITS
           for x in values):
        raise ValueError("exact integration exceeded arithmetic budget")


def audit(receipt):
    partial_key = "certify_partial_mismatch"
    validity_key = "sample_validity"
    if (not isinstance(receipt, dict)
            or not FIELDS <= receipt.keys() <= FIELDS | {partial_key, validity_key}):
        raise ValueError("unexpected or missing receipt fields")
    partial = partial_key in receipt
    if partial and receipt[partial_key] is not True:
        raise ValueError("partial mismatch certificate opt-in must be true")
    a, b = _rows(receipt["observed_a"]), _rows(receipt["observed_b"])
    valid_a = valid_b = None
    if validity_key in receipt:
        validity = receipt[validity_key]
        if type(validity) is not dict or validity.keys() != {"a", "b"}:
            raise ValueError("validity requires both sample arms")
        valid_a, valid_b = validity["a"], validity["b"]
        for mask, rows in ((valid_a, a), (valid_b, b)):
            if type(mask) is not list or len(mask) != len(rows) or any(type(x) is not bool for x in mask):
                raise ValueError("validity masks must give one boolean per returned sample")
    lo, hi = _pair(receipt["window_s"])
    cap_a, cap_b = (decimal(receipt[key]) for key in ("max_gap_a_s", "max_gap_b_s"))
    tol, tol_area = (decimal(receipt[key]) for key in ("max_linf_v", "max_abs_integral_vs"))
    if lo >= hi or min(cap_a, cap_b) <= 0 or min(tol, tol_area) < 0:
        raise ValueError("require positive window and gaps, and nonnegative tolerances")

    ta, tb = [r[0] for r in a], [r[0] for r in b]
    cuts = sorted({lo, hi} | {t for t in ta + tb if lo < t < hi})
    cov_a = dict.fromkeys(("outside", "over_gap", "admitted"), ZERO)
    if valid_a is not None:
        cov_a["invalid_endpoint"] = ZERO
    cov_b = cov_a.copy()
    common = peak = area = signed = over = ZERO
    matched = []
    for left, right in zip(cuts, cuts[1:]):
        width = right - left
        ka, va = _span(a, bisect_right(ta, left) - 1, cap_a, valid_a)
        kb, vb = _span(b, bisect_right(tb, left) - 1, cap_b, valid_b)
        cov_a[ka] += width
        cov_b[kb] += width
        if va is not None and vb is not None:
            common += width
            matched.append((left, right, va, vb))

    complete = common == hi - lo
    metrics = accepted = None
    partial_result = None
    if complete or (partial and matched):
        peak_time = matched[0][0]
        for left, right, va, vb in matched:
            width = right - left
            d0 = _voltage(va, left) - _voltage(vb, left)
            d1 = _voltage(va, right) - _voltage(vb, right)
            for sample_time, deviation in ((left, d0), (right, d1)):
                if abs(deviation) > peak:
                    peak, peak_time = abs(deviation), sample_time
            area += _abs_area(d0, d1, width)
            signed += width * (d0 + d1) / 2
            over += _above(d0, d1, tol, width) + _above(-d0, -d1, tol, width)
            _budget(peak, area, signed, over)
        if complete:
            metrics = {"linf_v": str(peak), "abs_integral_vs": str(area),
                       "signed_integral_vs": str(signed),
                       "strictly_above_linf_tolerance_s": str(over)}
            accepted = peak <= tol and area <= tol_area
        else:
            violations = [name for name, certain in (
                ("linf_v", peak > tol), ("abs_integral_vs", area > tol_area)) if certain]
            partial_result = {"admitted_linf_lower_bound_v": str(peak),
                              "admitted_abs_integral_lower_bound_vs": str(area),
                              "admitted_peak_time_s": str(peak_time),
                              "violations": violations}
            if violations:
                accepted = False

    def coverage(mapping):
        return {key + "_s": str(value) for key, value in mapping.items()}

    return {
        "scope": "DECLARED_COMMON_CLOCK_RECORDED_INTERPOLANT_NOT_ANALOG_BOUND",
        "window_s": [str(lo), str(hi)],
        "max_gap_a_s": str(cap_a), "max_gap_b_s": str(cap_b),
        "max_linf_v": str(tol), "max_abs_integral_vs": str(tol_area),
        "coverage_a": coverage(cov_a), "coverage_b": coverage(cov_b),
        "common_admitted_s": str(common), "complete": complete,
        "complete_window_metrics": metrics, "match_accepted": accepted,
        **({"partial_mismatch_certificate": partial_result} if partial and not complete else {}),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        raw = read_bounded(args.receipt)
        if len(raw) > CAP_BYTES:
            raise ValueError("oversized terminal waveform receipt")
        report = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"terminal waveform audit unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(report["match_accepted"] is not True)


if __name__ == "__main__":
    raise SystemExit(main())
