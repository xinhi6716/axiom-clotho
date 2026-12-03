#!/usr/bin/env python3
"""Compare signed VI bin energy over an externally calibrated shared lag roster.

Each lag k uses current at index j+k for voltage bin j in both arms.
Only equal-duration, piecewise-constant terminal bins are modeled; this
does not estimate channel lag, certify calibration, or bound analog energy.

Run: python tools/audit_shared_lag_vi_bins.py < receipt.json
"""
import json
import re
import sys
from fractions import Fraction

MAX_BYTES = 1_000_000
MAX_BINS = 4096
MAX_LAGS = 128
MAX_PRODUCTS = 131_072
REAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|[0-9]+/[1-9][0-9]*)\Z")
FIELDS = {
    "alignment", "bin_duration_s", "lag_bins", "window_start_index",
    "voltage_a_v", "voltage_b_v", "current_a_a", "current_b_a",
}


def rational(value):
    if type(value) is int and value.bit_length() <= 128:
        return Fraction(value)
    if isinstance(value, str) and len(value) <= 48 and REAL.fullmatch(value):
        return Fraction(value)
    raise ValueError("samples and bin duration require bounded exact integers or rational strings")


def series(value):
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_BINS:
        raise ValueError("each series requires 1 to 4096 bins")
    return list(map(rational, value))


def audit(receipt):
    if not isinstance(receipt, dict) or receipt.keys() != FIELDS:
        raise ValueError("unexpected or missing receipt fields")
    if receipt["alignment"] != "EXTERNALLY_CALIBRATED_SHARED_LAG_ROSTER":
        raise ValueError("shared instrument lag roster must be externally calibrated")
    dt = rational(receipt["bin_duration_s"])
    if dt <= 0:
        raise ValueError("bin duration must be positive")
    start = receipt["window_start_index"]
    if type(start) is not int or not 0 <= start < MAX_BINS:
        raise ValueError("window start must be a nonnegative bounded integer")
    lags = receipt["lag_bins"]
    if (not isinstance(lags, list) or not 1 <= len(lags) <= MAX_LAGS
            or any(type(k) is not int or abs(k) >= MAX_BINS for k in lags)
            or len(set(lags)) != len(lags)):
        raise ValueError("lag roster must contain distinct bounded integers")
    va, vb, ia, ib = (series(receipt[k]) for k in (
        "voltage_a_v", "voltage_b_v", "current_a_a", "current_b_a"))
    n = len(va)
    if n != len(vb) or len(ia) != len(ib):
        raise ValueError("arms must have identical voltage-window and current-buffer lengths")
    if 2 * n * len(lags) > MAX_PRODUCTS:
        raise ValueError("lag roster times window exceeds work budget")
    if start + min(lags) < 0 or start + max(lags) + n > len(ia):
        raise ValueError("current buffer does not cover the complete window for every lag")

    def energy(v, i, offset):
        total = Fraction(0)
        for j, x in enumerate(v):
            total += x * i[offset+j]
            if max(total.numerator.bit_length(), total.denominator.bit_length()) > 4096:
                raise ValueError("exact energy exceeds arithmetic budget")
        return total * dt

    rows, deltas = [], []
    for lag in sorted(lags):
        a = energy(va, ia, start+lag)
        b = energy(vb, ib, start+lag)
        d = a-b
        deltas.append(d)
        rows.append({"lag_bins": lag, "a_j": str(a), "b_j": str(b), "a_minus_b_j": str(d)})
    lo, hi = min(deltas), max(deltas)
    if hi < 0:
        ranking = "A_STRICTLY_LOWER"
    elif lo > 0:
        ranking = "B_STRICTLY_LOWER"
    elif lo == hi == 0:
        ranking = "ALL_TIED"
    else:
        ranking = "NO_STRICT_ORDER"
    return {
        "scope": "SIGNED_PIECEWISE_CONSTANT_TERMINAL_BINS_ONLY",
        "window_bin_count": n,
        "by_lag": rows,
        "a_minus_b_range_j": [str(lo), str(hi)],
        "ranking": ranking,
    }


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def main():
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("receipt exceeds byte budget")
        receipt = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
        result = audit(receipt)
    except (ValueError, RecursionError) as exc:
        print(f"invalid receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
