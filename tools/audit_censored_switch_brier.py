#!/usr/bin/env python3
"""Exact paired Brier margin under interval-censored first-switch horizons.

The sealed receipt contains the complete chip roster and frozen paired CDFs.
For k in 0..H, outcomes at horizon indices j are 1 exactly when j >= k.
Index H means no switch by the last horizon, not never in physical time.
Weights normalize across horizons, chips contribute equally. The bound is
sharp given independent feasible index choices across chips, not a test or
a diagnosis of why labels are censored. Positive B-minus-A favors A.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import budget, number, unique_fields
else:
    from audit_paired_current_dwell import budget, number, unique_fields

MAX_BYTES = 2_000_000
MAX_HORIZONS = 256
MAX_CELLS = 30_000
CHIP = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")


def _vector(values, n):
    if type(values) is not list or len(values) != n:
        raise ValueError("expected an exact vector with one element per horizon")
    return tuple(map(number, values))


def _cdf(values, n):
    out = _vector(values, n)
    if out[0] < 0 or out[-1] > 1 or any(y < x for x, y in zip(out, out[1:])):
        raise ValueError("CDFs must be nondecreasing in [0,1]")
    return out


def _margin(item, w):
    n = len(w)
    if type(item) is not dict or item.keys() != {"cdf_a", "cdf_b", "earliest_index", "latest_index"}:
        raise ValueError("expected two frozen CDFs and an inclusive switch-index range")
    lo, hi = item["earliest_index"], item["latest_index"]
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= n:
        raise ValueError("switch-index range outside 0..number of horizons")
    a, b = (_cdf(item[k], n) for k in ("cdf_a", "cdf_b"))
    value = Fraction()
    for q, x, y in zip(w, a, b):
        value += q*(y-x)*(x+y)
        budget(value)
    # Outcome flips from 0 to 1 on an entire suffix; square terms cancel
    # in the loss change for the newly positive horizon.
    best = (value, n) if hi == n else None
    worst = best
    for k in range(n-1, lo-1, -1):
        value -= 2*w[k]*(b[k]-a[k])
        budget(value)
        if k <= hi:
            sample = value, k
            if best is None or sample < best:
                best = sample
            if worst is None or value >= worst[0]:
                worst = sample
    return best, worst


def audit(raw_bytes, expected_sha256):
    if type(raw_bytes) is not bytes or not 0 < len(raw_bytes) <= MAX_BYTES:
        raise ValueError("expected nonempty bounded receipt bytes")
    digest = sha256(raw_bytes).hexdigest()
    if digest != expected_sha256:
        raise ValueError("receipt differs from external SHA-256")
    data = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=unique_fields)
    if type(data) is not dict or data.keys() != {"horizons", "weights", "chips"}:
        raise ValueError("expected horizons, weights and complete chip roster")
    raw_h = data["horizons"]
    if type(raw_h) is not list or not 1 <= len(raw_h) <= MAX_HORIZONS:
        raise ValueError("require 1 to 256 known horizons")
    n = len(raw_h)
    h = _vector(raw_h, n)
    if h[0] < 0 or any(y <= x for x, y in zip(h, h[1:])):
        raise ValueError("horizons must be nonnegative and strictly increasing")
    w = _vector(data["weights"], n)
    if min(w) <= 0:
        raise ValueError("horizon weights must be strictly positive")
    normalizer = sum(w)
    w = tuple(q/normalizer for q in w)
    budget(normalizer, *w)
    chips = data["chips"]
    if type(chips) is not dict or not 1 <= len(chips) <= MAX_CELLS//n:
        raise ValueError("require a nonempty chip roster within the chip-horizon cap")
    if any(CHIP.fullmatch(k) is None for k in chips):
        raise ValueError("invalid chip identifier")
    result = {}
    lower = upper = Fraction()
    for chip, item in sorted(chips.items()):
        (a, k), (b, l) = _margin(item, w)
        lower += a
        upper += b
        budget(lower, upper)
        result[chip] = {"margin_bounds": [str(a), str(b)], "attaining_indices": [k, l]}
    lower /= len(chips)
    upper /= len(chips)
    budget(lower, upper)
    return {"scope": "FROZEN_PAIRED_FIRST_SWITCH_BRIER_EQUAL_CHIP_NO_FIT",
            "receipt_sha256": digest, "chip_count": len(chips),
            "horizon_count": n, "fits_performed": 0,
            "margin_bounds": [str(lower), str(upper)],
            "decision": ("A_STRICTLY_LOWER_ALL_COMPLETIONS" if lower > 0 else
                         "B_STRICTLY_LOWER_ALL_COMPLETIONS" if upper < 0 else
                         "NO_CERTIFIED_STRICT_ORDER"),
            "chips": result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as handle:
            out = audit(handle.read(MAX_BYTES+1), args.expected_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"first-switch Brier audit unavailable: {exc}\n")
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
