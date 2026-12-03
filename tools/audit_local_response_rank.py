#!/usr/bin/env python3
"""Audit local response rank from bounded, same-center central differences.

A smooth deterministic scalar state under common future sensed inputs implies
a rank-at-most-one response Jacobian for fixed device/conditions. This tool
checks given bounds only; it does not certify common inputs, curvature, noise,
or state dimension of a stochastic device. Zero in the box is unresolved.

stdin JSON: {"axes": [ladder_1, ladder_2]}. Each ladder row has h and two
fixed-order features. A feature has plus, minus, error_plus, error_minus, and
third_derivative_bound, all in consistent units. Each ladder varies its one
axis about the SAME operating point; errors bound absolute endpoint errors.
Include drive mismatch/drift in endpoint bounds if independently calibrated.
Numbers are exact integers, decimal strings or rational strings.
"""
from fractions import Fraction
import itertools
import json
import re
import sys

MAX_BYTES = 131072
MAX_LEVELS = 24
MAX_BITS = 4096
NUMBER = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+|/[1-9][0-9]*)?\Z")


def exact(value):
    if type(value) is int and value.bit_length() <= 128:
        return Fraction(value)
    if isinstance(value, str) and len(value) <= 48 and NUMBER.fullmatch(value):
        return Fraction(value)
    raise ValueError("expected bounded exact number")


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate field")
        result[key] = value
    return result


def _entry(row, h):
    names = ("plus", "minus", "error_plus", "error_minus", "third_derivative_bound")
    if not isinstance(row, dict) or row.keys() != set(names):
        raise ValueError("invalid feature fields")
    plus, minus, ep, em, curvature = map(lambda k: exact(row[k]), names)
    if min(ep, em, curvature) < 0:
        raise ValueError("negative absolute error or curvature bound")
    center = (plus - minus) / (2*h)
    radius = (ep + em) / (2*h) + curvature*h*h/6
    return center - radius, center + radius


def _column(levels):
    if not isinstance(levels, list) or not 1 <= len(levels) <= MAX_LEVELS:
        raise ValueError("require 1 to 24 levels per axis")
    seen = set()
    estimates = []
    for row in levels:
        if not isinstance(row, dict) or row.keys() != {"h", "features"}:
            raise ValueError("invalid level fields")
        h = exact(row["h"])
        if h <= 0 or h in seen:
            raise ValueError("steps must be positive and distinct within each axis")
        seen.add(h)
        features = row["features"]
        if not isinstance(features, list) or len(features) != 2:
            raise ValueError("expected exactly two features per perturbation")
        estimates.append([_entry(f, h) for f in features])
    return [(max(lo for lo, _ in rows), min(hi for _, hi in rows))
            for rows in zip(*estimates)]


def _products(x, y):
    endpoints = [a*b for a, b in itertools.product(x, y)]
    return min(endpoints), max(endpoints)


def audit(receipt):
    if not isinstance(receipt, dict) or receipt.keys() != {"axes"}:
        raise ValueError("expected only axes")
    axes = receipt["axes"]
    if not isinstance(axes, list) or len(axes) != 2:
        raise ValueError("expected two preparation axes")
    col1, col2 = map(_column, axes)
    entries = list(zip(col1, col2))
    a, b = entries[0]
    c, d = entries[1]
    report = {
        "scope": "LOCAL_DETERMINISTIC_SCALAR_RANK_NULL_CONDITIONAL_ON_DECLARED_BOUNDS",
        "levels_per_axis": list(map(len, axes)),
        "jacobian_entry_intervals": None,
        "determinant_interval": None,
        "decision": "HOLD_INCONSISTENT_ENTRY_BOUNDS",
    }
    if any(lo > hi for row in entries for lo, hi in row):
        return report
    adlo, adhi = _products(a, d)
    bclo, bchi = _products(b, c)
    lo, hi = adlo - bchi, adhi - bclo
    for value in [lo, hi, *(v for row in entries for pair in row for v in pair)]:
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_BITS:
            raise ValueError("arithmetic budget exceeded")
    report.update(
        jacobian_entry_intervals=[[list(map(str, pair)) for pair in row] for row in entries],
        determinant_interval=list(map(str, (lo, hi))),
        decision="CERTIFIED_RANK_TWO" if lo > 0 or hi < 0 else "UNRESOLVED_ZERO_IN_BOX",
    )
    return report


def main():
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (ValueError, RecursionError) as error:
        print(f"local rank audit unavailable: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 1 if result["decision"] == "HOLD_INCONSISTENT_ENTRY_BOUNDS" else 0


if __name__ == "__main__":
    raise SystemExit(main())
