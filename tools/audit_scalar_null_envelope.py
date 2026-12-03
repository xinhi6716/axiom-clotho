#!/usr/bin/env python3
"""Audit a finite-grid scalar-state null using independently certified bounds.

Matching one nonzero read does not match the state when the read map is
noninjective. This audit requires |r(x)-r(y)| >= m*|x-y| for ALL pairs in the
reachable initial domain, not just local nonzero slope at an observed point.
initial_read_gap_upper bounds the true gap at the SAME achieved starting
read input after all read errors; drive_gap_upper bounds true sensed-input
mismatch per step. measurement_error_upper bounds the absolute difference
of the two observation errors, not the error of one arm. A step measures
the pre-transition state and that step's input; the observed gap is absolute.
All bounds and observed magnitudes are nonnegative except m must be positive.
Numeric JSON values must be integers or exact decimal/rational strings.

The submitted coefficients are premises, not certified by this tool. A
strict exceedance is inconsistent with their conjunction and the specified
discrete model; it does not prove a continuous model or a second mechanism.
A nonexceedance does not confirm the null.
"""
import json
import re
import sys
from fractions import Fraction

MAX_BYTES = 262144
MAX_STEPS = 512
MAX_BITS = 4096
EXACT = re.compile(r"[0-9]+(?:\.[0-9]+|/[1-9][0-9]*)?\Z")
TOP = {"read_slope_lower", "initial_read_gap_upper", "steps"}
KEYS = (
    "state_gain", "drive_to_state_gain", "drive_gap_upper",
    "state_to_output_gain", "drive_to_output_gain",
    "measurement_error_upper", "observed_output_gap",
)


def exact_size(x):
    if max(x.numerator.bit_length(), x.denominator.bit_length()) > MAX_BITS:
        raise ValueError("arithmetic bound exceeded")
    return x


def magnitude(value):
    if type(value) is int and value >= 0 and value.bit_length() <= 128:
        return Fraction(value)
    if isinstance(value, str) and len(value) <= 48 and EXACT.fullmatch(value):
        return Fraction(value)
    raise ValueError("magnitude must be a bounded exact nonnegative number")


def audit(receipt):
    if not isinstance(receipt, dict) or receipt.keys() != TOP:
        raise ValueError("invalid top-level schema")
    minimum_slope = magnitude(receipt["read_slope_lower"])
    if minimum_slope == 0:
        raise ValueError("require an independently certified positive read lower slope")
    steps = receipt["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError("require 1 to 512 ordered steps")
    state = magnitude(receipt["initial_read_gap_upper"]) / minimum_slope
    initial = state
    rows, exceedances = [], []
    for index, row in enumerate(steps):
        if not isinstance(row, dict) or row.keys() != set(KEYS):
            raise ValueError(f"invalid schema at step {index}")
        a, b, u, h, d, error, observed = (magnitude(row[key]) for key in KEYS)
        model = exact_size(h * state + d * u)
        bound = exact_size(model + error)
        future = exact_size(a * state + b * u)
        strict = observed > bound
        if strict:
            exceedances.append(index)
        rows.append({
            "index": index,
            "state_gap_upper": str(state),
            "model_output_gap_upper": str(model),
            "observable_gap_upper": str(bound),
            "observed_output_gap": str(observed),
            "strict_overshoot": strict,
            "next_state_gap_upper": str(future),
        })
        state = future
    return {
        "scope": "DISCRETE_SCALAR_NULL_CONDITIONAL_ON_DECLARED_BOUNDS",
        "initial_state_gap_upper": str(initial),
        "steps": rows,
        "strict_overshoot_indices": exceedances,
    }


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def main():
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        report = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (ValueError, RecursionError) as exc:
        print(f"scalar null audit unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
