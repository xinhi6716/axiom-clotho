#!/usr/bin/env python3
"""Audit endpoint-preserving digital thinning of a pinned ordered I–V CSV.

Each phase is a deterministic subset of one recorded trace, not a hardware
sampling intervention or an independent repeat. Integral is signed trapezoidal
I dV in A·V along the recorded path (including reversals), not energy. Peaks
refer only to already recorded values and cannot bound hidden analog peaks.
"""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import re

if __package__:
    from .audit_trace_split_digests import read_bounded
    from .audit_weighted_mean_power import unique_pairs
else:
    from audit_trace_split_digests import read_bounded
    from audit_weighted_mean_power import unique_pairs

SHA = re.compile(r"[0-9a-f]{64}")
DECIMAL = re.compile(r"[+-]?(?:[0-9]{1,22}(?:\.[0-9]{0,22})?|\.[0-9]{1,22})(?:[eE][+-]?[0-9]{1,2})?")
HEADERS = (("time_s", "voltage_v", "current_a"), ("t (s)", "V (V)", "I (A)"))
MAX_ROWS = 10_000
MAX_FACTOR = 64
MAX_FACTORS = 12


def parse_trace(raw):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if tuple(next(reader, [])) not in HEADERS:
        raise ValueError("expected explicit time(s), voltage(V), current(A) CSV header")
    rows = []
    for fields in reader:
        if len(rows) == MAX_ROWS or len(fields) != 3:
            raise ValueError("too many samples or invalid CSV row width")
        if not all(DECIMAL.fullmatch(field) for field in fields):
            raise ValueError("expected bounded finite decimal sample fields")
        row = tuple(map(Fraction, fields))
        if rows and row[0] <= rows[-1][0]:
            raise ValueError("timestamps must strictly increase in recorded order")
        rows.append(row)
    if len(rows) < 3:
        raise ValueError("provide at least three records to audit thinning")
    return rows


def path_stats(rows):
    terms = [(left[2] + right[2]) * (right[1] - left[1]) / 2
             for left, right in zip(rows, rows[1:])]
    return sum(terms, Fraction(0)), max(abs(row[2]) for row in rows), sum(map(abs, terms), Fraction(0))


def limits(values):
    return {"min": str(min(values)), "max": str(max(values))}


def audit(raw, factors):
    """Replay exact decimal arithmetic; byte pin checks are enforced by the CLI."""
    rows = parse_trace(raw)
    if (type(factors) is not list or not 1 <= len(factors) <= MAX_FACTORS
        or any(type(k) is not int or not 2 <= k <= min(MAX_FACTOR, len(rows) - 2) for k in factors)
        or len(set(factors)) != len(factors)):
        raise ValueError("declare distinct bounded factors with at least one interior record per phase")
    end = len(rows) - 1
    area, peak, abs_terms = path_stats(rows)
    reports = []
    for k in sorted(factors):
        phases, signed_delta, area_scaled, peak_fraction = [], [], [], []
        for phase in range(k):
            # Include only interior positions here, preserving both original endpoints once.
            first = phase if phase else k
            retained = [rows[0], *(rows[j] for j in range(first, end, k)), rows[end]]
            thin_area, thin_peak, _ = path_stats(retained)
            delta = thin_area - area
            signed_delta.append(delta)
            if abs_terms:
                area_scaled.append(abs(delta) / abs_terms)
            if peak:
                peak_fraction.append(thin_peak / peak)
            phases.append({"phase": phase, "retained": len(retained),
                           "area_A_V": str(thin_area), "peak_A": str(thin_peak),
                           "area_minus_full_A_V": str(delta),
                           "normalized_absolute_area_error": str(area_scaled[-1]) if abs_terms else None,
                           "peak_fraction": str(peak_fraction[-1]) if peak else None})
        reports.append({"factor": k, "phases": phases,
                        "area_minus_full_A_V_range": limits(signed_delta),
                        "normalized_absolute_area_error_range": limits(area_scaled) if abs_terms else None,
                        "peak_fraction_range": limits(peak_fraction) if peak else None})
    return {"scope": "ONE_RECORDED_TRACE_PHASE_SENSITIVITY_NOT_ENERGY_OR_KINETICS",
            "full": {"recorded_rows": len(rows), "area_A_V": str(area),
                     "peak_A": str(peak), "absolute_trapezoid_terms_A_V": str(abs_terms)},
            "factors": reports}


def pinned(path, expected):
    data = read_bounded(path)
    if not SHA.fullmatch(expected) or sha256(data).hexdigest() != expected:
        raise ValueError("external SHA-256 mismatch")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in ("trace", "plan"):
        parser.add_argument(kind, type=Path)
        parser.add_argument(f"--expected-{kind}-sha256", required=True)
    args = parser.parse_args()
    try:
        data = pinned(args.trace, args.expected_trace_sha256)
        plan = json.loads(pinned(args.plan, args.expected_plan_sha256), object_pairs_hook=unique_pairs)
        if type(plan) is not dict or set(plan) != {"factors", "trace_sha256"}:
            raise ValueError("expected frozen factors and trace_sha256")
        if plan["trace_sha256"] != args.expected_trace_sha256:
            raise ValueError("frozen plan references different trace bytes")
        result = audit(data, plan["factors"])
    except (OSError, ValueError, csv.Error, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"trace phase audit unavailable: {exc}\n")
    print(json.dumps({**result, "trace_sha256": args.expected_trace_sha256,
                      "plan_sha256": args.expected_plan_sha256}, sort_keys=True))


if __name__ == "__main__":
    main()
