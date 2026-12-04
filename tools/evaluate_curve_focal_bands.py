#!/usr/bin/env python3
"""Compare paired I–V predictions in predeclared branch voltage bands.

Freeze branch directions, gap limits, bands and both coverage floors before
held data. Intersect already valid trace segments with the requested band;
clipping does not restore gaps, invert sweep order or extrapolate. Report both
observed coverage relative to the full physical band and all-arm common coverage
relative to observed support. No aggregation or threshold selected from outcomes.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .evaluate_masked_curve_integral import (
        ID, MAX_BRANCHES, MAX_POINTS, TRACES, _paired_support, _format,
        eligible_width, exact, fields, interpolate, segments, unique_fields,
    )
    from .audit_trace_split_digests import read_bounded
else:
    from evaluate_masked_curve_integral import (
        ID, MAX_BRANCHES, MAX_POINTS, TRACES, _paired_support, _format,
        eligible_width, exact, fields, interpolate, segments, unique_fields,
    )
    from audit_trace_split_digests import read_bounded

PIN = re.compile(r"[0-9a-f]{64}")
BAND_KEYS = {"id", "lower_v", "upper_v", "min_observed_fraction", "min_common_of_observed"}
MAX_BANDS = 64


def clip(trace, lo, hi):
    support = []
    for segment in trace:
        left, right = max(lo, segment[0][0]), min(hi, segment[1][0])
        if left < right:
            support.append(((left, interpolate(segment, left)), (right, interpolate(segment, right))))
    return support


def band_report(traces, interval):
    lo, hi, observed_floor, common_floor = interval
    window = hi - lo
    prepared = [clip(trace, lo, hi) for trace in traces]
    observed = eligible_width(prepared[0])
    common, candidate, baseline = _paired_support(prepared)
    observed_fraction = observed / window
    common_fraction = common / observed if observed else None
    reasons = []
    if observed_fraction < observed_floor:
        reasons.append("OBSERVED_SUPPORT_BELOW_BAND_FLOOR")
    if common_fraction is None or common_fraction < common_floor:
        reasons.append("PAIRED_SUPPORT_BELOW_OBSERVED_FLOOR")
    passed = not reasons
    return {"status": "PASS" if passed else "HOLD", "reason_codes": reasons,
            "lower_v": _format(lo), "upper_v": _format(hi),
            "observed_domain_v": _format(observed), "common_domain_v": _format(common),
            "observed_fraction": _format(observed_fraction), "common_of_observed": _format(common_fraction),
            "candidate_mae_a": _format(candidate / common) if passed else None,
            "baseline_mae_a": _format(baseline / common) if passed else None,
            "candidate_minus_baseline_mae_a": _format((candidate - baseline) / common) if passed else None}


def evaluate(plan, receipt):
    fields(plan, {"branches"})
    fields(receipt, {"branches"})
    declared = plan["branches"]
    if type(declared) is not dict or not 1 <= len(declared) <= MAX_BRANCHES:
        raise ValueError("expected bounded branch roster")
    if any(type(key) is not str or not ID.fullmatch(key) for key in declared):
        raise ValueError("invalid branch identifier")
    fields(receipt["branches"], set(declared))
    reports, n_bands, n_points = {}, 0, 0
    for name, spec in sorted(declared.items()):
        fields(spec, {"direction", "max_gap_v", "bands"})
        direction, cap = spec["direction"], exact(spec["max_gap_v"])
        if direction not in ("INCREASING", "DECREASING") or cap <= 0:
            raise ValueError("invalid direction or maximum adjacent voltage gap")
        bands = spec["bands"]
        if type(bands) is not list or not 1 <= len(bands) <= MAX_BANDS - n_bands:
            raise ValueError("expected at least one band per branch within budget")
        n_bands += len(bands)
        parsed = {}
        for row in bands:
            fields(row, BAND_KEYS)
            ident = row["id"]
            if type(ident) is not str or not ID.fullmatch(ident) or ident in parsed:
                raise ValueError("invalid or duplicate band ID")
            a, b, o, c = (exact(row[k]) for k in ("lower_v", "upper_v",
                                                 "min_observed_fraction", "min_common_of_observed"))
            if a >= b or not 0 < o <= 1 or not 0 < c <= 1:
                raise ValueError("expected positive-width band and coverage floors in (0,1]")
            parsed[ident] = (a, b, o, c)
        measured = receipt["branches"][name]
        fields(measured, set(TRACES))
        traces = []
        for arm in TRACES:
            points = measured[arm]
            if type(points) is not list or len(points) > MAX_POINTS - n_points:
                raise ValueError("invalid trace or total point budget exceeded")
            n_points += len(points)
            traces.append(segments(points, direction == "INCREASING", cap))
        reports[name] = {k: band_report(traces, interval) for k, interval in sorted(parsed.items())}
    status = "PASS" if all(band["status"] == "PASS" for out in reports.values()
                           for band in out.values()) else "HOLD"
    return {"scope": "PREDECLARED_FOCAL_BAND_PAIRED_PWL_LOSS_NO_UNOBSERVED_INFERENCE",
            "status": status, "branches": reports}


def _pinned(path, external):
    if not PIN.fullmatch(external):
        raise ValueError("expected external lowercase SHA-256")
    raw = read_bounded(path)
    if sha256(raw).hexdigest() != external:
        raise ValueError("input SHA-256 differs from external pin")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    p.add_argument("--expected-receipt-sha256", required=True)
    a = p.parse_args(argv)
    try:
        report = {**evaluate(_pinned(a.plan, a.expected_plan_sha256),
                             _pinned(a.receipt, a.expected_receipt_sha256)),
                  "plan_sha256": a.expected_plan_sha256, "receipt_sha256": a.expected_receipt_sha256}
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        report = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
