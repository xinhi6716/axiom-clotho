#!/usr/bin/env python3
"""Compare frozen event-voltage intervals using the same uncertain truth.

Per-row score is predictive width plus (2/alpha) times the distance from
the realized voltage to the closed predictive interval. This tool bounds
the paired score, not event probability or coverage of future devices.
Sharp aggregate bounds assume each device/branch event can vary separately
within its own observed bracket. Use null to declare unavailable support.
With --distinguish-hold, exit 0 means complete, 1 means valid but
unresolved, and 2 means invalid. Without it both incomplete and invalid
exit 2 as before; a valid unresolved result still emits its full receipt.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import budget, number
    from .evaluate_curve_population_contrast import _id, _keys, _pinned
else:
    from audit_paired_current_dwell import budget, number
    from evaluate_curve_population_contrast import _id, _keys, _pinned

MAX_ROWS = 4096
MARGIN = "candidate_minus_baseline_interval_score_bounds_v"


def _rows(raw, fields):
    if type(raw) is not list or not 1 <= len(raw) <= MAX_ROWS:
        raise ValueError("expected a bounded nonempty row roster")
    indexed = {}
    for row in raw:
        _keys(row, fields | {"device", "branch"})
        key = (_id(row["device"]), _id(row["branch"]))
        if key in indexed:
            raise ValueError("duplicate device/branch row")
        indexed[key] = row
    return indexed


def _interval(raw):
    if raw is None:
        return None
    if type(raw) is not list or len(raw) != 2:
        raise ValueError("expected two closed interval endpoints or null")
    lo, hi = map(number, raw)
    if hi < lo:
        raise ValueError("reversed voltage interval")
    return lo, hi


def _str_bounds(values):
    return None if values is None else [str(value) for value in values]


def _coverage(truth, prediction):
    if truth is None or prediction is None:
        return "UNRESOLVED"
    u, v = truth
    lo, hi = prediction
    if lo <= u <= v <= hi:
        return "CERTAIN_COVER"
    return "CERTAIN_MISS" if v < lo or hi < u else "AMBIGUOUS"


def _difference(truth, candidate, baseline, multiplier):
    lo, hi = truth
    points = {lo, hi}
    points.update(x for x in (*candidate, *baseline) if lo < x < hi)

    def score(t, bracket):
        a, b = bracket
        return b - a + multiplier * max(Fraction(0), a - t, t - b)

    values = [(score(t, candidate) - score(t, baseline), t) for t in points]
    mn, l_witness = min(values)
    mx, h_witness = max(values, key=lambda v: (v[0], -v[1]))
    budget(mn, mx)
    return (mn, mx), (l_witness, h_witness)


def _mean_bounds(parts):
    sums = [Fraction(0), Fraction(0)]
    for lo, hi in parts:
        sums[0] += lo
        sums[1] += hi
        budget(*sums)
    return tuple(x / len(parts) for x in sums)


def evaluate(payload):
    _keys(payload, {"alpha", "rows"})
    alpha = number(payload["alpha"])
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    rows = _rows(payload["rows"], {"observed", "candidate", "baseline"})
    grouped = defaultdict(list)
    entries = []
    for (device, branch), row in sorted(rows.items()):
        obs, candidate, baseline = map(_interval, (row["observed"], row["candidate"], row["baseline"]))
        missing = [name for name, band in zip(("observed", "candidate", "baseline"),
                                             (obs, candidate, baseline), strict=True)
                   if band is None]
        bounds, witnesses = (None, None) if missing else _difference(obs, candidate, baseline, 2 / alpha)
        grouped[device].append(bounds)
        entries.append({"device": device, "branch": branch, "unresolved_inputs": missing,
                        MARGIN: _str_bounds(bounds), "extremal_observed_witnesses_v": _str_bounds(witnesses),
                        "candidate_coverage": _coverage(obs, candidate),
                        "baseline_coverage": _coverage(obs, baseline)})
    devices, complete = {}, []
    for device, branches in grouped.items():
        resolved = [b for b in branches if b is not None]
        bounds = _mean_bounds(resolved) if len(resolved) == len(branches) else None
        if bounds is not None:
            complete.append(bounds)
        devices[device] = {"planned_events": len(branches), "paired_events": len(resolved),
                           MARGIN: _str_bounds(bounds)}
    combined = _mean_bounds(complete) if len(complete) == len(devices) else None
    order = None
    if combined is not None:
        lo, hi = combined
        order = ("CANDIDATE_STRICTLY_LOWER" if hi < 0 else "BASELINE_STRICTLY_LOWER" if lo > 0
                 else "ALWAYS_EQUAL" if lo == hi == 0 else "NO_STRICT_UNIFORM_ORDER")
    return {"scope": "PAIRED_INTERVAL_SCORE_CARTESIAN_DEVICE_BRANCH_EVENT_BRACKETS",
            "status": "PASS" if combined is not None else "HOLD", "rows": entries,
            "alpha": str(alpha), "devices": devices, "planned_events": len(entries),
            "paired_events": sum(not row["unresolved_inputs"] for row in entries),
            "planned_devices": len(devices), "paired_devices": len(complete),
            MARGIN: _str_bounds(combined), "robust_ordering": order}


def evaluate_pinned(design, evidence):
    _keys(design, {"alpha", "rows"})
    _keys(evidence, {"rows"})
    plan = _rows(design["rows"], {"candidate", "baseline"})
    actual = _rows(evidence["rows"], {"observed"})
    if plan.keys() != actual.keys():
        raise ValueError("evidence must retain exactly the frozen roster; declare missing as null")
    return evaluate({"alpha": design["alpha"], "rows": [
        dict(row, observed=actual[key]["observed"]) for key, row in plan.items()
    ]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "evidence"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    parser.add_argument("--distinguish-hold", action="store_true",
                        help="return 1 for valid unresolved evidence instead of the legacy 2")
    args = parser.parse_args(argv)
    try:
        result = evaluate_pinned(_pinned(args.design, args.expected_design_sha256),
                                 _pinned(args.evidence, args.expected_evidence_sha256))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    result.update(design_sha256=args.expected_design_sha256, evidence_sha256=args.expected_evidence_sha256)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else (1 if args.distinguish_hold else 2)


if __name__ == "__main__":
    raise SystemExit(main())
