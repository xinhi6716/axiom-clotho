#!/usr/bin/env python3
"""Score branch-tagged I–V curves on shared observed voltage support.

JSON format: {"min_common_fraction": "0.8", "branches": {ID: {
"direction": "INCREASING" or "DECREASING", "max_gap_v": "0.25",
"observed": [[V,I], ...], "candidate": [[V,I], ...],
"baseline": [[V,I], ...]}}}. Currents are in amperes; voltages in volts.
Exact decimals or rational strings and bounded integers are accepted. Use null current for a masked
node. A segment exists only between adjacent unmasked nodes within the gap cap.
Different grids are allowed. A branch must be monotonic in scan order; label
different sweeps/branches separately. Never infer a segment across missing data.

Error is absolute after linear interpolation, integrated only on the common
support of all three traces. Coverage divides that domain by observed segment
length, not by the bounding range. Scores condition on measured support and
piecewise linear interpolation, not unobserved device behavior. Equal-branch
macro scores are returned only when every declared branch is sufficiently
covered. Freeze gap, branch roster, and coverage policy before evaluating.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
    from .audit_wafer_paired_randomization import _enforce_budget
else:
    from audit_paired_current_dwell import number, unique_fields
    from audit_wafer_paired_randomization import _enforce_budget

ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}")
RATIONAL = re.compile(r"-?[0-9]{1,640}/[1-9][0-9]{0,639}")
TRACES = ("observed", "candidate", "baseline")
MAX_POINTS = 20_000
MAX_BYTES = 2_000_000
MAX_BRANCHES = 64


def fields(value, names):
    if type(value) is not dict or value.keys() != names:
        raise ValueError("unexpected curve score fields")


def exact(value):
    if type(value) is str and len(value) <= 1282 and RATIONAL.fullmatch(value):
        return _enforce_budget(Fraction(value))
    return number(value)


def eligible_width(trace):
    total = Fraction(0)
    for segment in trace:
        total = _enforce_budget(total + length(segment))
    return total


def segments(rows, ascending, cap):
    if type(rows) is not list or not 2 <= len(rows) <= MAX_POINTS:
        raise ValueError("each branch trace needs 2 to 20000 ordered nodes")
    nodes = []
    for row in rows:
        if type(row) is not list or len(row) != 2:
            raise ValueError("expected [voltage, current or null]")
        voltage, current = row
        point = exact(voltage), None if current is None else exact(current)
        if nodes and not (nodes[-1][0] < point[0] if ascending else nodes[-1][0] > point[0]):
            raise ValueError("branch grid must be strictly monotonic in its declared direction")
        nodes.append(point)
    if not ascending:
        nodes.reverse()
    return [(a, b) for a, b in zip(nodes, nodes[1:])
            if a[1] is not None and b[1] is not None and b[0] - a[0] <= cap]


def length(segment):
    return segment[1][0] - segment[0][0]


def interpolate(segment, voltage):
    (v0, i0), (_, i1) = segment
    return i0 + (i1 - i0) * (voltage - v0) / length(segment)


def area(left, right, width):
    lo, hi = abs(left), abs(right)
    if left * right >= 0:
        return width * (lo + hi) / 2
    # Opposite signs: split the two triangles at the zero of the linear error.
    return width * (lo * lo + hi * hi) / (2 * (lo + hi))


def _paired_support(traces):
    idx = [0, 0, 0]
    common = candidate = baseline = Fraction(0)
    while all(n < len(trace) for n, trace in zip(idx, traces)):
        obs, can, base = triplet = [trace[n] for n, trace in zip(idx, traces)]
        left, right = max(s[0][0] for s in triplet), min(s[1][0] for s in triplet)
        if left < right:
            obs_left, obs_right = interpolate(obs, left), interpolate(obs, right)
            width = right - left
            common = _enforce_budget(common + width)
            candidate = _enforce_budget(candidate + area(interpolate(can, left) - obs_left,
                                                         interpolate(can, right) - obs_right, width))
            baseline = _enforce_budget(baseline + area(interpolate(base, left) - obs_left,
                                                       interpolate(base, right) - obs_right, width))
        for i, seg in enumerate(triplet):
            if seg[1][0] == right:
                idx[i] += 1
    return common, candidate, baseline


def _format(value):
    return None if value is None else str(_enforce_budget(value))


def evaluate(payload):
    fields(payload, {"min_common_fraction", "branches"})
    minimum = exact(payload["min_common_fraction"])
    if not 0 < minimum <= 1:
        raise ValueError("minimum common coverage must be in (0,1]")
    branches = payload["branches"]
    if type(branches) is not dict or not 1 <= len(branches) <= MAX_BRANCHES:
        raise ValueError("expected a bounded nonempty named branch roster")
    if any(type(name) is not str or not ID.fullmatch(name) for name in branches):
        raise ValueError("invalid branch ID")
    reports, totals = {}, [Fraction(0), Fraction(0)]
    point_count = 0
    for name, branch in sorted(branches.items()):
        fields(branch, {"direction", "max_gap_v", *TRACES})
        direction, cap = branch["direction"], exact(branch["max_gap_v"])
        if direction not in ("INCREASING", "DECREASING") or cap <= 0:
            raise ValueError("require a branch direction and positive voltage gap limit")
        prepared = []
        for tag in TRACES:
            trace = segments(branch[tag], direction == "INCREASING", cap)
            point_count += len(branch[tag])
            if point_count > MAX_POINTS:
                raise ValueError("maximum total trace points exceeded")
            prepared.append(trace)
        observed, can_width, base_width = map(eligible_width, prepared)
        common, can_area, base_area = _paired_support(prepared)
        fraction = common / observed if observed else None
        ready = fraction is not None and fraction >= minimum
        averages = (can_area / common, base_area / common) if common else (None, None)
        if ready:
            totals = [_enforce_budget(x + y) for x, y in zip(totals, averages)]
        reports[name] = {
            "status": "PASS" if ready else "HOLD",
            "reason": ("NO_OBSERVED_SEGMENT" if not observed else
                       "INSUFFICIENT_COMMON_SUPPORT" if not ready else None),
            "observed_domain_v": _format(observed),
            "candidate_domain_v": _format(can_width),
            "baseline_domain_v": _format(base_width),
            "common_domain_v": _format(common), "common_fraction": _format(fraction),
            "candidate_integral_a_v": _format(can_area) if common else None,
            "baseline_integral_a_v": _format(base_area) if common else None,
            "candidate_mae_a_on_common": _format(averages[0]),
            "baseline_mae_a_on_common": _format(averages[1]),
        }
    passed = all(r["status"] == "PASS" for r in reports.values())
    return {
        "scope": "DECLARED_PWL_OBSERVED_COMMON_DOMAIN_ONLY",
        "status": "PASS" if passed else "HOLD", "branches": reports,
        "min_common_fraction": str(minimum),
        "macro_equal_branch_candidate_mae_a": _format(totals[0] / len(branches)) if passed else None,
        "macro_equal_branch_baseline_mae_a": _format(totals[1] / len(branches)) if passed else None,
        "macro_candidate_minus_baseline_mae_a": _format((totals[0] - totals[1]) / len(branches))
        if passed else None,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("curves", type=Path)
    args = p.parse_args(argv)
    try:
        with args.curves.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
        if not 0 < len(raw) <= MAX_BYTES:
            raise ValueError("curve JSON must be nonempty and bounded")
        result = evaluate(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
