#!/usr/bin/env python3
"""Audit read-at-voltage support as an ordered recorded branch is thinned.

No branch sorting, extrapolation, interpolation over a frozen support-gap
limit, or invention of a single visit on a possibly reversed branch.
Interpolation here describes the piecewise-linear recorded representation,
not the underlying device or a bound on its unobserved current. BRANCH_ANCHORED
(the legacy default) forces both branch endpoints and restarts phase at each
branch. RECORD_GLOBAL_STRIDE instead retains only zero-based record indices
congruent to the phase modulo the factor, across all branches; it never
forces a branch boundary. The phase origin is the first pinned CSV row, not
a hardware trigger or pre-export sample index. Neither convention models
physical acquisition.
"""
import argparse
from bisect import bisect_left
import csv
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_trace_phase_decimation import MAX_FACTOR, MAX_FACTORS, parse_trace, pinned, unique_pairs
    from .predict_curve_from_saved_ridge import IDENT, fields, items, match, query_number
else:
    from audit_trace_phase_decimation import MAX_FACTOR, MAX_FACTORS, parse_trace, pinned, unique_pairs
    from predict_curve_from_saved_ridge import IDENT, fields, items, match, query_number

MAX_BRANCHES = 32
MAX_TARGETS = 64
MAX_PROBES = 20_000
MAX_INDEX_WORK = 150_000
BRANCH_ANCHORED = "BRANCH_ANCHORED"
RECORD_GLOBAL_STRIDE = "RECORD_GLOBAL_STRIDE"


def unique_rows(rows, keys):
    result = {}
    for row in rows:
        fields(row, keys)
        name = row["id"]
        if not match(name, IDENT) or name in result:
            raise ValueError("invalid or repeated frozen ID")
        result[name] = row
    return result


def held(status, indices=None, width=None):
    return {"status": status, "current_A": None, "bracket_indices": indices,
            "bracket_width_V": None if width is None else str(width)}


def evaluate(rows, indices, oriented, target, gap):
    pos = bisect_left(oriented, target)
    if pos < len(indices) and oriented[pos] == target:
        i = indices[pos]
        return {**held("EXACT_RETAINED_SAMPLE", [i, i], 0), "current_A": str(rows[i][2])}
    if pos == 0 or pos == len(indices):
        return held("HOLD_UNBRACKETED")
    i, j = indices[pos - 1:pos + 1]
    v0, v1 = oriented[pos - 1:pos + 1]
    width = v1 - v0
    if width > gap:
        return held("HOLD_BRACKET_TOO_WIDE", [i, j], width)
    alpha = (target - v0) / width
    return {**held("INTERPOLATED_RECORDED_BRANCH", [i, j], width),
            "current_A": str(rows[i][2] + alpha * (rows[j][2] - rows[i][2]))}


def audit(raw, plan):
    keys = {"trace_sha256", "branches", "targets", "factors"}
    if type(plan) is not dict or plan.keys() not in (keys, keys | {"phase_mode"}):
        raise ValueError("invalid frozen readout plan fields")
    mode = plan.get("phase_mode", BRANCH_ANCHORED)
    if mode not in (BRANCH_ANCHORED, RECORD_GLOBAL_STRIDE):
        raise ValueError("invalid or unknown frozen phase mode")
    if plan["trace_sha256"] != sha256(raw).hexdigest():
        raise ValueError("frozen plan refers to different trace bytes")
    rows = parse_trace(raw)
    branches = unique_rows(items(plan["branches"], 1, MAX_BRANCHES),
                           {"id", "start", "end", "direction"})
    targets = unique_rows(items(plan["targets"], 1, MAX_TARGETS),
                          {"id", "branch", "voltage_V", "max_bracket_V"})
    factors = items(plan["factors"], 1, MAX_FACTORS)
    if (any(type(k) is not int or not 2 <= k <= MAX_FACTOR for k in factors)
        or len(set(factors)) != len(factors)):
        raise ValueError("invalid or repeated phase factor")
    phases = [(k, i) for k in sorted(factors) for i in range(k)]
    if len(targets) * (1 + len(phases)) > MAX_PROBES:
        raise ValueError("branch probe budget exceeded")
    work = 0
    for branch in branches.values():
        first, last = branch["start"], branch["end"]
        if (type(first) is not int or type(last) is not int or not 0 <= first < last < len(rows)
            or branch["direction"] not in ("INCREASING", "DECREASING")):
            raise ValueError("invalid frozen branch indices or orientation")
        work += (last - first + 1) * (1 + len(factors)) + 2 * len(phases)
    if work > MAX_INDEX_WORK:
        raise ValueError("branch index work budget exceeded")

    by_branch = {key: [] for key in branches}
    for ident in sorted(targets):
        q = targets[ident]
        name = q["branch"]
        if type(name) is not str or name not in by_branch:
            raise ValueError("target branch not in frozen plan")
        voltage, gap = map(query_number, (q["voltage_V"], q["max_bracket_V"]))
        if gap < 0:
            raise ValueError("negative bracket width allowance")
        by_branch[name].append((ident, voltage, gap))
    if any(not task for task in by_branch.values()):
        raise ValueError("every declared branch needs a frozen target")

    reports = []
    for name in sorted(branches):
        b = branches[name]
        start, end = b["start"], b["end"]
        sign = 1 if b["direction"] == "INCREASING" else -1
        full = list(range(start, end + 1))
        oriented = [sign * rows[i][1] for i in full]
        monotone = all(a < b for a, b in zip(oriented, oriented[1:]))
        for ident, target, gap in by_branch[name]:
            reports.append({"id": ident, "branch": name, "phase_results": [],
                            "full": (evaluate(rows, full, oriented, sign*target, gap)
                                     if monotone else held("HOLD_NONMONOTONE"))})
        active = reports[-len(by_branch[name]):]
        for k, phase in phases:
            if mode == RECORD_GLOBAL_STRIDE:
                retained = list(range(start + (phase - start) % k, end + 1, k))
            else:
                first = phase if phase else k
                retained = [start, *range(start + first, end, k), end]
            sweep = [sign * rows[i][1] for i in retained] if monotone else []
            for report, (_, target, gap) in zip(active, by_branch[name], strict=True):
                outcome = (evaluate(rows, retained, sweep, sign*target, gap)
                           if monotone else held("HOLD_NONMONOTONE"))
                report["phase_results"].append({"factor": k, "phase": phase, "retained": len(retained),
                                                **outcome})
    return {"scope": "RECORDED_BRANCH_READOUT_PHASE_SUPPORT_NOT_PHYSICAL_TRUTH",
            "phase_mode": mode,
            "targets": sorted(reports, key=lambda r: r["id"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "plan"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    a = parser.parse_args()
    try:
        raw = pinned(a.trace, a.expected_trace_sha256)
        plan = json.loads(pinned(a.plan, a.expected_plan_sha256), object_pairs_hook=unique_pairs)
        result = audit(raw, plan)
    except (OSError, ValueError, RecursionError, csv.Error, ArithmeticError) as exc:
        parser.exit(2, f"branch readout audit unavailable: {exc}\n")
    print(json.dumps({**result, "trace_sha256": a.expected_trace_sha256,
                      "plan_sha256": a.expected_plan_sha256}, sort_keys=True))


if __name__ == "__main__":
    main()
