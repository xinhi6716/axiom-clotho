#!/usr/bin/env python3
"""Compare observed and predicted operating-current transition brackets.

Inputs to the CLI are separately SHA-256-pinned JSON documents. The design
contains arms and rows with device_id, process_id, branch_id, threshold_a,
scan_direction, transition and predictions (arm -> points). Evidence has rows
with those same three IDs and observed points. A point is
{"voltage_v": number, "current_a": number or null}, in acquisition order.
Null must retain the planned knot, e.g. for compliance or unavailable current.

All arms use the exact observed voltage roster for each branch. A transition
is one strict side change of |I| against a positive predeclared threshold.
Exact equality runs are reported, not interpolated. A touch on the same side
is not a transition; runs at the scan boundary, missing knots, or multiple
side changes are unresolved. A bracket is sampled evidence for this operating
threshold, not a physical SET/RESET voltage, and says nothing about unseen
oscillations between knots. Symmetric bracket distance penalizes shifted or
widened predictions; it is not a point error or a coverage probability.
"""
import argparse
from collections import Counter, defaultdict
import json
from math import fsum, isfinite
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _pinned
else:
    from evaluate_curve_population_contrast import _pinned

MAX_POINTS = 20_000
MAX_TOTAL_POINTS = 200_000
MAX_ROWS = 4_096
IDS = {"device_id", "process_id", "branch_id"}
PLAN_FIELDS = IDS | {"threshold_a", "scan_direction", "transition", "predictions"}


def _fields(value, expected):
    if type(value) is not dict or value.keys() != expected:
        raise ValueError("unexpected switch-bracket fields")


def _id(value):
    if (type(value) is not str or not value.strip() or len(value) > 128
            or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in value)):
        raise ValueError("invalid switch-bracket identifier")
    return value


def _number(value):
    if type(value) not in (int, float) or abs(value) > 1e100:
        raise ValueError("expected a bounded finite numeric value")
    x = float(value)
    if not isfinite(x) or x != value:
        raise ValueError("expected a bounded finite numeric value without rounding")
    return x


def _nodes(points, direction):
    if type(direction) is not str or direction not in ("ascending", "descending"):
        raise ValueError("scan_direction must be ascending or descending")
    if type(points) is not list or not 2 <= len(points) <= MAX_POINTS:
        raise ValueError("expected a bounded scan with at least two planned knots")
    v, i = [], []
    for row in points:
        _fields(row, {"voltage_v", "current_a"})
        v.append(_number(row["voltage_v"]))
        value = row["current_a"]
        i.append(None if value is None else _number(value))
    asc = direction == "ascending"
    if any(not (a < b if asc else a > b) for a, b in zip(v, v[1:])):
        raise ValueError("voltage knots must strictly follow the declared acquisition direction")
    return v, i


def _decode(v, currents, threshold_a, transition):
    threshold = _number(threshold_a)
    if threshold <= 0:
        raise ValueError("threshold_a must be positive")
    if type(transition) is not str or transition not in ("rising", "falling"):
        raise ValueError("transition must be rising or falling")
    oriented = [None if i is None else (abs(i) > threshold) - (abs(i) < threshold)
                for i in currents]
    missing = [k for k, side in enumerate(oriented) if side is None]
    equals = []
    for k, side in enumerate(oriented):
        if side == 0:
            if equals and equals[-1][1] == k - 1:
                equals[-1][1] = k
            else:
                equals.append([k, k])
    result = {"state": None, "bracket_v": None, "scan_pair_indices": None,
              "equality_runs_scan_indices": equals, "missing_nodes": len(missing),
              "strict_side_changes": None}
    if missing:
        return dict(result, state="UNRESOLVED_MISSING_KNOTS", first_missing_scan_index=missing[0])
    if oriented[0] == 0 or oriented[-1] == 0:
        return dict(result, state="UNRESOLVED_BOUNDARY_EQUALITY")
    strict = [(i, side) for i, side in enumerate(oriented) if side != 0]
    changes = [(a, b, s) for (a, s), (b, t) in zip(strict, strict[1:]) if s != t]
    result["strict_side_changes"] = len(changes)
    if len(changes) > 1:
        return dict(result, state="UNRESOLVED_MULTIPLE_TRANSITIONS")
    pre_side = -1 if transition == "rising" else 1
    if not changes:
        state = "NO_STRICT_TRANSITION" if oriented[0] == pre_side else "STARTS_ON_TRIGGER_SIDE"
        return dict(result, state=state)
    j, k, before = changes[0]
    if before != pre_side:
        return dict(result, state="OPPOSITE_TRANSITION_ONLY")
    lo, hi = sorted((v[j], v[k]))
    return dict(result, state="BRACKETED", bracket_v=[lo, hi], scan_pair_indices=[j, k],
                bracket_width_v=hi - lo)


def crossing_bracket(points, threshold_a, scan_direction, transition):
    """Return a strict sampled transition bracket or explicit non-scoreable state."""
    v, currents = _nodes(points, scan_direction)
    return _decode(v, currents, threshold_a, transition)


def _index(rows, fields):
    if type(rows) is not list or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("expected a bounded, nonempty switch-branch roster")
    by_key, process_by_device = {}, {}
    for row in rows:
        _fields(row, fields)
        device, branch, process = (_id(row[k]) for k in ("device_id", "branch_id", "process_id"))
        key = (device, branch)
        if key in by_key:
            raise ValueError("duplicate physical device/branch")
        if process_by_device.setdefault(device, process) != process:
            raise ValueError("a physical device cannot belong to multiple processes")
        by_key[key] = row
    return by_key


def _mean(seq):
    return fsum(seq) / len(seq)


def _macro(groups, arms):
    # Equal process, then equal physical device, then equal eligible branch.
    return {arm: _mean([
        _mean([_mean([r[arm] for r in branches]) for branches in devices.values()])
        for devices in groups.values()
    ]) if groups else None for arm in arms}


def compare(rows, arms):
    """Compare strict brackets on paired support; unmatched branches never win."""
    if type(arms) is not list or not 2 <= len(arms) <= 12:
        raise ValueError("expected 2 to 12 named prediction arms")
    labels = sorted(map(_id, arms))
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate prediction arm")
    indexed = _index(rows, PLAN_FIELDS | {"observed"})
    coverage = {a: {"bracketed": 0, "bracketed_when_observed_bracketed": 0,
                    "states": Counter()} for a in labels}
    groups = defaultdict(lambda: defaultdict(list))
    observed_states = Counter()
    entries = []
    total_points = 0
    for (device, branch), row in sorted(indexed.items()):
        process = row["process_id"]
        direction, threshold, transition = (row[k] for k in ("scan_direction", "threshold_a", "transition"))
        obs_points = row["observed"]
        predictions = row["predictions"]
        _fields(predictions, set(labels))

        v, current = _nodes(obs_points, direction)
        total_points += len(v) * (1 + len(labels))
        if total_points > MAX_TOTAL_POINTS:
            raise ValueError("switch comparison knot budget exceeded")
        observed = _decode(v, current, threshold, transition)
        observed_states[observed["state"]] += 1
        actual = observed["bracket_v"]
        predicted = {}
        loss = {}
        for arm in labels:
            pv, pi = _nodes(predictions[arm], direction)
            if pv != v:
                raise ValueError("arm must retain exactly the observed acquisition voltage knots")
            result = _decode(pv, pi, threshold, transition)
            predicted[arm] = result
            coverage[arm]["states"][result["state"]] += 1
            band = result["bracket_v"]
            if band is not None:
                coverage[arm]["bracketed"] += 1
            if band is not None and actual is not None:
                coverage[arm]["bracketed_when_observed_bracketed"] += 1
                loss[arm] = max(abs(x - y) for x, y in zip(band, actual))
        paired = len(loss) == len(labels)
        if paired:
            groups[process][device].append(loss)
        entries.append({"device_id": device, "process_id": process, "branch_id": branch,
                        "observed": observed, "predictions": predicted,
                        "common_scored": paired,
                        "paired_bracket_distance_v": loss if paired else None})

    common = sum(e["common_scored"] for e in entries)
    complete = common == len(entries)
    macro = _macro(groups, labels)
    return {"scope": "COMMON_ACQUISITION_KNOT_STRICT_OPERATING_CURRENT_BRACKETS",
            "status": "COMPLETE" if complete else "HOLD_NO_FULL_PAIRED_SUPPORT",
            "planned_branches": len(entries),
            "planned_devices": len({e["device_id"] for e in entries}),
            "planned_processes": len({e["process_id"] for e in entries}),
            "observed_states": dict(sorted(observed_states.items())),
            "prediction_coverage": coverage,
            "common_scored_branches": common,
            "common_scored_devices": sum(len(devices) for devices in groups.values()),
            "common_scored_processes": len(groups),
            "common_only_macro_hausdorff_v": macro,
            "full_roster_macro_hausdorff_v": macro if complete else None,
            "rows": entries}


def compare_pinned(design, evidence):
    _fields(design, {"arms", "rows"})
    _fields(evidence, {"rows"})
    plans = _index(design["rows"], PLAN_FIELDS)
    observations = _index(evidence["rows"], IDS | {"observed"})
    if plans.keys() != observations.keys():
        raise ValueError("observed evidence must retain exactly the frozen device/branch roster")
    rows = []
    for key in plans:
        plan, obs = plans[key], observations[key]
        if plan["process_id"] != obs["process_id"]:
            raise ValueError("observed process must match the frozen design")
        rows.append(dict(plan, observed=obs["observed"]))
    return compare(rows, design["arms"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "evidence"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = compare_pinned(_pinned(args.design, args.expected_design_sha256),
                                _pinned(args.evidence, args.expected_evidence_sha256))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    result.update(design_sha256=args.expected_design_sha256, evidence_sha256=args.expected_evidence_sha256)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
