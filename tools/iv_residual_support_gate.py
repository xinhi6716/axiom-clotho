"""Outcome-free empirical support for an I–V residual, not a safety guarantee.

The caller freezes positive per-feature scales, a dimensionless L-infinity
radius and a minimum count of distinct training processes. Supply each physical
training device once, with pre-read covariates and caller-certified closed
voltage intervals for each supported acquisition branch. An isolated measured
knot may be a singleton interval. Do not replace disconnected support by an
enclosing range. Empty branch maps mean no certified support for that device.

A held device first has to be within all training feature marginals. A process
then counts only if a *single* one of its devices is both feature-near and
voltage-supported on this branch. This does not certify interpolation between
devices, comparability of the group IDs or the physical validity of a correction.
"""
from bisect import bisect_right
import math
import re


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
_UNRESOLVED = {"unknown", "unreported", "not_reported", "n/a", "na", "null", "none"}
_MAX_NUMBER = 1e100
_MAX_FEATURES = 64
_MAX_DEVICES = 4096
_MAX_QUERIES = 50_000
_MAX_BRANCHES = 32
_MAX_INTERVALS = 200_000
_MAX_EVALS = 12_000_000


def _object(value, fields):
    if type(value) is not dict or value.keys() != set(fields):
        raise ValueError(f"expected exactly these fields: {', '.join(fields)}")


def _seq(value, low, high):
    if type(value) is not list or not low <= len(value) <= high:
        raise ValueError(f"expected list length in [{low}, {high}]")
    return value


def _id(value):
    if (type(value) is not str or not _ID.fullmatch(value)
            or value.casefold() in _UNRESOLVED):
        raise ValueError("expected resolved canonical identifier")
    return value


def _num(value):
    if (type(value) not in (int, float) or abs(value) > _MAX_NUMBER
            or not math.isfinite(value) or float(value) != value):
        raise ValueError("expected bounded, exactly representable finite numeric value")
    return float(value)


def _positive(value):
    result = _num(value)
    if not 1e-100 <= result:
        raise ValueError("feature scales and radius must be positive and at least 1e-100")
    return result


def _parse_known(known, width):
    seen = set()
    rows = []
    intervals_total = 0
    for row in _seq(known, 1, _MAX_DEVICES):
        _object(row, ("device_id", "process_id", "features", "branches"))
        device, process = _id(row["device_id"]), _id(row["process_id"])
        if device in seen:
            raise ValueError("duplicate training device")
        seen.add(device)
        features = tuple(_num(x) for x in _seq(row["features"], width, width))
        branches = {}
        spans = row["branches"]
        if type(spans) is not dict or len(spans) > _MAX_BRANCHES:
            raise ValueError("expected bounded training branch map")
        for branch, entries in spans.items():
            _id(branch)
            lows, highs = [], []
            for interval in _seq(entries, 1, _MAX_INTERVALS):
                if intervals_total >= _MAX_INTERVALS:
                    raise ValueError("training interval budget exceeded")
                intervals_total += 1
                lo, hi = map(_num, _seq(interval, 2, 2))
                if lo > hi or (highs and highs[-1] >= lo):
                    raise ValueError("voltage intervals must be ordered and separated")
                lows.append(lo)
                highs.append(hi)
            branches[branch] = lows, highs
        rows.append((process, features, branches))
    return rows, seen


def gate(plan, known, queries):
    """Return one eligibility receipt per query, in the given query order.

    Plan: {feature_scales: list[number], radius: number, min_processes: int}.
    Known: [{device_id, process_id, features, branches: {branch_id: [[lo, hi]]}}].
    Queries: [{device_id, branch_id, voltage_v, features}], with no label fields.
    """
    _object(plan, ("feature_scales", "radius", "min_processes"))
    scales = tuple(map(_positive, _seq(plan["feature_scales"], 1, _MAX_FEATURES)))
    radius = _positive(plan["radius"])
    need = plan["min_processes"]
    if type(need) is not int or not 1 <= need <= _MAX_DEVICES:
        raise ValueError("invalid minimum distinct process count")
    if len(_seq(known, 1, _MAX_DEVICES)) * len(
        _seq(queries, 1, _MAX_QUERIES)
    ) * len(scales) > _MAX_EVALS:
        raise ValueError("gate evaluation budget exceeded")
    rows, known_ids = _parse_known(known, len(scales))
    marginal = [(min(col), max(col)) for col in zip(*(row[1] for row in rows))]
    tolerance = tuple(s * radius for s in scales)

    out, seen, features_by_device = [], set(), {}
    for query in queries:
        _object(query, ("device_id", "branch_id", "voltage_v", "features"))
        device, branch = _id(query["device_id"]), _id(query["branch_id"])
        voltage = _num(query["voltage_v"])
        features = tuple(_num(x) for x in _seq(query["features"], len(scales), len(scales)))
        key = device, branch, voltage
        if device in known_ids or key in seen:
            raise ValueError("held device overlap or repeated query knot")
        if features_by_device.setdefault(device, features) != features:
            raise ValueError("held device features disagree across query knots")
        seen.add(key)

        support = set()
        if any(not lo <= x <= hi for x, (lo, hi) in zip(features, marginal)):
            reason = "OUTSIDE_TRAINING_FEATURE_MARGINALS"
        else:
            for process, near, branches in rows:
                if process in support or branch not in branches:
                    continue
                lows, highs = branches[branch]
                k = bisect_right(lows, voltage) - 1
                if k < 0 or voltage > highs[k]:
                    continue
                if all(abs(x-y) <= t for x, y, t in zip(features, near, tolerance)):
                    support.add(process)
            reason = "SUPPORTED" if len(support) >= need else "INSUFFICIENT_LOCAL_PROCESS_SUPPORT"
        out.append({
            "device_id": device,
            "branch_id": branch,
            "voltage_v": voltage,
            "eligible": reason == "SUPPORTED",
            "reason": reason,
            "supporting_process_ids": sorted(support),
        })
    return out
