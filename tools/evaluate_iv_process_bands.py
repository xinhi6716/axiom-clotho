#!/usr/bin/env python3
"""Evaluate frozen signed I–V bands at the physical process-group level.

Use only after sealing the target band's issuance and inspecting its model and
role provenance. A group succeeds only when every declared device/knot is
inside a *finite* band. Missing observed current is unknown, except that any
known miss already disproves joint coverage. An abstention is not a successful
finite band. Knotwise rates are descriptive and do not certify a whole curve.
"""
from collections import defaultdict
import math

if __package__:
    from .iv_group_band_design import role_devices, validate_plan
else:
    from iv_group_band_design import role_devices, validate_plan


KEYS = {"device_id", "branch_id", "voltage_v"}
TRUTH = KEYS | {"current_a"}
BAND = TRUTH | {"lower_a", "upper_a", "state"}


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("expected finite numeric signed I–V measurement")
    try:
        result = float(value)
    except OverflowError as e:
        raise ValueError("number exceeds binary64 range") from e
    if not math.isfinite(result) or (type(value) is int and int(result) != value):
        raise ValueError("expected a finite binary64 numeric value")
    return result


def _optional(value):
    return None if value is None else _number(value)


def _rows(raw, expected, fields, description):
    if type(raw) is not list or len(raw) > len(expected):
        raise ValueError(f"{description} rows exceed the target enrollment or are malformed")
    out = {}
    for row in raw:
        if type(row) is not dict or row.keys() != fields:
            raise ValueError(f"unexpected {description} row fields")
        d, b = row["device_id"], row["branch_id"]
        if type(d) is not str or type(b) is not str:
            raise ValueError("row identity must match a declared device and branch")
        k = d, b, _number(row["voltage_v"])
        if k not in expected or k in out:
            raise ValueError(f"duplicate or off-roster {description} knot")
        out[k] = row
    return out


def _ratio(n, d):
    return n / d if d else None


def evaluate(plan, bands, truth):
    """Compare frozen applied band rows and measured truth on the exact design.

    All target band keys are mandatory; an unissued group has null endpoints at
    every knot. Truth can be sparse (or explicitly null). Its missing values can
    only widen the reported success bounds, never turn missing into coverage.
    """
    validate_plan(plan)
    target = role_devices(plan, "target")
    coords = [(r["branch_id"], _number(r["voltage_v"])) for r in plan["grid"]]
    groups = defaultdict(list)
    for d, g in target.items():
        groups[g].extend((d, b, v) for b, v in coords)
    expected = {k for keys in groups.values() for k in keys}
    predicted = _rows(bands, expected, BAND, "band")
    if predicted.keys() != expected:
        raise ValueError("every target knot requires an explicit issuance row")
    observed = {k: _optional(rr["current_a"])
                for k, rr in _rows(truth, expected, TRUTH, "truth").items()}
    finite_groups = fully_scored = known_hits = known_misses = unresolved = 0
    fully_scored_hits = 0
    observed_knots = covered_knots = finite_knots = paired_knots = 0
    by_group = []
    for g, keys in sorted(groups.items()):
        issued, missing, states = [], 0, set()
        for k in keys:
            row = predicted[k]
            state = row["state"]
            if type(state) is not str or not state or len(state) > 120 or not state.isprintable():
                raise ValueError("invalid issuance state")
            states.add(state)
            lo, hi, mid = map(_optional, (row["lower_a"], row["upper_a"], row["current_a"]))
            if (lo is not None) != (state == "FINITE_GROUP_BAND"):
                raise ValueError("issuance state disagrees with endpoint availability")
            y = observed.get(k)
            if y is not None:
                observed_knots += 1
            if (lo is None) != (hi is None):
                raise ValueError("incomplete endpoint pair")
            if lo is None:
                continue
            if mid is None or not lo <= mid <= hi:
                raise ValueError("finite endpoints must enclose the finite forecast center")
            if y is None:
                missing += 1
            issued.append((hi-lo, None if y is None else lo <= y <= hi))
        n = len(issued)
        if len(states) != 1:
            raise ValueError("one process group requires one issuance state")
        if n not in (0, len(keys)):
            raise ValueError("partial issuance does not define a whole-process band")
        seen = n - missing
        hits = sum(is_hit is True for _, is_hit in issued)
        missed = seen-hits
        finite_knots += n
        paired_knots += seen
        covered_knots += hits
        max_width = max((w for w, _ in issued), default=None)
        width_status = None if max_width is None else (
            "FINITE" if math.isfinite(max_width) else "OVERFLOW")
        if width_status == "OVERFLOW":
            max_width = None
        if not n:
            status = "ABSTAINED"
        else:
            finite_groups += 1
            fully_scored += not missing
            if missed:
                known_misses += 1
                status = "MISSED"
            elif missing:
                unresolved += 1
                status = "UNKNOWN_OBSERVATION"
            else:
                known_hits += 1
                fully_scored_hits += 1
                status = "COVERED"
        by_group.append({"group_id": g, "status": status,
                         "planned_knots": len(keys), "finite_knots": n,
                         "observed_knots_in_finite_band": seen,
                         "covered_knots": hits, "missed_knots": missed,
                         "max_width_a": max_width, "width_status": width_status})
    count = len(groups)
    return {
        "scope": "FIXED_GRID_FINITE_WHOLE_PROCESS_BANDS",
        "groups": by_group,
        "planned_groups": count,
        "finite_groups": finite_groups,
        "fully_scored_finite_groups": fully_scored,
        "known_covered_groups": known_hits,
        "known_missed_groups": known_misses,
        "unknown_observation_groups": unresolved,
        "abstained_groups": count - finite_groups,
        "coverage_among_fully_scored_finite": _ratio(fully_scored_hits, fully_scored),
        "coverage_bounds_among_finite": (
            [_ratio(known_hits, finite_groups), _ratio(known_hits + unresolved, finite_groups)]
            if finite_groups else None),
        "finite_coverage_bounds_all_enrolled": [
            _ratio(known_hits, count), _ratio(known_hits + unresolved, count)],
        "knotwise_descriptive": {
            "planned": len(expected), "finite": finite_knots, "observed": observed_knots,
            "observed_and_finite": paired_knots, "covered": covered_knots,
            "coverage_among_observed_and_finite": _ratio(covered_knots, paired_knots)},
    }
