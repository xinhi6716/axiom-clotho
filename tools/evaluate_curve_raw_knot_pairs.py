#!/usr/bin/env python3
"""Score paired I–V errors at raw observed acquisition knots only.

The input uses the branch schema of evaluate_masked_curve_integral.py.
The observed array is the planned acquisition-knot roster; null denotes an
unmeasured current and is retained. Each arm is queried at measured knots
only. A finite prediction at its exact native knot stands on its own;
interpolation elsewhere requires adjacent finite prediction endpoints no
wider apart than the fixed max_gap_v. Never interpolate measured truth,
insert prediction knots in its roster, or extrapolate an arm.

Within each branch a score equally weights jointly supported measured
knots, not the voltage intervals between knots. Both missed predictions
and missing truth remain visible. There is no cross-branch pooling.
"""

import argparse
from bisect import bisect_left
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .audit_wafer_paired_randomization import _enforce_budget
    from .evaluate_masked_curve_integral import (
        ID, MAX_BRANCHES, MAX_BYTES, MAX_POINTS, TRACES, exact, fields, unique_fields,
    )
else:
    from audit_wafer_paired_randomization import _enforce_budget
    from evaluate_masked_curve_integral import (
        ID, MAX_BRANCHES, MAX_BYTES, MAX_POINTS, TRACES, exact, fields, unique_fields,
    )


def _nodes(rows, direction):
    if type(rows) is not list or not 1 <= len(rows) <= MAX_POINTS:
        raise ValueError("expected 1 to 20000 ordered knots per trace")
    points = []
    for row in rows:
        if type(row) is not list or len(row) != 2:
            raise ValueError("expected [voltage, current or null]")
        vol = exact(row[0])
        if points and (vol - points[-1][0]) * direction <= 0:
            raise ValueError("knot voltages must be strictly monotonic in scan direction")
        points.append((vol, None if row[1] is None else exact(row[1])))
    return points


def _prediction(volts, currents, v, cap):
    k = bisect_left(volts, v)
    if k < len(volts) and volts[k] == v:
        return currents[k], "MASKED" if currents[k] is None else "NATIVE"
    if not 0 < k < len(volts):
        return None, "OUTSIDE"
    if currents[k - 1] is None or currents[k] is None:
        return None, "MASKED"
    width = volts[k] - volts[k - 1]
    if width > cap:
        return None, "GAP"
    weight = _enforce_budget((v - volts[k - 1]) / width)
    return _enforce_budget(currents[k - 1] * (1 - weight) + currents[k] * weight), "INTERPOLATED"


def _score(ref, arms, cap, minimum):
    planned = len(ref)
    measured = common = 0
    missing = [0, 0]
    abs_totals = [Fraction(0), Fraction(0)]
    knots = []
    for v, y in ref:
        row = {"voltage_v": str(v), "observed_current_a": None if y is None else str(y),
               "candidate": None, "baseline": None}
        if y is not None:
            measured += 1
            predictions = [_prediction(xs, ys, v, cap) for xs, ys in arms]
            for j, (pred, state) in enumerate(predictions):
                row[TRACES[j + 1]] = {"state": state, "current_a": None if pred is None else str(pred)}
                missing[j] += int(pred is None)
            if all(pred is not None for pred, _ in predictions):
                common += 1
                for j, (pred, _) in enumerate(predictions):
                    abs_totals[j] = _enforce_budget(abs_totals[j] + abs(pred - y))
        knots.append(row)
    fraction = Fraction(common, measured) if measured else None
    ready = fraction is not None and fraction >= minimum
    can, base = [str(_enforce_budget(t / common)) if ready else None for t in abs_totals]
    return {
        "status": "PASS" if ready else "HOLD",
        "reason": ("NO_MEASURED_KNOT" if not measured else
                   "INSUFFICIENT_COMMON_KNOT_SUPPORT" if not ready else None),
        "planned_knots": planned,
        "measured_knots": measured,
        "unmeasured_knots": planned - measured,
        "common_measured_knots": common,
        "candidate_missing_measured_knots": missing[0],
        "baseline_missing_measured_knots": missing[1],
        "common_fraction_of_measured": str(fraction) if fraction is not None else None,
        "candidate_mae_a_on_common": can,
        "baseline_mae_a_on_common": base,
        "candidate_minus_baseline_mae_a_on_common":
            str(_enforce_budget((abs_totals[0] - abs_totals[1]) / common)) if ready else None,
        "knots": knots,
    }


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
    reports, point_count = {}, 0
    for name, branch in sorted(branches.items()):
        fields(branch, {"direction", "max_gap_v", *TRACES})
        direction, cap = branch["direction"], exact(branch["max_gap_v"])
        if direction not in ("INCREASING", "DECREASING") or cap <= 0:
            raise ValueError("require a branch direction and positive voltage gap limit")
        sign = 1 if direction == "INCREASING" else -1
        arrays = []
        for tag in TRACES:
            points = _nodes(branch[tag], sign)
            point_count += len(points)
            if point_count > MAX_POINTS:
                raise ValueError("maximum total trace points exceeded")
            arrays.append(points)
        ref, *arms = arrays
        ordered = [tuple(zip(*(points if sign > 0 else points[::-1]), strict=True)) for points in arms]
        reports[name] = _score(ref, ordered, cap, minimum)
    return {
        "scope": "DECLARED_RAW_MEASURED_KNOTS_ONLY",
        "status": "PASS" if all(r["status"] == "PASS" for r in reports.values()) else "HOLD",
        "min_common_fraction": str(minimum),
        "branches": reports,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curves", type=Path)
    args = parser.parse_args(argv)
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
