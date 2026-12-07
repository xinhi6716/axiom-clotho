"""One signed I–V nonconformity maximum per enrolled calibration group.

The maximum uses every planned device/knot in a group, on a frozen asinh
current coordinate and per-knot modulation. An absent or null current or a
nonrepresentable normalized residual makes the group's score unknown
(explicit None, interpreted by a rank fitter as +infinity). The output keeps
all enrolled groups; it is not itself a fitted band or coverage statement.
"""

import math

if __package__:
    from .compose_iv_physics_residual import _asinh_scaled, _num
    from .iv_group_band_design import role_devices, validate_plan
else:
    from compose_iv_physics_residual import _asinh_scaled, _num
    from iv_group_band_design import role_devices, validate_plan


_FIELDS = {"device_id", "branch_id", "voltage_v", "current_a"}


def _index(rows, expected):
    if type(rows) is not list or len(rows) > len(expected):
        raise ValueError("calibration rows exceed the frozen enrollment")
    seen = {}
    for row in rows:
        if type(row) is not dict or row.keys() != _FIELDS:
            raise ValueError("unexpected calibration row fields")
        device, branch = row["device_id"], row["branch_id"]
        if type(device) is not str or type(branch) is not str:
            raise ValueError("expected calibration device and branch identifiers")
        key = device, branch, _num(row["voltage_v"])
        if key not in expected:
            raise ValueError("row is outside the frozen calibration enrollment")
        if key in seen:
            raise ValueError("duplicate calibration knot")
        current = row["current_a"]
        seen[key] = None if current is None else _num(current)
    return seen


def calibration_scores(plan, predictions, truth):
    """Score only calibration-role rows on exact declared scan coordinates.

    paired_knots counts rows with both current values, even if normalization
    is not representable. complete_groups counts finite score maxima, not
    merely nonmissing groups.
    """
    validate_plan(plan)
    owners = role_devices(plan, "calibration")
    scale = _num(plan["current_scale_a"])
    grid = {(r["branch_id"], _num(r["voltage_v"])): _num(r["modulation"])
            for r in plan["grid"]}
    expected = {(d, b, v) for d in owners for b, v in grid}
    pred = _index(predictions, expected)
    observed = _index(truth, expected)
    maxima = dict.fromkeys(sorted(set(owners.values())), 0.0)
    incomplete = set()
    paired = 0
    for d, b, v in expected:
        p, i = pred.get((d, b, v)), observed.get((d, b, v))
        group = owners[d]
        if p is None or i is None:
            incomplete.add(group)
            continue
        paired += 1
        distance = abs(_asinh_scaled(i, scale) - _asinh_scaled(p, scale))
        normalized = distance / grid[b, v]
        if not math.isfinite(normalized):
            incomplete.add(group)
        else:
            # Don't let positive error round down all the way to zero.
            if distance > 0 and normalized == 0:
                normalized = math.nextafter(0.0, 1.0)
            maxima[group] = max(maxima[group], normalized)
    return {
        "scores": [{"group_id": group, "score": None if group in incomplete else value}
                   for group, value in maxima.items()],
        "expected_knots": len(expected),
        "paired_knots": paired,
        "complete_groups": len(maxima) - len(incomplete),
    }
