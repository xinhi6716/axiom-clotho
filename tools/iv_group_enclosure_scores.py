"""Bound one whole-group signed I–V calibration score from current enclosures.

The score is in the existing binary64 asinh coordinate. A nondegenerate
current interval must be independently certified to enclose the current;
a compliance flag by itself is not such a certificate. Missing observations
leave the group upper score open without dropping the group or erasing
known lower evidence. No midpoint is substituted.
"""

import math
import sys

if __package__:
    from .compose_iv_physics_residual import _asinh_scaled, _num
    from .iv_current_enclosures import index_enclosures
    from .iv_group_band_design import role_devices, validate_plan
    from .iv_group_band_scores import _index
else:
    from compose_iv_physics_residual import _asinh_scaled, _num
    from iv_current_enclosures import index_enclosures
    from iv_group_band_design import role_devices, validate_plan
    from iv_group_band_scores import _index


def _normalize(distance, modulation):
    score = distance / modulation
    if distance > 0 and score == 0:
        return math.nextafter(0.0, 1.0)
    return score


def _outward_coordinate(z, toward):
    # Scaled asinh is increasing; its binary64 implementation has a second
    # arithmetic path when the signed current/scale ratio overflows. Expand
    # the endpoint coordinates by local ulps so a discontinuity from rounding
    # at that junction cannot silently narrow a non-point enclosure. No fixed
    # absolute padding: that would dominate physically small currents.
    direction = math.inf if toward > 0 else -math.inf
    return math.nextafter(z + toward * (32.0 * math.ulp(z)), direction)


def _distance_bounds(prediction, interval, scale, modulation):
    lo, hi = interval
    p = _asinh_scaled(prediction, scale)
    l = _asinh_scaled(lo, scale)
    if lo == hi:
        # Exactly the point scoring operation (including its underflow rule).
        low = high = _normalize(abs(l - p), modulation)
    else:
        h = _asinh_scaled(hi, scale)
        zlo = _outward_coordinate(min(l, h), -1)
        zhi = _outward_coordinate(max(l, h), 1)
        # Arithmetic on the expanded coordinates is monotone for this score.
        low = _normalize(max(zlo - p, p - zhi, 0.0), modulation)
        high = _normalize(max(abs(zlo - p), abs(zhi - p)), modulation)
    return min(low, sys.float_info.max), high if math.isfinite(high) else None


def enclosure_scores(plan, predictions, truth):
    """Return ordered group score bounds and counts on the exact frozen roster.

    A null upper score denotes +infinity, not zero. A group's lower score is
    the largest defensible knot lower bound, or zero without such evidence.
    Counts distinguish paired (present) knots from finite complete groups.
    """
    validate_plan(plan)
    owners = role_devices(plan, "calibration")
    scale = _num(plan["current_scale_a"])
    grid = {(r["branch_id"], _num(r["voltage_v"])): _num(r["modulation"])
            for r in plan["grid"]}
    expected = {(d, b, v) for d in owners for b, v in grid}
    pred = _index(predictions, expected)
    obs = index_enclosures(truth, expected)
    lower = dict.fromkeys(sorted(set(owners.values())), 0.0)
    upper = lower.copy()
    paired = 0
    for d, b, v in expected:
        key = d, b, v
        p, interval = pred.get(key), obs.get(key)
        group = owners[d]
        if p is None or interval is None:
            upper[group] = None
            continue
        paired += 1
        low, high = _distance_bounds(p, interval, scale, grid[b, v])
        lower[group] = max(lower[group], low)
        if high is None:
            upper[group] = None
        elif upper[group] is not None:
            upper[group] = max(upper[group], high)
    return {
        "scores": [{"group_id": g, "lower_score": x, "upper_score": upper[g]}
                   for g, x in lower.items()],
        "expected_knots": len(expected),
        "paired_knots": paired,
        "complete_groups": sum(u is not None for u in upper.values()),
    }
