"""Apply one calibrated simultaneous signed I–V band per target process group.

The center and all required coordinates come from a frozen prediction design;
no target current measurements are consumed. A missing forecast or an
unrepresentable endpoint holds the *whole* group. The intervals concern only
the exact enrolled grid; they do not certify exchangeability, physical truth,
or performance between voltage knots. The caller must bind the radius to the
same fitted model, design and independent calibration observations.
"""
import math

if __package__:
    from .compose_iv_physics_residual import _asinh_scaled, _num, _sinh_scaled
    from .iv_group_band_design import alpha_fraction, role_devices, validate_plan
    from .iv_process_conformal_rank import validate_radius
else:
    from compose_iv_physics_residual import _asinh_scaled, _num, _sinh_scaled
    from iv_group_band_design import alpha_fraction, role_devices, validate_plan
    from iv_process_conformal_rank import validate_radius


FINITE = "FINITE_GROUP_BAND"
MISSING_RADIUS = "HOLD_MISSING_RADIUS"
MISSING_PREDICTION = "HOLD_MISSING_TARGET_PREDICTION"
NUMERIC = "HOLD_UNREPRESENTABLE_BAND"
KEYS = ("device_id", "branch_id", "voltage_v")
PREDICTION = {*KEYS, "current_a"}


def _inverse_bound(z, scale, direction):
    """Find a finite current no farther inward in the score coordinate."""
    value = _sinh_scaled(z, scale)
    if not math.isfinite(value):
        raise OverflowError("nonfinite current endpoint")
    # The two routine floating-point transforms need not agree at one ULP.
    # First try a short controlled ULP expansion, then a larger conservative
    # step in score coordinates. Verify every candidate on the original z.
    for _ in range(12):
        check = _asinh_scaled(value, scale)
        if (direction < 0 and check <= z) or (direction > 0 and check >= z):
            return value
        value = math.nextafter(value, math.copysign(math.inf, direction))
        if not math.isfinite(value):
            raise OverflowError("current endpoint passed binary64 limits")
    pad = max(64.0 * math.ulp(z), 2.0**-44)
    value = _sinh_scaled(z + math.copysign(pad, direction), scale)
    if not math.isfinite(value):
        raise OverflowError("nonfinite widened endpoint")
    check = _asinh_scaled(value, scale)
    if (direction < 0 and check <= z) or (direction > 0 and check >= z):
        return value
    raise OverflowError("could not verify outward containment")


def _bounds(current, scale, radius, modulation):
    center = _asinh_scaled(current, scale)
    # Inflate upward for numeric rounding, including the test score's
    # binary64 division and subtraction. A zero radius is not assumed to
    # distinguish distinct currents that share the exact score coordinate.
    delta = math.nextafter(math.nextafter(radius, math.inf) * modulation, math.inf)
    low = math.nextafter(center - delta, -math.inf)
    high = math.nextafter(center + delta, math.inf)
    if not math.isfinite(low) or not math.isfinite(high):
        raise OverflowError("nonfinite score endpoint")
    lower = min(current, _inverse_bound(low, scale, -1))
    upper = max(current, _inverse_bound(high, scale, 1))
    return lower, upper


def apply_process_band(plan, radius_report, predictions):
    """Return whole-group finite endpoints or all-null bounds for that group."""
    validate_plan(plan)
    calibration = role_devices(plan, "calibration")
    target = role_devices(plan, "target")
    if radius_report is None:
        base = MISSING_RADIUS
    else:
        validate_radius(radius_report)
        if (alpha_fraction(radius_report["alpha"]) != alpha_fraction(plan["alpha"])
                or radius_report["calibration_groups"] != len(set(calibration.values()))):
            raise ValueError("radius scope differs from frozen band design")
        base = (FINITE if radius_report["status"] == "FINITE_GROUP_RADIUS"
                else radius_report["status"])

    grid = {(p["branch_id"], _num(p["voltage_v"])): _num(p["modulation"])
            for p in plan["grid"]}
    limit = len(target) * len(grid)
    if type(predictions) is not list or len(predictions) > limit:
        raise ValueError("invalid target prediction roster")
    found = {}
    for row in predictions:
        if type(row) is not dict or row.keys() != PREDICTION:
            raise ValueError("unexpected target prediction fields")
        d, b, v = [row[k] for k in KEYS]
        if type(d) is not str or d not in target or type(b) is not str:
            raise ValueError("prediction is not for a frozen target device")
        v = _num(v)
        k = d, b, v
        if (b, v) not in grid or k in found:
            raise ValueError("unknown or repeated target voltage knot")
        current = row["current_a"]
        found[k] = None if current is None else _num(current)

    group_keys = {}
    for d, group in target.items():
        group_keys.setdefault(group, []).extend((d, b, v) for b, v in grid)
    groups, rows = [], []
    scale = _num(plan["current_scale_a"])
    for group, required in sorted(group_keys.items()):
        present = sum(found.get(key) is not None for key in required)
        status = base
        values = {}
        if status == FINITE and present < len(required):
            status = MISSING_PREDICTION
        if status == FINITE:
            try:
                for d, b, v in required:
                    k = d, b, v
                    values[k] = _bounds(found[k], scale, radius_report["radius"], grid[b, v])
            except (OverflowError, ValueError):
                values.clear()
                status = NUMERIC
        for key in required:
            lo, hi = values.get(key, (None, None))
            rows.append(dict(zip(KEYS, key), current_a=found.get(key),
                             lower_a=lo, upper_a=hi, state=status))
        groups.append({"group_id": group, "status": status,
                       "required_knots": len(required), "predicted_knots": present})
    return {"rows": rows, "groups": groups}
