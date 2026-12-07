#!/usr/bin/env python3
"""Add a bounded asinh-space residual to a frozen signed I–V forecast.

All inputs are prediction-time records. The three tables must have the same
physical device/branch/voltage keys; use explicit null for a missing scalar.
A disabled correction returns the original baseline value without any
transformation, including signed zero. No correction restores an absent
baseline. Support and bounded size are not guarantees of improved accuracy.
"""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _id, _pinned
else:
    from evaluate_curve_population_contrast import _id, _pinned

KEYS = {"device_id", "branch_id", "voltage_v"}
PLAN_FIELDS = {"current_scale_a", "shrinkage", "cap_asinh"}
LIMIT = 200_000
LOG2 = math.log(2.0)


def _num(value):
    if type(value) not in (float, int):
        raise ValueError("expected a finite binary64 number")
    try:
        binary = float(value)
    except OverflowError as exc:
        raise ValueError("number outside binary64 range") from exc
    if not math.isfinite(binary) or binary != value:
        raise ValueError("expected an exactly represented finite binary64 number")
    return binary


def _finite_or_none(value):
    return None if value is None else _num(value)


def _policy(current_scale_a, shrinkage, cap_asinh):
    scale, weight, cap = map(_num, (current_scale_a, shrinkage, cap_asinh))
    if scale <= 0.0 or not 0.0 <= weight <= 1.0 or cap < 0.0:
        raise ValueError("require positive scale, shrinkage in [0,1], and nonnegative cap")
    return scale, weight, cap


def _asinh_scaled(current, scale):
    ratio = current / scale
    if math.isfinite(ratio):
        return math.asinh(ratio)
    # When this ratio overflows, asinh(x)=log(2*abs(x)) to binary64 precision.
    m_current, e_current = math.frexp(abs(current))
    m_scale, e_scale = math.frexp(scale)
    return math.copysign(math.fsum((math.log(m_current / m_scale),
                                   (e_current - e_scale + 1) * LOG2)), current)


def _sinh_scaled(z, scale):
    x = abs(z)
    if x < 700.0:
        return scale * math.sinh(z)
    # Above 700 the omitted exp(-x) component cannot affect binary64.
    # Evaluate 0.5*scale*exp(x) in mantissa/exponent form; exp(x) alone
    # may overflow even though the final scaled current is representable.
    if x > 1600.0 or not math.isfinite(x):
        raise OverflowError("scaled sinh current outside binary64")
    whole = int(x / LOG2)
    frac = math.fsum((x, -whole * LOG2))
    mantissa, exponent = math.frexp(scale)
    return math.copysign(math.ldexp(mantissa * math.exp(frac), exponent + whole - 1), z)


def _out(value, state, bound=0.0, realized=0.0):
    return {"current_a": value, "state": state,
            "correction_bound_asinh": bound, "realized_correction_asinh": realized}


def _apply(baseline, residual, eligible, scale, weight, cap):
    # Validate even ignored rows so unsupported must not hide malformed input.
    base = _finite_or_none(baseline)
    r = _finite_or_none(residual)
    if type(eligible) is not bool:
        raise ValueError("eligibility must be boolean")
    if base is None:
        return _out(None, "BASELINE_ABSENT")
    if not eligible:
        return _out(baseline, "GATE_ROLLBACK")
    if not weight:
        return _out(baseline, "ZERO_SHRINKAGE")
    if r is None:
        return _out(baseline, "RESIDUAL_ABSENT")
    shift = weight * max(-cap, min(cap, r))
    if not shift:
        return _out(baseline, "ZERO_CORRECTION")
    bound = weight * cap
    z_base = _asinh_scaled(base, scale)
    z_target = z_base + shift
    # First round the target toward baseline if addition put it outside
    # the cap by a coordinate ULP. This matters when current ULPs are tiny.
    if math.isfinite(z_target) and abs(z_target - z_base) > bound:
        z_target = math.nextafter(z_target, z_base)
    if z_target == z_base:
        return _out(baseline, "NUMERIC_ROLLBACK")
    try:
        forecast = _sinh_scaled(z_target, scale)
    except OverflowError:
        return _out(baseline, "NUMERIC_ROLLBACK")
    if not math.isfinite(forecast) or (forecast == 0.0 and z_target != 0.0):
        return _out(baseline, "NUMERIC_ROLLBACK")
    # Roundtrip conversion can move a value just beyond the advertised cap.
    # Move toward the baseline by a few current ULPs or fail closed.
    for _ in range(4):
        realized = _asinh_scaled(forecast, scale) - z_base
        if realized == 0.0 or forecast == base or (realized > 0) != (shift > 0):
            break
        if abs(realized) <= bound:
            return _out(forecast, "APPLIED", bound, realized)
        forecast = math.nextafter(forecast, base)
    return _out(baseline, "NUMERIC_ROLLBACK")


def apply(baseline_a, residual_asinh, eligible, current_scale_a, shrinkage, cap_asinh):
    """Compose one knot; bound is on the effective binary64 asinh coordinate.

    In exact arithmetic, the excess absolute error at a knot is at most the
    correction magnitude by the reverse triangle inequality. No statement
    about actual model gain is made; output quantization is checked separately.
    """
    return _apply(baseline_a, residual_asinh, eligible,
                  *_policy(current_scale_a, shrinkage, cap_asinh))


def _index(rows, value):
    if type(rows) is not list or not 1 <= len(rows) <= LIMIT:
        raise ValueError("expected a bounded nonempty prediction table")
    expected = KEYS | {value}
    indexed = {}
    for row in rows:
        if type(row) is not dict or row.keys() != expected:
            raise ValueError("unexpected prediction row fields")
        key = (_id(row["device_id"]), _id(row["branch_id"]), _num(row["voltage_v"]))
        if key in indexed:
            raise ValueError("duplicate physical device/branch/voltage")
        indexed[key] = row
    return indexed


def compose(plan, baseline, residuals, gates):
    """Compose exact-key tables in baseline order; retain all enrolled knots."""
    if type(plan) is not dict or plan.keys() != PLAN_FIELDS:
        raise ValueError("unexpected residual plan fields")
    policy = _policy(**plan)
    base = _index(baseline, "current_a")
    new = _index(residuals, "residual_asinh")
    enabled = _index(gates, "eligible")
    if base.keys() != new.keys() or base.keys() != enabled.keys():
        raise ValueError("baseline, residual and gate rosters must match exactly")
    return [{**{f: row[f] for f in ("device_id", "branch_id", "voltage_v")},
             **_apply(row["current_a"], new[key]["residual_asinh"], enabled[key]["eligible"], *policy)}
            for key, row in base.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "baseline", "residuals", "gates"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args(argv)
    names = ("plan", "baseline", "residuals", "gates")
    try:
        result = compose(*(_pinned(getattr(args, key), getattr(args, key + "_sha256"))
                           for key in names))
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"residual composition rejected: {exc}\n")
    out = {"schema": "clotho.iv_physics_residual_composition.v1",
           "input_sha256": {x: getattr(args, x + "_sha256") for x in names},
           "rows": result}
    print(json.dumps(out, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
