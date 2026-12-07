"""Apply a bounded branch-shape correction to a fixed-grid I–V backbone.

Every input is available at prediction time. A shape correction may change
current sign; that by itself is not evidence of a physical switching event.
The cap is on the realized binary64 asinh coordinate, not amperage or
forecast error. Missing backbone knots stay missing.
"""
from fractions import Fraction
import math

if __package__:
    from .compose_iv_physics_residual import LIMIT, _apply, _num, _policy
else:
    from compose_iv_physics_residual import LIMIT, _apply, _num, _policy


def _clipped_dot(row, coefficients, cap):
    try:
        value = math.fsum(x * y for x, y in zip(row, coefficients))
    except (OverflowError, ValueError):
        value = math.inf
    if math.isfinite(value):
        return max(-cap, min(cap, value))
    # Finite factors can produce overflowing intermediate products despite
    # exact cancellation. Take the exact dyadic dot only on that slow path.
    exact = sum(Fraction(x) * Fraction(y) for x, y in zip(row, coefficients))
    if exact >= cap:
        return cap
    if exact <= -cap:
        return -cap
    return float(exact)


def apply_shape_correction(baseline, basis, coefficients, current_scale, clip):
    """Return aligned signed amperages, rolling back unrepresentable shifts."""
    policy = _policy(current_scale, 1.0, clip)
    cap = policy[2]
    if (type(baseline) is not list or type(basis) is not list or
            not 1 <= len(baseline) == len(basis) <= LIMIT):
        raise ValueError("expected matched nonempty backbone and basis rows")
    if type(basis[0]) is not list or not basis[0]:
        raise ValueError("expected nonempty basis rows")
    width = len(basis[0])
    if coefficients is not None and (type(coefficients) is not list or
                                     len(coefficients) != width):
        raise ValueError("coefficient and basis widths differ")
    weights = None if coefficients is None else [_num(x) for x in coefficients]
    out = []
    for current, row in zip(baseline, basis):
        if current is not None:
            _num(current)
        if type(row) is not list or len(row) != width:
            raise ValueError("all basis rows must have the same width")
        values = [_num(x) for x in row]
        if not cap or weights is None or current is None:
            out.append(current)
            continue
        shift = _clipped_dot(values, weights, cap)
        out.append(_apply(current, shift, True, *policy)["current_a"])
    return out
