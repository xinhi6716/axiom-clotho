"""Summarize a discrete first sampled |current| attainment distribution.

Slots 0 and n are boundary observations, not voltage events. Slot j in
1..n-1 means first attainment at sample j and yields only a scan-order
bracket, not an interpolated threshold or a physical switching voltage.
"""

import math

if __package__:
    from .compose_iv_physics_residual import _num
else:
    from compose_iv_physics_residual import _num

INITIAL = "INITIAL_AT_OR_ABOVE"
LATER = "LATER_ON_GRID"
NONE = "NO_ATTAINMENT_ON_GRID"
PROBABILITY_SUM_TOLERANCE = 1e-12


def summarize_onset(probabilities, voltage_grid):
    """Decode modal *state*, then the conditional median bin for later onset.

    Probabilities must be finite and nonnegative, at most one individually,
    and sum to one within absolute tolerance 1e-12; accepted roundoff is
    normalized before recording probabilities. Exact state ties prefer
    NONE, then INITIAL, then LATER, avoiding an unsupported voltage event.
    A tie in the conditional median selects the earlier acquired bin.
    """
    if type(voltage_grid) is not list or len(voltage_grid) < 2:
        raise ValueError("expected at least two ordered signed voltage knots")
    grid = [_num(v) for v in voltage_grid]
    if not (all(a < b for a, b in zip(grid, grid[1:])) or
            all(a > b for a, b in zip(grid, grid[1:]))):
        raise ValueError("signed voltage knots must be strictly monotone in scan order")
    if type(probabilities) is not list or len(probabilities) != len(grid) + 1:
        raise ValueError("expected one more onset bin than voltage knots")
    p = [_num(x) for x in probabilities]
    if any(not 0.0 <= x <= 1.0 for x in p):
        raise ValueError("onset probabilities must be in [0, 1]")
    total = math.fsum(p)
    if abs(total - 1.0) > PROBABILITY_SUM_TOLERANCE:
        raise ValueError("onset probabilities must sum to one")

    # Decide from the input masses before rounding the normalization.
    later_mass = math.fsum(p[1:-1])
    masses = {NONE: p[-1], INITIAL: p[0], LATER: later_mass}
    state = max(masses, key=masses.__getitem__)
    bracket = None
    if state == NONE:
        index = len(grid)
    elif state == INITIAL:
        index = 0
    else:
        # Binary-search accurate prefix sums instead of using a cumulative
        # rounding path that could move an exact median tie to the next bin.
        lo, hi = 1, len(grid) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if math.fsum(p[1:mid + 1]) >= later_mass / 2:
                hi = mid
            else:
                lo = mid + 1
        index = lo
        bracket = [grid[index - 1], grid[index]]
    p = [x / total for x in p]
    return dict(state=state, bin=index, bracket_v=bracket,
                state_probabilities={INITIAL: p[0], LATER: math.fsum(p[1:-1]), NONE: p[-1]},
                probabilities=p)
