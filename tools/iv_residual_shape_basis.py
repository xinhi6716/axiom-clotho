"""Fixed branch-local Legendre coordinates for full-grid I–V residuals.

The basis depends only on a previously declared voltage grid and the degree.
Each branch normalizes its *signed* voltage from its minimum to maximum;
reverse scan rows are not sorted or reinterpreted as absolute voltage.
Continuous Legendre orthogonality does not imply orthogonal sample columns
on an arbitrary instrument grid.
"""

import math

if __package__:
    from .build_predictive_iv_folds import _canonical
else:
    from build_predictive_iv_folds import _canonical


def _voltage(value):
    if type(value) not in (int, float):
        raise ValueError("voltage must be a finite binary64 number")
    try:
        v = float(value)
    except OverflowError as exc:
        raise ValueError("voltage must be a finite binary64 number") from exc
    if not math.isfinite(v) or v != value:
        raise ValueError("voltage must be a finite binary64 number")
    return v


def _coordinate(v, lo, hi):
    span = hi - lo
    if not math.isfinite(span):
        # Halving resolves a finite-voltage span that overflows binary64.
        return 2.0 * ((v * 0.5 - lo * 0.5) / (hi * 0.5 - lo * 0.5)) - 1.0
    return 2.0 * ((v - lo) / span) - 1.0


def shape_basis(grid, degree):
    """Return grid-aligned rows with one coefficient block per scan branch.

    Accept a list of (branch_id, signed_voltage_v) pairs. Blocks follow first
    branch occurrence. Within a block columns are P0 through Pdegree. At
    inference retain the same complete declared grid; a subset would change
    the endpoints and therefore the meaning of the fitted coefficients.
    """
    if type(degree) is not int or degree not in (1, 2, 3):
        raise ValueError("branch shape degree must be 1, 2, or 3")
    if type(grid) is not list or not 1 <= len(grid) <= 12000:
        raise ValueError("expected a nonempty bounded voltage grid")

    by_branch = {}
    knots = []
    for item in grid:
        if type(item) not in (tuple, list) or len(item) != 2 or not _canonical(item[0]):
            raise ValueError("expected a canonical branch and signed voltage pair")
        branch, v = item[0], _voltage(item[1])
        voltages = by_branch.setdefault(branch, set())
        if v in voltages:
            raise ValueError("repeated branch/voltage knot")
        voltages.add(v)
        knots.append((branch, v))
    if len(by_branch) > 32:
        raise ValueError("grid exceeds the branch budget")
    if any(len(voltages) < degree + 1 for voltages in by_branch.values()):
        raise ValueError("not enough distinct knots for the branch shape degree")

    width = degree + 1
    blocks = {}
    for index, (branch, voltages) in enumerate(by_branch.items()):
        lo, hi = min(voltages), max(voltages)
        normalized = {v: _coordinate(v, lo, hi) for v in voltages}
        if len(set(normalized.values())) < width:
            raise ValueError("branch voltage normalization collapses the shape rank")
        blocks[branch] = (index * width, normalized)

    rows = []
    for branch, v in knots:
        offset, normalized = blocks[branch]
        x = normalized[v]
        values = [1.0, x]
        for n in range(2, width):
            values.append(((2 * n - 1) * x * values[-1] - (n - 1) * values[-2]) / n)
        row = [0.0] * (width * len(blocks))
        row[offset:offset + width] = values
        rows.append(row)
    return rows
