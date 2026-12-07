"""Describe feasible first sampled current attainment on a signed scan grid.

A later bin is localized only to its two neighboring sampled voltages in
acquisition order. Initial and terminal bins are boundary states, not voltage
events. This does not interpolate or infer any physical switching voltage.
"""
if __package__:
    from .compose_iv_physics_residual import _num
else:
    from compose_iv_physics_residual import _num


def describe_onset_aperture(voltage_grid, possible_bins):
    """Keep each feasible later bracket separate, even for disconnected bins."""
    if type(voltage_grid) is not list or len(voltage_grid) < 2:
        raise ValueError("expected at least two ordered signed voltage knots")
    grid = [_num(v) for v in voltage_grid]
    if not (all(a < b for a, b in zip(grid, grid[1:])) or
            all(a > b for a, b in zip(grid, grid[1:]))):
        raise ValueError("expected strictly monotone signed voltage in acquisition order")
    n = len(grid)
    if (type(possible_bins) is not list or not 1 <= len(possible_bins) <= n + 1 or
            any(type(i) is not int or not 0 <= i <= n for i in possible_bins) or
            any(a >= b for a, b in zip(possible_bins, possible_bins[1:]))):
        raise ValueError("expected strictly increasing feasible bins in 0..n")
    initial, none = possible_bins[0] == 0, possible_bins[-1] == n
    if len(possible_bins) != 1:
        status = "AMBIGUOUS"
    elif initial:
        status = "IDENTIFIED_INITIAL"
    elif none:
        status = "IDENTIFIED_NONE"
    else:
        status = "IDENTIFIED_LATER"
    return dict(possible_bins=possible_bins[:], initial_possible=initial,
                none_possible=none, status=status,
                later_brackets_v=[dict(bin=i, bracket_v=[grid[i - 1], grid[i]])
                                  for i in possible_bins if 0 < i < n])


def retained_branch_indices(n, stride):
    """Keep indices 0, stride, ... and always the final measured knot."""
    if type(n) is not int or n < 2 or type(stride) is not int or stride < 1:
        raise ValueError("expected a branch of at least two knots and positive integer stride")
    indices = list(range(0, n, stride))
    if indices[-1] != n - 1:
        indices.append(n - 1)
    return indices
