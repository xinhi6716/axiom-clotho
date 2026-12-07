"""Identify first sampled magnitude attainment on one frozen signed I–V branch.

These bins describe only the measurement grid, not continuous crossing times,
device switching, or a mechanism inferred between voltage knots.
"""

if __package__:
    from .compose_iv_physics_residual import _num
else:
    from compose_iv_physics_residual import _num


def onset_bin(currents, threshold):
    """Return first observed attainment after a known-below prefix, else a censor bin.

    An attainment at the first knot is bin zero. The bin equal to the list
    length means every observed knot is below and the whole window is known.
    Missing observations before attainment (or at any point if there is no
    attainment) make the first-attainment bin unidentified.
    """
    if type(currents) is not list or len(currents) < 2:
        raise ValueError("expected at least two ordered current knots")
    threshold = _num(threshold)
    if threshold <= 0:
        raise ValueError("current magnitude threshold must be positive")
    known = [None if x is None else _num(x) for x in currents]
    for j, current in enumerate(known):
        if current is None:
            return None
        if abs(current) >= threshold:
            return j
    return len(known)
