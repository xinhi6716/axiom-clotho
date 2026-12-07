"""Compute attainable sampled first-hit bins from signed current enclosures.

The frozen acquisition order is the list order. With interval information
only, the Cartesian product of boxes makes the result exact; shared physical
constraints can remove possibilities, so the result is then an outer set.
Neither a bin nor its terminal counterpart asserts continuous switching.
"""

if __package__:
    from .compose_iv_physics_residual import _num
else:
    from compose_iv_physics_residual import _num


def onset_bin_support(enclosures, threshold):
    """Return sorted feasible first-|I|>=threshold bins including terminal n.

    Each entry is an independently supplied finite, closed signed current
    enclosure [lo, hi], or None when no bound is known. An earlier ambiguous
    knot can contribute a possible hit and still leave later bins feasible.
    All entries must validate, including those after a certain hit.
    """
    if type(enclosures) is not list or len(enclosures) < 2:
        raise ValueError("expected at least two ordered current enclosures")
    q = _num(threshold)
    if q <= 0:
        raise ValueError("current magnitude threshold must be positive")
    candidates = []
    can_remain_below = True
    for i, box in enumerate(enclosures):
        if box is None:
            can_hit, can_miss = True, True
        else:
            if type(box) is not list or len(box) != 2:
                raise ValueError("expected finite signed current enclosure [lo, hi] or null")
            lo, hi = map(_num, box)
            if lo > hi:
                raise ValueError("current enclosure endpoints are reversed")
            can_hit = lo <= -q or hi >= q
            can_miss = lo < q and hi > -q
        if can_remain_below:
            if can_hit:
                candidates.append(i)
            can_remain_below = can_miss
    if can_remain_below:
        candidates.append(len(enclosures))
    return candidates
