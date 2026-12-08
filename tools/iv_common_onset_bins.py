"""Map an ascending acquisition aperture to a frozen common voltage lattice.

An acquired neighboring pair contributes only its half-open cell (a,b].
The same convention applies to the public cells, so touching endpoints alone
do not make two disjoint cells compatible. Initial attainment and no observed
attainment retain boundary bins; a later event outside the common lattice is
a design mismatch, not evidence for either boundary state.
"""
from bisect import bisect_left, bisect_right

if __package__:
    from .compose_iv_physics_residual import _num
else:
    from compose_iv_physics_residual import _num

_FIELDS = {"possible_bins", "initial_possible", "none_possible",
           "later_brackets_v", "status"}


def validate_common_edges(edges):
    """Return finite exact binary64 edges in strictly ascending order."""
    if type(edges) is not list or not 2 <= len(edges) <= 4096:
        raise ValueError("expected a bounded list of at least two common edges")
    values = [_num(x) for x in edges]
    if values[0] < 0 or any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError("expected strictly increasing nonnegative common edges")
    return values


def common_onset_support(edges, aperture):
    """Return the sorted union of potentially compatible common onset bins."""
    grid = validate_common_edges(edges)
    if type(aperture) is not dict or aperture.keys() != _FIELDS:
        raise ValueError("unexpected acquisition aperture fields")
    bins = aperture["possible_bins"]
    init, none = aperture["initial_possible"], aperture["none_possible"]
    if (type(bins) is not list or not 1 <= len(bins) <= 4097 or
            any(type(i) is not int or not 0 <= i <= 4096 for i in bins) or
            any(a >= b for a, b in zip(bins, bins[1:])) or
            type(init) is not bool or type(none) is not bool or
            init != (bins[0] == 0) or (none and bins[-1] < 2)):
        raise ValueError("invalid feasible acquisition bins or boundary flags")
    status = ("AMBIGUOUS" if len(bins) > 1 else
              "IDENTIFIED_INITIAL" if init else
              "IDENTIFIED_NONE" if none else "IDENTIFIED_LATER")
    if aperture["status"] != status:
        raise ValueError("acquisition status disagrees with feasible bins")
    expected = bins[int(init):len(bins) - int(none)]
    later = aperture["later_brackets_v"]
    if type(later) is not list or len(later) != len(expected):
        raise ValueError("later acquisition brackets must match feasible later bins")
    out = {0} if init else set()
    if none:
        out.add(len(grid))
    prev = None
    for item, i in zip(later, expected, strict=True):
        if (type(item) is not dict or item.keys() != {"bin", "bracket_v"} or
                type(item["bin"]) is not int or item["bin"] != i):
            raise ValueError("unexpected later acquisition bracket fields")
        bracket = item["bracket_v"]
        if type(bracket) is not list or len(bracket) != 2:
            raise ValueError("expected exactly two acquired bracket endpoints")
        a, b = map(_num, bracket)
        if not grid[0] <= a < b <= grid[-1]:
            raise ValueError("later bracket is not ascending within the common horizon")
        if prev is not None:
            j, upper = prev
            if (i == j + 1 and a != upper) or (i > j + 1 and a <= upper):
                raise ValueError("later bracket is inconsistent with acquired order")
        prev = i, b
        first = bisect_right(grid, a)
        last = bisect_left(grid, b)
        out.update(range(first, last + 1))
    if not out:
        raise ValueError("no compatible common onset bin")
    return sorted(out)
