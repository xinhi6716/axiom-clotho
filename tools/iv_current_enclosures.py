"""Read externally supplied signed current enclosures on a frozen I–V grid.

An exact observation has equal finite endpoints. Two null endpoints mean
unknown, as does an absent row downstream. Structural validation cannot
certify provenance or infer bounds from clipping or a compliance setting.
"""

import math


_FIELDS = {"device_id", "branch_id", "voltage_v", "lower_a", "upper_a"}


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("current enclosure requires a finite binary64 number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("current enclosure number exceeds binary64 range") from exc
    if not math.isfinite(result) or (type(value) is int and int(result) != value):
        raise ValueError("current enclosure number is not exactly representable in binary64")
    return result


def index_enclosures(rows, expected):
    """Index sparse observations by enrolled (device, branch, volts).

    Values are closed signed amperage intervals or None. Submit null/null for
    an unknown knot rather than using a one-sided row as a finite enclosure.
    """
    if type(rows) is not list or len(rows) > len(expected):
        raise ValueError("current enclosure rows are malformed or exceed frozen enrollment")
    indexed = {}
    for row in rows:
        if type(row) is not dict or row.keys() != _FIELDS:
            raise ValueError("unexpected current enclosure row fields")
        d, b = row["device_id"], row["branch_id"]
        if type(d) is not str or type(b) is not str:
            raise ValueError("current enclosure requires device and branch identifiers")
        key = d, b, _number(row["voltage_v"])
        if key not in expected or key in indexed:
            raise ValueError("duplicate or off-roster current enclosure knot")
        lo, hi = row["lower_a"], row["upper_a"]
        if lo is None and hi is None:
            indexed[key] = None
            continue
        if lo is None or hi is None:
            raise ValueError("one-sided current observation is not a finite enclosure")
        lo, hi = _number(lo), _number(hi)
        if lo > hi:
            raise ValueError("current enclosure endpoints are reversed")
        indexed[key] = lo, hi
    return indexed
