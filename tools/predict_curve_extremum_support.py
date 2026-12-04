#!/usr/bin/env python3
"""Find sharp signed-current extrema and possible locations on masked I–V branches.

Input: {"extremum": "max" or "min", "band": [lo_v, hi_v], "branches": [...]},
where each branch has "branch", "voltage", and "current" in acquisition order.
Use exact decimal/rational strings; currents may be point strings, [lo, hi]
intervals, or null. Do not omit planned masked nodes. Independent source-node
boxes and a piecewise-linear interpolant are assumed; a clipped endpoint is
not separately uncertain. Outputs concern only the interpolant in the closed
band, not unsampled physical peaks, or statistical coverage.
"""
import argparse
from bisect import bisect_left, bisect_right
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from .audit_trace_split_digests import read_bounded
    from .predict_iv_crossing_bracket import LIMIT, _current, _number
else:
    from audit_paired_current_dwell import unique_fields
    from audit_trace_split_digests import read_bounded
    from predict_iv_crossing_bracket import LIMIT, _current, _number


def _fields(value, keys):
    if type(value) is not dict or value.keys() != set(keys):
        raise ValueError("unexpected extremum input fields")


def _support(x, box, a, b):
    if a < x[0] or b > x[-1]:
        return {"state": "HOLD", "reason": "OUTSIDE_SCAN"}

    def weights(v):
        j = bisect_left(x, v)
        if x[j] == v:
            return j, j, 0
        return j - 1, j, (v - x[j - 1]) / (x[j] - x[j - 1])

    # Every source used by the closed band is required, but unused neighbors may be masked.
    # The two clipped end points can share source nodes; retain that coupling.
    wa, wb = weights(a), weights(b)
    if any(box[i] is None for i in range(wa[0], wb[1] + 1)):
        return {"state": "HOLD", "reason": "MASKED_SUPPORT"}

    def value(w, column):
        i, j, t = w
        return (1 - t) * box[i][column] + t * box[j][column]

    middle = range(bisect_right(x, a), bisect_left(x, b))
    knots = [(a, wa)] + [(x[i], (i, i, 0)) for i in middle]
    if b != a:
        knots.append((b, wb))
    baseline = max(value(w, 0) for _, w in knots)
    ceiling = max(value(w, 1) for _, w in knots)

    # Independent node boxes and nonnegative interpolation weights make the
    # interpolant maximum monotone; its sharp endpoints occur at all-low and
    # all-high selections, and continuity realizes every intervening amplitude.
    if a == b:
        return baseline, ceiling, [(a, a)]

    def knot_possible(k):
        _, (i, j, t) = knots[k]
        if i == j:
            high = box[i][1]
            # Every incident segment with positive length in the band
            # must point downward away from this knot at its upper bound.
            # A neighbor outside the band can violate that slope even if
            # the clipped all-low endpoint is below the knot's upper bound.
            if x[i] > a and high < box[i - 1][0]:
                return False
            if x[i] < b and high < box[i + 1][0]:
                return False
            return high >= baseline
        # The outside source affects only the target edge and possibly
        # the opposite clipped edge in the *same* source segment. Setting
        # it high can only help against either. Freeze unrelated nodes at
        # lows and solve the remaining one-dimensional linear constraints
        # in the inside source, retaining coupling with other clipped knots.
        outside, inside = (i, j) if k == 0 else (j, i)
        outer_high = box[outside][1]
        lo, hi = box[inside]

        def affine(w):
            s, e, r = w
            intercept, slope = 0, 0
            for index, weight in ((s, 1 - r), (e, r)):
                if index == inside:
                    slope += weight
                else:
                    intercept += weight * (outer_high if index == outside else box[index][0])
            return intercept, slope

        target_const, target_coef = affine(knots[k][1])
        for h, (_, w) in enumerate(knots):
            if h == k:
                continue
            competitor_const, competitor_coef = affine(w)
            coef, rhs = target_coef - competitor_coef, competitor_const - target_const
            if coef > 0:
                lo = max(lo, rhs / coef)
            elif coef < 0:
                hi = min(hi, rhs / coef)
            elif rhs > 0:
                return False
            if lo > hi:
                return False
        return True

    def span_possible(k):
        # A linear segment reaches its maximum at an interior point iff
        # the whole segment is flat at the maximum. Equality applies to
        # both original source nodes even for a truncated segment.
        i = knots[k][1][0]
        j = knots[k + 1][1][1]
        assert j == i + 1
        top = min(box[i][1], box[j][1])
        if top < max(baseline, box[i][0], box[j][0]):
            return False
        # The two tied sources also touch adjacent segments. Those
        # neighbors must not rise above the plateau, even if the band
        # terminates before reaching the source node itself.
        if x[i] > a and top < box[i - 1][0]:
            return False
        if x[j] < b and top < box[j + 1][0]:
            return False
        return True

    support = []

    def include(left, right):
        if support and left <= support[-1][1]:
            support[-1] = (support[-1][0], max(right, support[-1][1]))
        else:
            support.append((left, right))

    for k, (vk, _) in enumerate(knots):
        if knot_possible(k):
            include(vk, vk)
        if k + 1 < len(knots) and span_possible(k):
            include(vk, knots[k + 1][0])
    return baseline, ceiling, support


def decode(payload):
    _fields(payload, ("extremum", "band", "branches"))
    extremum = payload["extremum"]
    if extremum not in ("min", "max"):
        raise ValueError("unknown extremum")
    band = payload["band"]
    if type(band) is not list or len(band) != 2:
        raise ValueError("expected two closed-band voltage endpoints")
    a, b = map(_number, band)
    if a > b:
        raise ValueError("reversed voltage band")
    branches = payload["branches"]
    if type(branches) is not list or not 1 <= len(branches) <= LIMIT:
        raise ValueError("expected bounded nonempty branch roster")
    out, seen = [], set()
    total = 0
    for branch in branches:
        _fields(branch, ("branch", "voltage", "current"))
        name = branch["branch"]
        vs, ys = branch["voltage"], branch["current"]
        if (type(name) is not str or not name.strip() or len(name) > 128
                or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in name)
                or name in seen):
            raise ValueError("duplicate or invalid branch label")
        seen.add(name)
        if type(vs) is not list or type(ys) is not list or len(vs) != len(ys) or len(vs) < 2:
            raise ValueError("voltage/current must retain the same planned node roster")
        total += len(vs)
        if total > LIMIT:
            raise ValueError("branch point budget exceeded")
        x, box = list(map(_number, vs)), list(map(_current, ys))
        ascending = x[0] < x[-1]
        if not ascending:
            x.reverse()
            box.reverse()
        if any(s >= t for s, t in zip(x, x[1:])):
            raise ValueError("branch voltage must be strictly monotone in scan order")
        if extremum == "min":
            box = [None if y is None else (-y[1], -y[0]) for y in box]
        result = _support(x, box, a, b)
        if not isinstance(result, dict):
            lo, hi, support = result
            if extremum == "min":
                lo, hi = -hi, -lo
            point = str(support[0][0]) if len(support) == 1 and support[0][0] == support[0][1] else None
            result = {
                "state": "SUPPORTED",
                "extremum_current_interval": [str(lo), str(hi)],
                "argextremum_voltage_support": [[str(s), str(t)] for s, t in support],
                "argextremum_voltage_point": point,
            }
        out.append({"branch": name, "voltage_scan": "ASCENDING" if ascending else "DESCENDING",
                    **result})
    return {"scope": "CLOSED_BAND_PIECEWISE_LINEAR_INDEPENDENT_SOURCE_BOXES",
            "band": [str(a), str(b)], "extremum": extremum, "branches": out}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curves", type=Path)
    args = parser.parse_args(argv)
    try:
        result = decode(json.loads(read_bounded(args.curves).decode("utf-8"),
                                   object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"curve extremum unavailable: {exc}\n")
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
