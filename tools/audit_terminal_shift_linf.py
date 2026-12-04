#!/usr/bin/env python3
"""Exact continuous PWL peak mismatch with one shared clock translation.

For each admitted offset δ, compare A(t) and B(t−δ) on the entire fixed
window. The original samples define signed interpolants, not analog
certificates; relative shift and gap bounds are external assumptions. No
offset is discarded to make the result pass, and no knot is extrapolated.
"""
import argparse
from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import number, budget, unique_fields
else:
    from audit_paired_current_dwell import number, budget, unique_fields

MAX_BYTES = 500_000
MAX_ROWS = 512
MAX_WORK = 600_000


def _pair(raw):
    if type(raw) is not list or len(raw) != 2:
        raise ValueError("expected an exact pair")
    return tuple(map(number, raw))


class _Trace:
    def __init__(self, rows, gap):
        if type(rows) is not list or not 2 <= len(rows) <= MAX_ROWS or gap <= 0:
            raise ValueError("invalid trace size or gap limit")
        self.ts, self.vs = zip(*map(_pair, rows))
        if any(b <= a for a, b in zip(self.ts, self.ts[1:])):
            raise ValueError("trace times must increase strictly")
        self.gap = gap

    def covers(self, start, end):
        return (
            self.ts[0] <= start < end <= self.ts[-1]
            and all(
                b - a <= self.gap
                for a, b in zip(self.ts, self.ts[1:])
                if start < b and a < end
            )
        )

    def at(self, t):
        i = bisect_right(self.ts, t) - 1
        if not 0 <= i < len(self.ts) or t > self.ts[-1]:
            raise ValueError("unsupported shifted knot")
        if t == self.ts[i]:
            return self.vs[i]
        x, y = self.ts[i:i+2]
        a, b = self.vs[i:i+2]
        d = a + (b-a)*(t-x)/(y-x)
        budget(d)
        return d


def _peak(a, b, fixed, movable, offset):
    diffs = [a.at(t)-b.at(t-offset) for t in fixed]
    diffs.extend(a.at(s+offset)-b.at(s) for s in movable)
    return diffs


def _cell_min(xs, ys):
    """Exact minimax of |line| over normalized u ∈ [0,1]."""
    lines = {}
    for x, y in zip(xs, ys):
        for intercept, slope in ((x, y-x), (-x, x-y)):
            lines[slope] = max(intercept, lines.get(slope, intercept))
    hull = []
    for slope, intercept in sorted(lines.items()):
        start = None
        while hull:
            s, c, previous_start = hull[-1]
            start = (c-intercept)/(slope-s)
            budget(start)
            if previous_start is None or start > previous_start:
                break
            hull.pop()
        hull.append((slope, intercept, start if hull else None))
    # On each hull segment, the upper envelope is affine. Check its
    # interval endpoints; flat pieces are included by the same rule.
    options = [(max(map(abs, xs)), Fraction(0)),
               (max(map(abs, ys)), Fraction(1))]
    for s, c, x in hull:
        if x is not None and 0 < x < 1:
            options.append((c+s*x, x))
    return min(options)


def audit(payload):
    fields = {"observed_a", "observed_b", "window_s", "offset_s",
              "max_gap_a_s", "max_gap_b_s", "max_linf_v"}
    if type(payload) is not dict or payload.keys() != fields:
        raise ValueError("unexpected shift audit fields")
    l, r = _pair(payload["window_s"])
    lo, hi = _pair(payload["offset_s"])
    limit = number(payload["max_linf_v"])
    if not l < r or lo > hi or limit < 0:
        raise ValueError("invalid window, shift or threshold")
    a = _Trace(payload["observed_a"], number(payload["max_gap_a_s"]))
    b = _Trace(payload["observed_b"], number(payload["max_gap_b_s"]))
    if not a.covers(l, r) or not b.covers(l-hi, r-lo):
        return {"status":"HOLD", "reason":"INCOMPLETE_SWEPT_TRACE_SUPPORT"}
    fixed = [l] + [x for x in a.ts if l < x < r] + [r]
    swept = [s for s in b.ts if l-hi <= s <= r-lo]
    if lo == hi:
        val = max(map(abs, _peak(a, b, fixed, [s for s in swept if l < s+lo < r], lo)))
        best, worst = (val, lo), (val, lo)
    else:
        cuts = sorted({lo, hi} | {t-s for t in fixed for s in swept if lo < t-s < hi})
        if len(cuts)*(len(fixed)+len(swept)) > MAX_WORK:
            return {"status":"HOLD", "reason":"EXACT_PARTITION_BUDGET_EXCEEDED"}
        best = worst = None
        for left, right in zip(cuts, cuts[1:]):
            mid = (left+right)/2
            movable = [s for s in swept if l < s+mid < r]
            x, y = (_peak(a, b, fixed, movable, o) for o in (left, right))
            distance, u = _cell_min(x, y)
            w = left+(right-left)*u
            budget(distance, w)
            candidate_best = distance, w
            candidate_worst = max((max(map(abs, x)), -left),
                                  (max(map(abs, y)), -right))
            best = min(best, candidate_best) if best is not None else candidate_best
            worst = max(worst, candidate_worst) if worst is not None else candidate_worst
        worst = worst[0], -worst[1]
    status = "PASS" if worst[0] <= limit else "FAIL" if best[0] > limit else "HOLD"
    return {"status": status, "scope":"CONTINUOUS_RECORDED_PWL_CONSTANT_SHIFT_ONLY",
            "linf_v": [str(best[0]), str(worst[0])],
            "offset_witness_s": [str(best[1]), str(worst[1])]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--expected-sha256", required=True)
    args = p.parse_args(argv)
    try:
        with args.receipt.open("rb") as handle:
            raw = handle.read(MAX_BYTES+1)
        if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != args.expected_sha256:
            raise ValueError("receipt size or external SHA-256 mismatch")
        out = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        out = {"status":"HOLD","reason":str(exc)}
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
