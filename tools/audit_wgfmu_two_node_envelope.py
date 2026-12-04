#!/usr/bin/env python3
"""Bound instantaneous signed DUT voltage from independent node observations.

Input: drive_samples and reference_samples (lists of {t_s, voltage_v:[lo,hi]}),
drive_max_gap_s and reference_max_gap_s, evaluation_times_s, common_offset_s,
and path_drop_v. The clock convention is drive t = reference s + offset;
reported voltage is D(t) - R(t-offset) - path_drop.

Each lower/upper node envelope is PWL only on admitted original neighboring
segments. Every allowed offset must be supported. Exact original knots remain
valid even next to a masked gap. Sample values must already be externally
verified instantaneous node envelopes; averaged exports cannot be silently
treated as instantaneous. Clock mapping and fixture error bounds must also
be supplied independently. Pointwise results do not assert independent
offsets across points or prove any continuous in-band plateau between points.
"""

import argparse
from bisect import bisect_left, bisect_right
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import MAX_BYTES, MAX_ROWS, budget, number, unique_fields
else:
    from audit_paired_current_dwell import MAX_BYTES, MAX_ROWS, budget, number, unique_fields


def _pair(values):
    if type(values) is not list or len(values) != 2:
        raise ValueError("expected an ordered pair of exact bounds")
    lo, hi = map(number, values)
    if lo > hi:
        raise ValueError("reversed bounds")
    return lo, hi


def _merge(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return min(a[0], b[0]), max(a[1], b[1])


class _Trace:
    def __init__(self, rows, max_gap):
        cap = number(max_gap)
        if type(rows) is not list or not 1 <= len(rows) <= MAX_ROWS or cap <= 0:
            raise ValueError("need bounded original samples and a positive adjacency cap")
        self.times = []
        self.values = []
        self.gaps = [0]
        for row in rows:
            if type(row) is not dict or row.keys() != {"t_s", "voltage_v"}:
                raise ValueError("node samples must provide measured time and voltage_v bounds")
            t = number(row["t_s"])
            if self.times:
                step = t - self.times[-1]
                if step <= 0:
                    raise ValueError("times must strictly increase within each node trace")
                self.gaps.append(self.gaps[-1] + (step > cap))
            self.times.append(t)
            self.values.append(_pair(row["voltage_v"]))
        # Iterative range-extrema tree to avoid a full trace scan per offset interval.
        self.size = len(self.values)
        self.tree = [None] * self.size + self.values
        for i in range(self.size - 1, 0, -1):
            self.tree[i] = _merge(self.tree[2*i], self.tree[2*i+1])

    def _at(self, t, j):
        if self.times[j] == t:
            return self.values[j]
        a, b = self.times[j-1], self.times[j]
        x = (t-a)/(b-a)
        return tuple(v+(w-v)*x for v,w in zip(self.values[j-1], self.values[j]))

    def _knots(self, first, stop):
        left, right = first + self.size, stop + self.size
        result = None
        while left < right:
            if left % 2:
                result = _merge(result, self.tree[left])
                left += 1
            if right % 2:
                right -= 1
                result = _merge(result, self.tree[right])
            left //= 2
            right //= 2
        return result

    def extrema(self, lo, hi):
        if lo < self.times[0] or hi > self.times[-1]:
            return None
        left = bisect_right(self.times, lo) - 1
        right = bisect_left(self.times, hi)
        # A gap before/after an observed endpoint is irrelevant, but any
        # intersected open gap invalidates even a query fully inside it.
        if self.gaps[right] != self.gaps[left]:
            return None
        first = bisect_left(self.times, lo)
        stop = bisect_right(self.times, hi)
        result = _merge(self._at(lo, first), self._at(hi, right))
        return _merge(result, self._knots(first, stop))


def _fmt(pair):
    if pair is None:
        return None
    budget(*pair)
    return list(map(str, pair))


def audit(payload):
    if type(payload) is not dict or payload.keys() != {
        "drive_samples", "reference_samples", "evaluation_times_s",
        "common_offset_s", "path_drop_v", "drive_max_gap_s", "reference_max_gap_s"
    }:
        raise ValueError("expected two node traces, evaluation times, offset and path bounds")
    drive = _Trace(payload["drive_samples"], payload["drive_max_gap_s"])
    reference = _Trace(payload["reference_samples"], payload["reference_max_gap_s"])
    dtlo, dthi = _pair(payload["common_offset_s"])
    pathlo, pathhi = _pair(payload["path_drop_v"])
    evals = payload["evaluation_times_s"]
    if type(evals) is not list or not 1 <= len(evals) <= MAX_ROWS:
        raise ValueError("expected bounded nonempty evaluation times")
    times = list(map(number, evals))
    if any(b <= a for a,b in zip(times, times[1:])):
        raise ValueError("evaluation times must be unique and strictly increasing")
    points = []
    for t in times:
        support = t-dthi, t-dtlo
        d, ref = drive.extrema(t,t), reference.extrema(*support)
        dut = None if d is None or ref is None else (d[0]-ref[1]-pathhi, d[1]-ref[0]-pathlo)
        points.append({"t_s": str(t), "dut_voltage_v": _fmt(dut),
                       "drive_voltage_v": _fmt(d), "reference_voltage_v": _fmt(ref),
                       "reference_support_s": _fmt(support),
                       "status": "HOLD" if dut is None else "PASS"})
    return {
        "status": "HOLD" if any(x["status"] == "HOLD" for x in points) else "PASS",
        "scope": "POINTWISE_DECLARED_NODE_PWL_AND_COMMON_OFFSET_ONLY",
        "points": points,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--expected-sha256", required=True)
    args = p.parse_args(argv)
    try:
        with args.trace.open("rb") as f:
            raw = f.read(MAX_BYTES+1)
        if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != args.expected_sha256:
            raise ValueError("trace byte size or external SHA-256 mismatch")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
