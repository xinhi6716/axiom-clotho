#!/usr/bin/env python3
"""Decode first threshold endpoints from point traces or per-node I–V envelopes.

Input is a JSON object with "threshold", "trigger" ("at_or_above" or
"at_or_below"), and "branches". Each branch has "branch", "voltage" and
"current" vectors in acquisition order. Voltages and thresholds are exact decimal or rational
strings; each current is an exact string, [low,high] strings, or null for
an unavailable node. Outputs are exact rational strings in the input units.

Interpolation assumes a piecewise-linear law between two adjacent nodes;
it does not establish the physical switching voltage or exclude unsampled
excursions. An optional exact positive "max_voltage_gap" in the input units
limits interpolation to adjacent samples at most that far apart, in either
scan direction. Wider pairs retain their sampled evidence without a PWL
estimate, even at a sampled equality. Intervals are sharp for the declared independent node boxes,
not statistical confidence intervals. A missing or ambiguous prefix cannot
be replaced by a later crossing.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from .audit_trace_split_digests import read_bounded
else:
    from audit_paired_current_dwell import unique_fields
    from audit_trace_split_digests import read_bounded

DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?")
RATIONAL = re.compile(r"-?[0-9]{1,640}/[1-9][0-9]{0,639}")
LIMIT = 20_000


def _number(s):
    if type(s) is str:
        if len(s) <= 48 and DECIMAL.fullmatch(s):
            return Fraction(s)
        if len(s) <= 1282 and RATIONAL.fullmatch(s):
            return Fraction(s)
    raise ValueError("expected a bounded exact decimal or rational string")


def _fields(obj, keys):
    if type(obj) is not dict or obj.keys() != set(keys):
        raise ValueError("unexpected crossing input fields")


def _current(v):
    if v is None:
        return None
    if type(v) is str:
        x = _number(v)
        return x, x
    if type(v) is not list or len(v) != 2:
        raise ValueError("expected exact current, interval, or null")
    lo, hi = map(_number, v)
    if hi < lo:
        raise ValueError("reversed current interval")
    return lo, hi


def _decode(v, y, max_voltage_gap=None):
    """Oriented currents are negative before a hit and nonnegative at one."""
    for i, interval in enumerate(y):
        if interval is None:
            return {"state": "HOLD", "reason": "MISSING_PREFIX", "first_unresolved_index": i}
        lo, hi = interval
        if hi < 0:
            continue
        if lo < 0:
            return {"state": "HOLD", "reason": "AMBIGUOUS_PREFIX", "first_unresolved_index": i}
        if i == 0:
            return {"state": "LEFT_CENSORED_SCAN", "first_hit_voltage": str(v[0])}
        first_at_exact_node = lo == hi == 0
        result = {
            "scan_pair_indices": [i - 1, i],
            "sample_voltage_scan_order": [str(v[i - 1]), str(v[i])],
        }
        if first_at_exact_node:
            j = i + 1
            while j < len(y) and y[j] == (0, 0):
                j += 1
            result["guaranteed_equal_threshold_run_scan_indices"] = [i, j - 1]
        step = v[i] - v[i - 1]
        if max_voltage_gap is not None and abs(step) > max_voltage_gap:
            return {
                **result,
                "state": "SAMPLED_ONLY",
                "reason": "MAX_VOLTAGE_GAP_EXCEEDED",
                "voltage_gap": str(abs(step)),
                "first_hit_voltage": str(v[i]),
                "interpolated_voltage_interval": None,
                "interpolated_voltage_point": None,
                "kind": "EXACT_THRESHOLD_NODE" if first_at_exact_node else "GUARANTEED_TRIGGER_NODE",
            }

        # alpha = a / (a+b), with a > 0 from the previous node and b >= 0
        # from the hit. It increases in a and decreases in b (or is constant
        # for b=0), so the resulting exact interval endpoints are attained.
        prev_lo, prev_hi = y[i - 1]
        a_lo, a_hi = -prev_hi, -prev_lo
        alpha_lo = a_lo / (a_lo + hi)
        alpha_hi = a_hi / (a_hi + lo)
        end1 = v[i - 1] + alpha_lo * step
        end2 = v[i - 1] + alpha_hi * step
        result.update({
            "state": "BRACKETED",
            "interpolated_voltage_interval": list(map(str, sorted((end1, end2)))),
            "interpolated_voltage_point": str(end1) if end1 == end2 else None,
            "kind": ("EXACT_THRESHOLD_NODE" if first_at_exact_node else
                     "INTERIOR_POINT" if end1 == end2 else "ENVELOPE"),
        })
        return result
    return {"state": "RIGHT_CENSORED_SCAN", "last_nonhit_voltage": str(v[-1])}


def decode(payload):
    keys = {"threshold", "trigger", "branches"}
    if type(payload) is dict and "max_voltage_gap" in payload:
        _fields(payload, keys | {"max_voltage_gap"})
        max_voltage_gap = _number(payload["max_voltage_gap"])
        if max_voltage_gap <= 0:
            raise ValueError("max_voltage_gap must be positive")
    else:
        _fields(payload, keys)
        max_voltage_gap = None
    threshold = _number(payload["threshold"])
    trigger = payload["trigger"]
    if trigger not in ("at_or_above", "at_or_below"):
        raise ValueError("unknown current threshold trigger")
    branches = payload["branches"]
    if type(branches) is not list or not 1 <= len(branches) <= LIMIT:
        raise ValueError("expected bounded nonempty branch roster")
    seen = set()
    total = 0
    out = []
    for branch in branches:
        _fields(branch, ("branch", "voltage", "current"))
        name = branch["branch"]
        if (type(name) is not str or not name.strip() or len(name) > 128
                or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in name)
                or name in seen):
            raise ValueError("duplicate or invalid branch label")
        seen.add(name)
        vs, ys = branch["voltage"], branch["current"]
        if type(vs) is not list or type(ys) is not list or len(vs) != len(ys) or len(vs) < 2:
            raise ValueError("voltage/current must retain the same planned node roster")
        total += len(vs)
        if total > LIMIT:
            raise ValueError("branch point budget exceeded")
        voltage = list(map(_number, vs))
        ascending = voltage[0] < voltage[-1]
        if any(not (a < b if ascending else a > b) for a, b in zip(voltage, voltage[1:])):
            raise ValueError("branch voltage must be strictly monotone in scan order")
        currents = list(map(_current, ys))
        oriented = [None if i is None else (i[0] - threshold, i[1] - threshold)
                    if trigger == "at_or_above" else (threshold - i[1], threshold - i[0])
                    for i in currents]
        out.append({"branch": name, "voltage_scan": "ASCENDING" if ascending else "DESCENDING",
                    **_decode(voltage, oriented, max_voltage_gap)})
    report = {"scope": "FIRST_SAMPLED_THRESHOLD_WITH_LOCAL_LINEAR_INTERPOLATION",
              "trigger": trigger, "threshold": str(threshold), "branches": out}
    if max_voltage_gap is not None:
        report["max_voltage_gap"] = str(max_voltage_gap)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curves", type=Path)
    a = parser.parse_args(argv)
    try:
        result = decode(json.loads(read_bounded(a.curves).decode("utf-8"), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"crossing-bracket unavailable: {exc}\n")
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
