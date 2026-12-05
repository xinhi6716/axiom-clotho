#!/usr/bin/env python3
"""Prepare signed branchwise I–V curves on an independently frozen voltage grid.

Plan: {"branches": [{"branch": ID, "direction": "UP"|"DOWN",
"voltage_v": [decimal strings in scan order], "max_gap_v": decimal string}]}.
Trace: {"branches": {ID: {"voltage_v": [decimal strings], "current_a":
[decimal strings or null]} or null}}. An absent branch must be explicit null.
Raw trace numbers also accept scientific notation with exponents from -18 to
18; frozen grid and gap cap continue to require plain decimal strings.
All trace rows, including unobserved currents, remain in acquisition order.

Outputs preserve grid order, exact signed current (integer or fraction string),
null for unsupported coordinates, a parallel support mask and per-coordinate
evidence. The mask includes interpolated values; only OBSERVED_NODE is a raw
observation.
Interpolation is piecewise linear only between two adjacent observed samples
inside the frozen voltage gap cap. A point on a measured node needs no bracket.
The tool cannot detect acquisition rows silently omitted by the source.
"""
import argparse
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from .audit_trace_split_digests import read_bounded
else:
    from audit_paired_current_dwell import unique_fields
    from audit_trace_split_digests import read_bounded

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
SHA = re.compile(r"[a-f0-9]{64}")
DECIMAL = re.compile(r"[+-]?[0-9]{1,12}(?:\.[0-9]{1,18})?")
TRACE_SCIENTIFIC = re.compile(r"[+-]?[0-9]{1,12}(?:\.[0-9]{1,18})?[eE]([+-]?[0-9]{1,2})")
MAX_TRACE_EXPONENT = 18
MAX_BRANCHES = 16
MAX_COORDS = 20_000


def shape(obj, fields):
    if type(obj) is not dict or obj.keys() != set(fields):
        raise ValueError("unexpected or missing object fields")


def array(items, maximum, minimum=1):
    if type(items) is not list or not minimum <= len(items) <= maximum:
        raise ValueError("unexpected list length")
    return items


def number(raw):
    if type(raw) is not str or not DECIMAL.fullmatch(raw):
        raise ValueError("expected bounded decimal string in declared SI units")
    return Fraction(raw)


def raw_number(raw):
    scientific = TRACE_SCIENTIFIC.fullmatch(raw) if type(raw) is str else None
    if scientific is None:
        return number(raw)
    if abs(int(scientific.group(1))) > MAX_TRACE_EXPONENT:
        raise ValueError("raw trace exponent exceeds magnitude 18")
    return Fraction(raw)


def monotone(items, sign):
    oriented = [sign * value for value in items]
    if any(a >= b for a, b in zip(oriented, oriented[1:])):
        raise ValueError("voltage order contradicts branch direction or contains duplicated nodes")
    return oriented


def align_branch(branch, raw, grid, sign, cap):
    v, i = [], []
    if raw is not None:
        shape(raw, ("voltage_v", "current_a"))
        v = [raw_number(x) for x in array(raw["voltage_v"], MAX_COORDS)]
        i = [None if x is None else raw_number(x) for x in array(raw["current_a"], len(v), len(v))]
    oriented = monotone(v, sign)
    currents, evidence = [], []

    for x in grid:
        y = None
        indices = []
        width = None
        if not oriented:
            status = "ABSENT_BRANCH"
        else:
            k = bisect_left(oriented, sign * x)
            if k < len(v) and v[k] == x:
                indices = [k]
                y = i[k]
                status = "MISSING_NODE" if y is None else "OBSERVED_NODE"
            elif k == 0 or k == len(v):
                status = "OUTSIDE_SUPPORT"
            else:
                indices = [k - 1, k]
                width = abs(v[k] - v[k - 1])
                if i[k - 1] is None or i[k] is None:
                    status = "MISSING_BRACKET"
                elif width > cap:
                    status = "VOLTAGE_GAP_EXCEEDS_CAP"
                else:
                    y = i[k - 1] + (i[k] - i[k - 1]) * (x - v[k - 1]) / (v[k] - v[k - 1])
                    status = "INTERPOLATED"
        currents.append(None if y is None else str(y))
        evidence.append({"status": status, "source_indices": indices,
                         "voltage_gap_v": None if width is None else str(width)})
    return {"branch": branch["branch"], "direction": branch["direction"],
            "voltage_v": list(branch["voltage_v"]), "max_gap_v": branch["max_gap_v"],
            "current_a_exact": currents, "observed_mask": [x is not None for x in currents],
            "raw_node_count": len(v), "raw_observed_nodes": sum(x is not None for x in i),
            "counts": dict(sorted(Counter(x["status"] for x in evidence).items())),
            "evidence": evidence}


def prepare(plan, trace):
    shape(plan, ("branches",))
    shape(trace, ("branches",))
    branches, names, grids = array(plan["branches"], MAX_BRANCHES), set(), []
    grid_count = 0
    for b in branches:
        shape(b, ("branch", "direction", "voltage_v", "max_gap_v"))
        label = b["branch"]
        if type(label) is not str or not ID.fullmatch(label) or label in names:
            raise ValueError("invalid or duplicate branch ID")
        names.add(label)
        direction = b["direction"]
        if direction not in ("UP", "DOWN"):
            raise ValueError("unknown branch direction")
        sign = 1 if direction == "UP" else -1
        grid = [number(x) for x in array(b["voltage_v"], MAX_COORDS)]
        monotone(grid, sign)
        cap = number(b["max_gap_v"])
        grid_count += len(grid)
        if cap <= 0 or grid_count > MAX_COORDS:
            raise ValueError("require positive frozen gap and bounded total grid")
        grids.append((grid, sign, cap))
    shape(trace["branches"], names)
    return {"scope": "FROZEN_BRANCH_GRID_ADJACENT_OBSERVED_INTERPOLATION",
            "branches": [align_branch(b, trace["branches"][b["branch"]], *g)
                         for b, g in zip(branches, grids, strict=True)]}


def pinned(path, expected):
    if not SHA.fullmatch(expected):
        raise ValueError("expected externally recorded lowercase SHA-256")
    raw = read_bounded(path)
    if sha256(raw).hexdigest() != expected:
        raise ValueError("external SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    p.add_argument("--expected-trace-sha256", required=True)
    a = p.parse_args(argv)
    try:
        result = prepare(pinned(a.plan, a.expected_plan_sha256), pinned(a.trace, a.expected_trace_sha256))
        result.update(status="PASS", plan_sha256=a.expected_plan_sha256, trace_sha256=a.expected_trace_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
