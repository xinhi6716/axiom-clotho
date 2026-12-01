#!/usr/bin/env python3
"""Audit joint two-descriptor support against an exact training convex hull."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import os
import re
import stat

_SCHEMA = "rram-descriptor-hull-v1"
_NUM = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
_STATES = ("outside", "boundary", "interior")


def _number(value):
    if type(value) is not str or len(value) > 64 or not _NUM.fullmatch(value):
        raise ValueError("descriptor values must be bounded decimal strings")
    return Fraction(value)


def _turn(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _hull(points):
    points = sorted(set(points))
    if len(points) == 1:
        return points
    chains = []
    for order in (points, reversed(points)):
        chain = []
        for p in order:
            while len(chain) >= 2 and _turn(chain[-2], chain[-1], p) <= 0:
                chain.pop()
            chain.append(p)
        chains.extend(chain[:-1])
    return chains


def _location(h, p):
    if len(h) == 1:
        return "boundary" if h[0] == p else "outside"
    if len(h) == 2:
        return "boundary" if h[0] <= p <= h[1] and _turn(*h, p) == 0 else "outside"

    # Convex vertices are CCW. First exclude points beyond either outer ray,
    # then find the containing angular sector and test only its hull edge.
    first, last = _turn(h[0], h[1], p), _turn(h[0], h[-1], p)
    if first < 0 or last > 0:
        return "outside"
    if first == 0:
        return "boundary" if min(h[0], h[1]) <= p <= max(h[0], h[1]) else "outside"
    if last == 0:
        return "boundary" if min(h[0], h[-1]) <= p <= max(h[0], h[-1]) else "outside"
    lo, hi = 1, len(h)-1
    while hi-lo > 1:
        mid = (lo+hi)//2
        if _turn(h[0], h[mid], p) >= 0:
            lo = mid
        else:
            hi = mid
    edge = _turn(h[lo], h[hi], p)
    return "interior" if edge > 0 else "boundary" if edge == 0 else "outside"


def _name(value):
    if (type(value) is not str or not value.strip() or len(value) > 200
            or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in value)):
        raise ValueError("invalid unit or axis name")
    return value


def audit(value):
    if not isinstance(value, dict) or set(value) != {"schema", "axes", "fit", "evaluate"}:
        raise ValueError("invalid hull input fields")
    if value["schema"] != _SCHEMA:
        raise ValueError("invalid hull schema")
    raw_axes = value["axes"]
    if not isinstance(raw_axes, list) or len(raw_axes) != 2:
        raise ValueError("exactly two ordered axes are required")
    axes = list(map(_name, raw_axes))
    if axes[0] == axes[1]:
        raise ValueError("axis names must be distinct")
    ids = set()

    def rows(role):
        data = value[role]
        if not isinstance(data, list) or not 1 <= len(data) <= 20000:
            raise ValueError("each split needs 1 to 20,000 declared units")
        for row in data:
            if not isinstance(row, dict) or set(row) != {"unit", "coordinates"}:
                raise ValueError("invalid unit fields")
            name = _name(row["unit"])
            if name in ids:
                raise ValueError("duplicate or overlapping fit/evaluation unit")
            ids.add(name)
            co = row["coordinates"]
            if not isinstance(co, list) or len(co) != 2:
                raise ValueError("exactly two ordered coordinates are required")
            yield name, tuple(map(_number, co))

    fit = [p for _, p in rows("fit")]
    hull = _hull(fit)
    bounds = [(min(p[i] for p in hull), max(p[i] for p in hull)) for i in range(2)]
    out = []
    counts = Counter(dict.fromkeys(_STATES, 0))
    gaps = 0
    for unit, point in rows("evaluate"):
        loc = _location(hull, point)
        box = all(low <= x <= high for x, (low, high) in zip(point, bounds))
        gaps += int(box and loc == "outside")
        counts[loc] += 1
        out.append({"unit": unit, "support": loc, "inside_marginal_box": box})
    return {"schema": _SCHEMA, "axes": axes, "fit_units": len(fit),
            "hull_vertices": len(hull), "hull_dimension": min(len(hull)-1, 2),
            "attempted_units": len(out), "support_counts": dict(counts),
            "marginal_only_units": gaps, "evaluation": out}


def _pairs(fields):
    result = {}
    for k, v in fields:
        if k in result:
            raise ValueError("duplicate JSON key")
        result[k] = v
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    args = parser.parse_args()
    try:
        fd = os.open(args.input, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("hull input must be a regular file")
            raw = stream.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError("hull input exceeds 4 MiB")
        out = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs))
        out["input_sha256"] = hashlib.sha256(raw).hexdigest()
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"rram-descriptor-hull: {exc}\n")
    print(json.dumps(out, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
