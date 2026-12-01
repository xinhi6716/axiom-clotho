#!/usr/bin/env python3
"""Audit representation loss for an exact frozen one-mode decoder per I–V branch."""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import stat
import sys

_SCHEMA = "iv-branch-decoder-v1"
_DECIMAL = re.compile(r"[+-]?[0-9]{1,12}(?:\.[0-9]{1,12})?")
_LIMIT = 2 * 1024 * 1024


def _shape(value, keys):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError("unexpected or missing object keys")


def _label(s):
    if (type(s) is not str or not s.strip() or len(s) > 128
            or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in s)):
        raise ValueError("invalid branch or device label")
    return s


def _number(s):
    if type(s) is not str or not _DECIMAL.fullmatch(s):
        raise ValueError("expected bounded decimal string")
    return Fraction(s)


def _vector(raw, length):
    if type(raw) is not list or len(raw) != length:
        raise ValueError("all attempted positions must be present")
    return tuple(map(_number, raw))


def _exact(x):
    return {"numerator": str(x.numerator), "denominator": str(x.denominator)}


def audit(raw):
    _shape(raw, ("schema", "branches", "train", "evaluate"))
    if raw["schema"] != _SCHEMA:
        raise ValueError("unsupported schema")
    branches = raw["branches"]
    if type(branches) is not list or not 1 <= len(branches) <= 8:
        raise ValueError("expected 1–8 declared branches")
    order = {}
    for b in branches:
        _shape(b, ("branch", "voltage", "mode", "diagnostic_positions"))
        label = _label(b["branch"])
        if label in order:
            raise ValueError("duplicate branch label")
        v = b["voltage"]
        if type(v) is not list or not 2 <= len(v) <= 256:
            raise ValueError("expected 2–256 planned branch points")
        values = _vector(v, len(v))
        pairs = tuple(zip(values, values[1:]))
        if not (all(a < b for a, b in pairs) or all(a > b for a, b in pairs)):
            raise ValueError("planned voltage must be strictly monotonic")
        mode = _vector(b["mode"], len(v))
        norm = sum(x*x for x in mode)
        if not norm:
            raise ValueError("zero decoder mode")
        window = b["diagnostic_positions"]
        if (type(window) is not list or not window
                or any(type(i) is not int or not 0 <= i < len(v) for i in window)
                or len(set(window)) != len(window)):
            raise ValueError("invalid diagnostic positions")
        order[label] = (values, mode, norm, tuple(window))

    seen = set()
    roles = {}
    total_points = sum(len(v) for v, *_ in order.values())
    attempted = 0
    for role in ("train", "evaluate"):
        devices = raw[role]
        if type(devices) is not list or not 1 <= len(devices) <= 256:
            raise ValueError("each role needs 1–256 complete devices")
        attempted += len(devices) * total_points
        if attempted > 16384:
            raise ValueError("too many attempted positions")
        outcomes = []
        for dev in devices:
            _shape(dev, ("device", "branches"))
            tag = _label(dev["device"])
            if tag in seen:
                raise ValueError("device duplicated within or across roles")
            seen.add(tag)
            _shape(dev["branches"], order)
            path = {}
            for label, item in dev["branches"].items():
                _shape(item, ("voltage", "current"))
                volt = order[label][0]
                if _vector(item["voltage"], len(volt)) != volt:
                    raise ValueError("voltage roster differs from frozen branch order")
                path[label] = _vector(item["current"], len(volt))
            outcomes.append(path)
        roles[role] = outcomes

    train = roles["train"]
    result = {}
    for label, (volt, mode, norm, window) in order.items():
        center = tuple(sum(points)/len(train) for points in zip(*(p[label] for p in train)))
        scope = {}
        for role, paths in roles.items():
            all_squares = local_squares = Fraction(0)
            for path in paths:
                residual = tuple(y-m for y, m in zip(path[label], center))
                gain = sum(r*x for r, x in zip(residual, mode))/norm
                squares = tuple((r-gain*x)**2 for r, x in zip(residual, mode))
                all_squares += sum(squares)
                local_squares += sum(squares[i] for i in window)
            scope[role] = {
                "projection_mse": _exact(all_squares/(len(paths)*len(volt))),
                "window_mse_under_same_projection": _exact(local_squares/(len(paths)*len(window))),
                "device_count": len(paths),
            }
        result[label] = {"points": len(volt), "diagnostic_points": len(window), **scope}
    return {"schema": _SCHEMA, "scoring": "outcome_oracle_projection_not_prediction",
            "attempted_points": attempted, "branches": result}


def _unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate JSON key")
        out[k] = v
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        fd = os.open(args.manifest, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("manifest must be a regular file")
            data = stream.read(_LIMIT + 1)
        if len(data) > _LIMIT:
            raise ValueError("manifest exceeds 2 MiB")
        result = audit(json.loads(data.decode("utf-8"), object_pairs_hook=_unique))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"branch-decoder: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
