#!/usr/bin/env python3
"""Audit a declared current threshold on paired, sampled I–V branches."""
import argparse
from collections import Counter
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import stat
import sys

_SCHEMA = "iv-switching-brackets-v1"
_ARMS = ("observed", "baseline", "candidate")
_NUM = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
_MAX = 4 * 1024 * 1024


def _keys(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError("unexpected or missing object keys")


def _number(value):
    if type(value) is not str or len(value) > 64 or not _NUM.fullmatch(value):
        raise ValueError("expected a bounded exact decimal string")
    return Decimal(value)


def _id(value):
    if (type(value) is not str or not value.strip() or len(value) > 256
            or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in value)):
        raise ValueError("invalid trajectory identifier")
    return value


def _bracket(sequence, threshold, side, voltages):
    has_gap = False
    for index, current in enumerate(sequence):
        if current is None:
            has_gap = True
            continue
        hit = current >= threshold if side == "at_or_above" else current <= threshold
        if hit:
            if has_gap:
                return {"state": "indeterminate_missing_prefix"}
            if index == 0:
                return {"state": "left_censored", "first_hit_voltage": voltages[0]}
            return {"state": "bracketed", "previous_voltage": voltages[index - 1],
                    "first_hit_voltage": voltages[index]}
    return {"state": "indeterminate_missing_prefix" if has_gap else "no_sampled_crossing"}


def audit(value):
    _keys(value, ("schema", "threshold", "trigger", "trajectories"))
    if value["schema"] != _SCHEMA:
        raise ValueError("unsupported schema")
    threshold = _number(value["threshold"])
    side = value["trigger"]
    if side not in ("at_or_above", "at_or_below"):
        raise ValueError("unsupported threshold trigger")
    tracks = value["trajectories"]
    if not isinstance(tracks, list) or not 1 <= len(tracks) <= 20000:
        raise ValueError("expected bounded nonempty attempted trajectory roster")
    seen = set()
    outputs = []
    totals = {a: Counter() for a in _ARMS}
    units = 0
    for track in tracks:
        _keys(track, ("trajectory", "voltage", *_ARMS))
        tag = _id(track["trajectory"])
        if tag in seen:
            raise ValueError("duplicate attempted trajectory")
        seen.add(tag)
        v = track["voltage"]
        if not isinstance(v, list) or len(v) < 2 or units + len(v) > 20000:
            raise ValueError("invalid or oversized planned voltage roster")
        vv = list(map(_number, v))
        # Order is actual acquisition order, not sorted voltage. Equal points
        # and reversals must be split or resolved by the input contract.
        if not (all(a < b for a, b in zip(vv, vv[1:]))
                or all(a > b for a, b in zip(vv, vv[1:]))):
            raise ValueError("planned branch voltage must be strictly monotonic")
        units += len(v)
        result = {"trajectory": tag}
        for arm in _ARMS:
            raw = track[arm]
            if not isinstance(raw, list) or len(raw) != len(v):
                raise ValueError("arm must retain every attempted position; use null for missing")
            seq = [None if n is None else _number(n) for n in raw]
            result[arm] = _bracket(seq, threshold, side, v)
            totals[arm][result[arm]["state"]] += 1
        outputs.append(result)
    paired = sum(all(t[a]["state"] == "bracketed" for a in _ARMS) for t in outputs)
    return {"schema": _SCHEMA, "threshold": value["threshold"], "trigger": side,
            "attempted_trajectories": len(outputs), "attempted_points": units,
            "jointly_bracketed_trajectories": paired,
            "counts": {a: dict(totals[a]) for a in _ARMS}, "trajectories": outputs}


def _unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("duplicate JSON key")
        obj[k] = v
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        fd = os.open(args.manifest, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("manifest input must be a regular file")
            raw = stream.read(_MAX + 1)
        if len(raw) > _MAX:
            raise ValueError("manifest exceeds 4 MiB")
        answer = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"switching-brackets: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(answer, allow_nan=False, sort_keys=True, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
