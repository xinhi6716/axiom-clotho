#!/usr/bin/env python3
"""Summarize an exogenous sequence of bounded-state increments at each prefix."""

import argparse
import hashlib
import json
import os
import stat
import sys

_SCHEMA = "rram-saturating-prefix-v1"
_MAX_BYTES = 4 * 1024 * 1024
_MAX_STEPS = 20_000


def _tick(value):
    if type(value) is not int or abs(value) >= 2**53:
        raise ValueError("rails and increments must be integer ticks with absolute value below 2**53")
    return value


def _clip(value, low, high):
    return min(high, max(low, value))


def describe(value):
    """Return position-zero and post-step maps without using any response data."""
    if not isinstance(value, dict) or set(value) != {"schema", "rails", "increments"}:
        raise ValueError("supply exactly schema, rails, and increments")
    if value["schema"] != _SCHEMA:
        raise ValueError("unsupported saturating-prefix schema")
    rails = value["rails"]
    if not isinstance(rails, list) or len(rails) != 2:
        raise ValueError("rails must be a pair")
    low, high = map(_tick, rails)
    if low >= high:
        raise ValueError("lower rail must be strictly below the upper rail")
    increments = value["increments"]
    if not isinstance(increments, list) or len(increments) > _MAX_STEPS:
        raise ValueError("increments must be an ordered list of at most 20,000 ticks")

    def entry(n, shift, lo, hi):
        return {"applied_steps": n, "shift": str(shift), "lower_image": lo,
                "upper_image": hi, "initial_state_erased": lo == hi}

    shift, lo, hi = 0, low, high
    maps = [entry(0, shift, lo, hi)]
    for n, raw in enumerate(increments, start=1):
        step = _tick(raw)
        shift += step
        lo = _clip(lo + step, low, high)
        hi = _clip(hi + step, low, high)
        maps.append(entry(n, shift, lo, hi))
    return {"schema": _SCHEMA, "rails": [low, high], "prefix_maps": maps}


def _unique(pairs):
    values = {}
    for key, item in pairs:
        if key in values:
            raise ValueError("duplicate JSON key")
        values[key] = item
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence")
    args = parser.parse_args()
    try:
        fd = os.open(args.sequence, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("sequence input must be a regular file")
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("sequence exceeds 4 MiB")
        result = describe(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique))
        result["sequence_sha256"] = hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, RecursionError) as exc:
        print(f"rram-saturating-prefix: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
