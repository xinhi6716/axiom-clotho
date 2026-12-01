#!/usr/bin/env python3
"""Build exact causal descriptors from a frozen commanded voltage schedule."""
import argparse
import hashlib
import json
import os
import stat
import sys

_LIMIT = 4 * 1024 * 1024
_SCHEMA = "rram-command-prefix-v1"


def _keys(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError("unexpected or missing fields")


def _int(value):
    if type(value) is not int or not -(1 << 53) < value < (1 << 53):
        raise ValueError("time and voltage must be bounded integer ticks")
    return value


def describe(value):
    _keys(value, ("schema", "events"))
    if value["schema"] != _SCHEMA:
        raise ValueError("unsupported command schedule schema")
    events = value["events"]
    if not isinstance(events, list) or not 1 <= len(events) <= 20000:
        raise ValueError("supply between 1 and 20,000 ordered commands")
    previous_t = previous_v = None
    sign = 0
    segment_start = None
    signed = absolute = reversals = 0
    descriptors = []
    for i, event in enumerate(events):
        _keys(event, ("t", "v"))
        t, v = _int(event["t"]), _int(event["v"])
        if t < 0 or (i == 0 and t != 0) or (i and t <= previous_t):
            raise ValueError("time starts at zero and increases strictly")
        dv = 0
        if i:
            dt = t - previous_t
            # Zero-order-hold is a declared waveform, not the measured voltage.
            signed += dt * previous_v
            absolute += dt * abs(previous_v)
            dv = v - previous_v
            step = (dv > 0) - (dv < 0)
            if step and step != sign:
                reversals += int(sign != 0)
                segment_start = t
                sign = step
        descriptors.append({
            "position": i, "time_tick": t, "command_tick": v,
            "step_tick": dv, "direction": sign, "reversal_count": reversals,
            "time_in_direction_ticks": None if segment_start is None else t - segment_start,
            "signed_command_time_integral_ticks": str(signed),
            "absolute_command_time_integral_ticks": str(absolute),
        })
        previous_t, previous_v = t, v
    return {"schema": _SCHEMA, "events": descriptors,
            "interpretation": "command_only_zero_order_hold_at_event"}


def _unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate JSON key")
        out[k] = v
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule")
    args = parser.parse_args()
    try:
        fd = os.open(args.schedule, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise ValueError("schedule input must be a regular file")
            raw = f.read(_LIMIT + 1)
        if len(raw) > _LIMIT:
            raise ValueError("schedule exceeds 4 MiB")
        report = describe(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique))
        report["schedule_sha256"] = hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, RecursionError) as exc:
        print(f"rram-command-prefix: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=True, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
