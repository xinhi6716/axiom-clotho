#!/usr/bin/env python3
"""Offline exact compatibility check for one EasyEXPERT LINEAR timing receipt."""
import argparse
from fractions import Fraction
import json
from math import ceil, floor
from pathlib import Path
import re
import sys


def seconds(value):
    if not isinstance(value, str) or len(value) > 80 or not re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", value):
        raise ValueError("times must be exact decimal strings in seconds")
    return Fraction(value)


def audit(receipt):
    if not isinstance(receipt, dict) or set(receipt) != {"mode", "hold_s", "interval_s", "integration_delay_s", "points"}:
        raise ValueError("invalid receipt fields")
    if receipt["mode"] != "LINEAR":
        raise ValueError("only the LINEAR timestamp formula is supported")
    hold, interval = map(seconds, (receipt["hold_s"], receipt["interval_s"]))
    if interval <= 0:
        raise ValueError("interval_s must be positive")
    lag = receipt["integration_delay_s"]
    if not isinstance(lag, list) or len(lag) != 2:
        raise ValueError("integration_delay_s must be a two-element list")
    lag_low, lag_high = map(seconds, lag)
    if not 0 <= lag_low <= lag_high:
        raise ValueError("invalid integration-delay bounds")
    points = receipt["points"]
    if not isinstance(points, list) or not 1 <= len(points) <= 100001:
        raise ValueError("invalid capture extent")
    gates = []
    previous_time = None
    for i, item in enumerate(points, 1):
        if not isinstance(item, dict) or set(item) != {"index", "time_s"} or type(item["index"]) is not int or item["index"] != i:
            raise ValueError("indices must be contiguous and start at 1")
        t = seconds(item["time_s"])
        if previous_time is not None and t <= previous_time:
            raise ValueError("returned timestamps must be strictly increasing")
        previous_time = t
        excess = t - hold - interval * (i - 1)
        lower = max(0, ceil((excess - lag_high) / interval))
        upper = floor((excess - lag_low) / interval)
        gates.append((lower, upper))
    # Tighten both directions under one nondecreasing hidden-slot path.
    mins, maxes = [], []
    low = 0
    for lo, hi in gates:
        low = max(low, lo)
        mins.append(low)
        if low > hi:
            return {"status": "INCOMPATIBLE", "first_incompatible_index": len(mins),
                    "required_min_slots": low, "allowed_max_slots": hi}
    high = gates[-1][1]
    for _, hi in reversed(gates):
        high = min(high, hi)
        maxes.append(high)
    maxes.reverse()
    return {"status": "MODEL_COMPATIBLE", "points": len(gates),
            "unique_hidden_slot_path": mins == maxes,
            "hidden_slot_ranges": [[low, high] for low, high in zip(mins, maxes)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as handle:
            raw = handle.read(12_000_001)
        if len(raw) > 12_000_000:
            raise ValueError("oversized receipt")
        result = audit(json.loads(raw))
    except (ValueError, RecursionError, OSError) as error:
        print(f"invalid receipt: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] == "INCOMPATIBLE")


if __name__ == "__main__":
    raise SystemExit(main())
