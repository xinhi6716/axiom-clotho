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
    required = {"mode", "hold_s", "interval_s", "integration_delay_s", "points"}
    if not isinstance(receipt, dict) or not required <= receipt.keys() <= required | {"completion"}:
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
    completion = None
    if "completion" in receipt:
        c = receipt["completion"]
        if not isinstance(c, dict) or set(c) != {"configured_samples", "attested_acquired_samples", "termination"}:
            raise ValueError("invalid completion fields")
        configured, acquired = c["configured_samples"], c["attested_acquired_samples"]
        termination = c["termination"]
        if (type(configured) is not int or type(acquired) is not int
                or not 1 <= configured <= 100001 or not 1 <= acquired <= 100001
                or termination not in ("SAMPLE_LIMIT", "LINEAR_TIME_LIMIT", "EARLY_OR_UNKNOWN")):
            raise ValueError("invalid completion receipt")
        # Keysight's elapsed measurement-time cap applies strictly below 2 ms.
        # It is not the exported timestamp of the last integration start.
        short_interval = interval < Fraction(1, 500)
        completion = {
            **c,
            "visible_samples": len(points),
            "linear_time_limit_applicable": short_interval,
            "linear_time_limit_s": str(interval * configured) if short_interval else None,
            "issues": [],
        }
        if acquired > configured:
            completion["issues"].append("ACQUIRED_EXCEEDS_CONFIGURED")
        if len(points) != acquired:
            completion["issues"].append("VISIBLE_COUNT_MISMATCH")
        if termination == "SAMPLE_LIMIT" and acquired != configured:
            completion["issues"].append("SAMPLE_LIMIT_COUNT_MISMATCH")
        count_mismatch = bool(completion["issues"])
        if termination == "LINEAR_TIME_LIMIT" and not short_interval:
            completion["issues"].append("LINEAR_TIME_LIMIT_NOT_APPLICABLE")
        completion["status"] = ("COUNT_MISMATCH" if count_mismatch else
                                "TERMINATION_INCOMPATIBLE" if completion["issues"] else
                                "MATCHES_CONFIGURED_COUNT" if acquired == configured else
                                "MATCHES_ATTESTED_SHORT_COUNT")

    def result(status, **fields):
        if completion is not None:
            fields["completion"] = completion
            if completion["issues"]:
                status = "INCOMPATIBLE"
        return {"status": status, **fields}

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
            return result("INCOMPATIBLE", first_incompatible_index=len(mins),
                          required_min_slots=low, allowed_max_slots=hi)
    high = gates[-1][1]
    for _, hi in reversed(gates):
        high = min(high, hi)
        maxes.append(high)
    maxes.reverse()
    return result("MODEL_COMPATIBLE", points=len(gates),
                  unique_hidden_slot_path=mins == maxes,
                  hidden_slot_ranges=[[low, high] for low, high in zip(mins, maxes)],
                  hidden_slots_between_first_and_last=[max(0, mins[-1] - maxes[0]),
                                                       maxes[-1] - mins[0] if len(gates) > 1 else 0])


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
