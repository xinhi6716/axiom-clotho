#!/usr/bin/env python3
"""Conditional exact mean V*I bounds under a fixed passive shunt law.

If V=RI pointwise on the common weighted support, R>0, then mean power
is R E[I²]. The lower bound follows from nonnegative variance, the upper
from E[(I-L)(U-I)] >= 0 (Bhatia–Davis, DOI 10.1080/00029890.2000.12005203).
A constant current and an endpoint mixture attain the bounds over compatible
laws; fixed ADC weights may not attain the upper. L,U are enclosing bounds.
This audit does not infer the law or bound peak power, energy, or temperature.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs


def passive_mean_power(resistance, current_range, mean_current):
    low, high = current_range
    if resistance <= 0:
        raise ValueError("declared fixed resistance must be positive")
    if not low <= mean_current <= high:
        raise ValueError("declared mean lies outside its ordered current range")
    return (resistance * mean_current**2,
            resistance * ((low + high) * mean_current - low * high))


def audit(receipt):
    required = {"weighting", "pointwise_law", "resistance_ohm", "current_a_range", "mean_current_a"}
    bound = "max_mean_power_w"
    if not isinstance(receipt, dict) or not required <= receipt.keys() <= required | {bound}:
        raise ValueError("invalid passive-shunt receipt fields")
    if receipt["weighting"] != "DECLARED_IDENTICAL_NONNEGATIVE_NORMALIZED":
        raise ValueError("matching nonnegative normalized weighting must be explicitly declared")
    if receipt["pointwise_law"] != "EXTERNALLY_ESTABLISHED_V_EQUALS_R_I_ON_SUPPORT":
        raise ValueError("externally established pointwise V=RI on the weighted support must be declared")
    values = receipt["current_a_range"]
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError("current_a_range requires two exact bounds")
    low, high = passive_mean_power(decimal(receipt["resistance_ohm"]),
                                   tuple(map(decimal, values)), decimal(receipt["mean_current_a"]))
    result = {"mean_power_w": list(map(str, (low, high))),
              "scope": "CONDITIONAL_ON_DECLARED_POINTWISE_LAW_AND_WEIGHTING",
              "status": "ENVELOPE_ONLY"}
    if bound in receipt:
        limit = decimal(receipt[bound])
        if limit < 0:
            raise ValueError("mean-power limit must be nonnegative")
        result[bound] = str(limit)
        result["status"] = ("GUARANTEED_WITHIN_BOUND" if high <= limit
                            else "EVERY_COMPATIBLE_LAW_VIOLATES" if low > limit
                            else "NOT_GUARANTEED_BY_DECLARED_EVIDENCE")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    arg = parser.parse_args()
    try:
        with arg.receipt.open("rb") as handle:
            raw = handle.read(16385)
        if len(raw) > 16384:
            raise ValueError("oversized receipt")
        result = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid passive-shunt receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] not in {"ENVELOPE_ONLY", "GUARANTEED_WITHIN_BOUND"})


if __name__ == "__main__":
    raise SystemExit(main())
