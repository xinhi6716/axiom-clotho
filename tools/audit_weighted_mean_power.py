#!/usr/bin/env python3
"""Exact envelope for signed weighted mean V*I from paired marginal evidence."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import sys


def decimal(value):
    if not isinstance(value, str) or len(value) > 80 or not re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", value):
        raise ValueError("use exact decimal strings in SI units")
    return Fraction(value)


def signed_mean_power(voltage_range, current_range, mean_voltage, mean_current):
    """Return the sharp interval over compatible joint laws, not fixed time atoms."""
    a,b = voltage_range
    c,d = current_range
    if not a <= mean_voltage <= b or not c <= mean_current <= d:
        raise ValueError("declared mean lies outside its ordered range")
    if a == b or c == d:
        product = mean_voltage * mean_current
        return product, product
    dv,di = b-a,d-c
    p,q = (mean_voltage-a)/dv,(mean_current-c)/di
    origin = a*c + di*a*q + dv*c*p
    return (origin + dv*di*max(0,p+q-1), origin + dv*di*min(p,q))


def unique_pairs(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError("duplicate receipt key")
        out[key] = value
    return out


def audit(receipt):
    fields = {"weighting","voltage_v_range","current_a_range","mean_voltage_v","mean_current_a"}
    bound = "max_abs_signed_mean_power_w"
    if not isinstance(receipt, dict) or not fields <= receipt.keys() <= fields | {bound}:
        raise ValueError("invalid mean-power receipt fields")
    if receipt["weighting"] != "DECLARED_IDENTICAL_NONNEGATIVE_NORMALIZED":
        raise ValueError("matching nonnegative normalized weighting must be explicitly declared")

    def range_for(key):
        values = receipt[key]
        if not isinstance(values, list) or len(values) != 2:
            raise ValueError(f"{key} requires two exact bounds")
        return tuple(map(decimal, values))

    v,i = decimal(receipt["mean_voltage_v"]),decimal(receipt["mean_current_a"])
    lo,hi = signed_mean_power(range_for("voltage_v_range"),range_for("current_a_range"),v,i)
    result = {"signed_mean_power_w": list(map(str,(lo,hi))),
              "product_of_means_w": str(v*i), "status": "ENVELOPE_ONLY"}
    if bound in receipt:
        limit = decimal(receipt[bound])
        if limit < 0:
            raise ValueError("absolute signed-mean limit must be nonnegative")
        result["max_abs_signed_mean_power_w"] = str(limit)
        result["status"] = ("GUARANTEED_WITHIN_BOUND" if -limit <= lo <= hi <= limit
                            else "EVERY_COMPATIBLE_LAW_VIOLATES" if lo > limit or hi < -limit
                            else "NOT_GUARANTEED_BY_MARGINALS")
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
        result = audit(json.loads(raw,object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid mean-power receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result,sort_keys=True))
    return int(result["status"] in ("EVERY_COMPATIBLE_LAW_VIOLATES","NOT_GUARANTEED_BY_MARGINALS"))


if __name__ == "__main__":
    raise SystemExit(main())
