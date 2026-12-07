#!/usr/bin/env python3
"""Test a qualified bounded deterministic scalar response at four preparations.

The features are supplied in a single frozen Euclidean coordinate system.
In scalar-state order, the three true response distances sum to at most
L*W for a common L-Lipschitz map on a scalar interval of width W. Independently
qualified upper bounds for L and W suffice. For each measured pair we subtract
both simultaneous error radii from a downward Euclidean distance bound and
clip at zero. Every possible scalar order must therefore have true path length
at least the shortest of these lower paths. This is a sufficient exclusion
test only; pairwise minimal edges can be mutually incompatible as a path.
Inconclusive is not model acceptance, and exclusion neither proves a dimension
nor transfers to other devices, waveforms, or feature scalings.

IDs and qualification flags bind the input's declared scope. This audit does
not authenticate the originating instrument, achieved probe, or certificates.
"""

import argparse
from fractions import Fraction
from itertools import combinations, permutations
import json
from math import isqrt
from pathlib import Path
import re
import sys

MAX_BYTES = 32768
DISTANCE_SCALE = 10**12
RATIONAL = re.compile(r"-?[0-9]{1,24}(?:(?:\.[0-9]{1,24})|(?:/[0-9]{1,24}))?")
SCOPE = ("device_id", "achieved_probe_id", "metric_id")


def _fields(obj, fields):
    if type(obj) is not dict or obj.keys() != set(fields):
        raise ValueError("expected exactly these fields: " + ", ".join(fields))


def _identity(value):
    if (type(value) is not str or not 1 <= len(value) <= 128 or
            value != value.strip() or not value.isprintable()):
        raise ValueError("expected a nonempty canonical ID")
    return value


def _number(value):
    if type(value) is int and abs(value) < 10**24:
        return Fraction(value)
    if type(value) is str and RATIONAL.fullmatch(value):
        try:
            return Fraction(value)
        except ZeroDivisionError as exc:
            raise ValueError("rational denominator cannot be zero") from exc
    raise ValueError("expected bounded exact decimal or rational; no JSON floats")


def _upper(value):
    exact = _number(value)
    if exact < 0:
        raise ValueError("upper bound or error radius must be nonnegative")
    return exact


def _floor_distance(a, b):
    squared = sum((x-y)**2 for x,y in zip(a,b, strict=True))
    numerator = squared.numerator * DISTANCE_SCALE**2
    return Fraction(isqrt(numerator // squared.denominator), DISTANCE_SCALE)


def _edge(i, j):
    return (min(i,j), max(i,j))


def audit(doc):
    _fields(doc, (*SCOPE,"scalar_budget","simultaneous_error_certificate","preparations"))
    scope = {key:_identity(doc[key]) for key in SCOPE}

    def qualified(obj, *extra):
        _fields(obj, (*SCOPE,*extra))
        if any(_identity(obj[key]) != scope[key] for key in SCOPE):
            raise ValueError("device, achieved probe, and frozen metric must match throughout")

    budget_cert = doc["scalar_budget"]
    qualified(budget_cert,"certificate_id","independent_of_test_responses",
              "gain_upper","state_range_upper")
    if budget_cert["independent_of_test_responses"] is not True:
        raise ValueError("scalar gain and range bounds must be qualified independently of the tested responses")
    budget_id = _identity(budget_cert["certificate_id"])
    budget = _upper(budget_cert["gain_upper"]) * _upper(budget_cert["state_range_upper"])

    error_cert = doc["simultaneous_error_certificate"]
    qualified(error_cert,"certificate_id","simultaneous_bounds_verified")
    if error_cert["simultaneous_bounds_verified"] is not True:
        raise ValueError("all error radii must be qualified simultaneously in the frozen metric")
    error_id = _identity(error_cert["certificate_id"])

    raw = doc["preparations"]
    if type(raw) is not list or len(raw) != 4:
        raise ValueError("exactly four preparation rows required")
    observations = {}
    for prep in raw:
        qualified(prep,"preparation_id","features","radius")
        key = _identity(prep["preparation_id"])
        if key in observations:
            raise ValueError("duplicate preparation ID")
        features = prep["features"]
        if type(features) is not list or len(features) != 2:
            raise ValueError("each preparation must have two normalized features")
        observations[key] = tuple(map(_number,features)), _upper(prep["radius"])

    ids = sorted(observations)
    lowered = {}
    for i,j in combinations(ids,2):
        (a,ea), (b,eb) = observations[i], observations[j]
        lowered[i,j] = max(Fraction(0),_floor_distance(a,b)-ea-eb)
    orders = [(sum(lowered[_edge(i,j)] for i,j in zip(order,order[1:])),order)
              for order in permutations(ids) if order[0]<order[-1]]
    path_lower, order = min(orders)
    pair_lower = max(lowered.values())
    return {
        "status":"EXCLUDES_BOUNDED_SCALAR_FAMILY" if path_lower>budget else "INCONCLUSIVE",
        **scope, "budget_certificate_id":budget_id, "error_certificate_id":error_id,
        "budget":str(budget), "path_lower":str(path_lower), "pair_lower":str(pair_lower),
        "pair_excludes":pair_lower>budget, "path_order":list(order), "order_count":len(orders),
        "max_edge_pairs":[list(pair) for pair in lowered if lowered[pair]==pair_lower],
        "path_edge_lower":[str(lowered[_edge(i,j)]) for i,j in zip(order,order[1:])],
        "distance_enclosure_step":"1/1000000000000",
    }


def _unique(items):
    out = dict(items)
    if len(out) != len(items):
        raise ValueError("duplicate JSON key")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.input.open("rb") as source:
            raw = source.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:
            raise ValueError("JSON receipt exceeds size cap")
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        print(json.dumps(audit(doc), ensure_ascii=False, sort_keys=True))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid scalar response path receipt: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
