#!/usr/bin/env python3
"""Predict masked functional curves with a frozen local-neighbor rule.

Plan: {"features":[{"name":..., "scale":...}],
       "grid":[{"branch":..., "voltage":...}], "radius":..., "k":...}.
Train: {"rows":[{"device_id":..., "x":[...], "y":[number|null,...]}]}.
Query: {"rows":[{"device_id":..., "x":[...]}]}. Input IDs must be canonical
physical device IDs; one row per device, with no train/query overlap. Grid
order is arbitrary and preserved; the same voltage on two branches is two
different targets. Numeric inputs can be bounded JSON numbers or exact rational
strings such as "1/3" (also accepts plain decimal strings). JSON null in the train curve means unobserved, not zero.

Within the inclusive radius in frozen standardized Euclidean distance, take
the k nearest observed devices separately at each coordinate, breaking exact
ties by device ID, and return their median. An optional frozen plan field
"tie_policy":"include_all_at_k" instead takes the median of all observations
at or below the kth distance, so unordered device labels do not select among
equidistant records. This can use more than k devices but never outside the
radius; freeze the choice before scoring. Do not relax k/radius, impute or
interpolate missing targets, or inspect query targets. This is a baseline,
not a confidence interval or a guarantee of convex-hull support. Feature
scales, radii, grid and k must be chosen without held target information.
"""
import argparse
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from .audit_trace_split_digests import read_bounded
else:
    from audit_paired_current_dwell import unique_fields
    from audit_trace_split_digests import read_bounded

IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}")
PIN = re.compile(r"[a-f0-9]{64}")
RATIONAL = re.compile(r"(-?[0-9]{1,31})/([1-9][0-9]{0,30})")
NUM_TEXT = re.compile(r"-?[0-9]{1,31}(?:[.][0-9]{1,30})?")
MAX_DIM = 32
MAX_GRID = 256
MAX_TRAIN = 2048
MAX_QUERY = 512
MAX_WORK = 2_000_000


def _fields(obj, names):
    if type(obj) is not dict or obj.keys() != set(names):
        raise ValueError("unexpected plan, training or query fields")


def _list(value, size, label, *, exact=False):
    if type(value) is not list or not (len(value) == size if exact else 1 <= len(value) <= size):
        raise ValueError(f"unexpected {label} count")
    return value


def _number(value):
    if type(value) is str:
        m = RATIONAL.fullmatch(value)
        if m:
            return Fraction(int(m[1]), int(m[2]))
        if NUM_TEXT.fullmatch(value):
            value = Decimal(value)
        else:
            raise ValueError("expected a bounded exact numeric string")
    if type(value) is int:
        if abs(value) >= 10**31:
            raise ValueError("number is outside exact decimal bounds")
        return Fraction(value)
    if type(value) is not Decimal or not value.is_finite():
        raise ValueError("expected finite JSON numeric value")
    t = value.as_tuple()
    if len(t.digits) > 40 or not -30 <= t.exponent <= 30 or value.adjusted() > 30:
        raise ValueError("number is outside exact decimal bounds")
    return Fraction(value)


def _id(value):
    if type(value) is not str or not IDENT.fullmatch(value):
        raise ValueError("expected exact bounded identifier")
    return value


def _cfg(plan):
    base = {"features", "grid", "radius", "k"}
    if type(plan) is not dict or plan.keys() not in (base, base | {"tie_policy"}):
        raise ValueError("unexpected plan, training or query fields")
    include_ties = "tie_policy" in plan
    if include_ties and plan["tie_policy"] != "include_all_at_k":
        raise ValueError("unsupported frozen tie policy")
    features = {}
    for entry in _list(plan["features"], MAX_DIM, "feature"):
        _fields(entry, ("name", "scale"))
        name, scale = _id(entry["name"]), _number(entry["scale"])
        if name in features or scale <= 0:
            raise ValueError("feature names must be unique and scales positive")
        features[name] = scale
    coords, seen = [], set()
    for entry in _list(plan["grid"], MAX_GRID, "grid"):
        _fields(entry, ("branch", "voltage"))
        coord = (_id(entry["branch"]), _number(entry["voltage"]))
        if coord in seen:
            raise ValueError("duplicate branch-voltage coordinate")
        seen.add(coord)
        coords.append(coord)
    k, radius = plan["k"], _number(plan["radius"])
    if type(k) is not int or not 1 <= k <= MAX_TRAIN or radius < 0:
        raise ValueError("k must be a bounded positive integer and radius nonnegative")
    return tuple(features.values()), coords, k, radius * radius, include_ties


def _rows(data, dims, grids, is_train):
    _fields(data, ("rows",))
    rows, ids = [], set()
    for row in _list(data["rows"], MAX_TRAIN if is_train else MAX_QUERY, "device"):
        _fields(row, ("device_id", "x", "y") if is_train else ("device_id", "x"))
        device = _id(row["device_id"])
        if device in ids:
            raise ValueError("duplicate canonical device ID")
        ids.add(device)
        x = tuple(_number(v) / scale for v, scale in
                  zip(_list(row["x"], len(dims), "input feature", exact=True), dims))
        y = (tuple(None if v is None else _number(v) for v in
                   _list(row["y"], grids, "curve coordinate", exact=True)) if is_train else ())
        rows.append((device, x, y))
    return rows, ids


def predict(plan, train, queries):
    scales, grid, k, radius2, include_ties = _cfg(plan)
    training, train_ids = _rows(train, scales, len(grid), True)
    requested, query_ids = _rows(queries, scales, len(grid), False)
    if train_ids & query_ids:
        raise ValueError("canonical device occurs in training and queries")
    if len(requested) * len(training) * (len(grid) + len(scales)) > MAX_WORK:
        raise ValueError("frozen tabular work budget exceeded")
    predictions = []
    for query_id, x, _ in requested:
        nearby = []
        for device, tx, ty in training:
            d2 = sum((a - b)**2 for a, b in zip(x, tx))
            if d2 <= radius2:
                nearby.append((d2, device, ty))
        nearby.sort()
        curve = []
        for j in range(len(grid)):
            observed = [(d2, y[j]) for d2, _, y in nearby if y[j] is not None]
            count = len(observed)
            if count < k:
                row = {"prediction": None, "prediction_exact": None, "status": "INSUFFICIENT_LOCAL_SUPPORT",
                       "observed_local_devices": count, "kth_distance_squared": None}
                if include_ties:
                    row["used_local_devices"] = 0
                curve.append(row)
                continue
            kth = observed[k-1][0]
            vals = sorted(v for d2, v in observed if d2 <= kth) if include_ties else sorted(v for _, v in observed[:k])
            n = len(vals)
            median = (vals[(n-1)//2] + vals[n//2])/2
            row = {"prediction": float(median), "prediction_exact": str(median), "status": "PREDICTED",
                   "observed_local_devices": count, "kth_distance_squared": str(kth)}
            if include_ties:
                row["used_local_devices"] = n
            curve.append(row)
        predictions.append({"device_id": query_id, "curve": curve})
    result = {"scope": "MASKED_LOCAL_MEDIAN_FROZEN_SUPPORT",
            "grid": [{"branch": branch, "voltage_exact": str(voltage)} for branch, voltage in grid],
            "predictions": predictions,
            "training_devices": len(training)}
    if include_ties:
        result["tie_policy"] = plan["tie_policy"]
    return result


def _parse_decimal(token):
    if len(token) > 96:
        raise ValueError("numeric token exceeds the decimal size cap")
    try:
        return Decimal(token)
    except InvalidOperation as exc:
        raise ValueError("invalid bounded decimal") from exc


def _pinned(path, pin):
    raw = read_bounded(path)
    if not PIN.fullmatch(pin) or sha256(raw).hexdigest() != pin:
        raise ValueError("external lowercase SHA-256 pin does not match")
    return json.loads(raw.decode("utf-8"), parse_float=_parse_decimal, object_pairs_hook=unique_fields)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "train", "queries"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        pins = {f"{name}_sha256": getattr(args, f"expected_{name}_sha256")
                for name in ("plan", "train", "queries")}
        docs = [_pinned(getattr(args, name), pins[f"{name}_sha256"])
                for name in ("plan", "train", "queries")]
        result = {**predict(*docs), **pins}
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"local masked curve prediction unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
