#!/usr/bin/env python3
"""Training-only static signed-sinh I–V reference on a frozen branch grid.

Use I=A*sinh(V/V0), A>=0, separately by pre-read stratum and branch. This
borrows only the conduction shape from Jiang et al. (SISPAD 2014,
doi:10.1109/SISPAD.2014.6931558); no fitted gap, dynamics or model code.
All observed training cells of a device/branch jointly have equal weight
to every other device represented in that branch. V0 is chosen by training
loss from the ordered frozen plan. Null labels are missing, not zero. Query
files are label-free and cannot affect the fit. Physical device identity,
common information across models and physical units are caller contracts.
"""
import argparse
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re

if __package__:
    from .audit_trace_split_digests import read_bounded
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_trace_split_digests import read_bounded
    from audit_paired_current_dwell import unique_fields

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
PIN = re.compile(r"[0-9a-f]{64}")
NUM = re.compile(r"[+-]?[0-9]{1,40}(?:\.[0-9]{1,24})?(?:[eE][+-]?[0-9]{1,3})?")
RATIONAL = re.compile(r"[+-]?[0-9]{1,40}/[1-9][0-9]{0,39}")
MAX_GRID = 512
MAX_DEVICES = 1024
MAX_CANDIDATES = 24
MAX_SCORES = 1_500_000
MAX_SHAPE_ARG = 100
MIN_SQUAREABLE_NORMALIZED = 1e-150


def _fields(obj, names):
    if type(obj) is not dict or obj.keys() != set(names.split()):
        raise ValueError("unexpected signed-sinh baseline fields")


def _list(value, lo, hi):
    if type(value) is not list or not lo <= len(value) <= hi:
        raise ValueError("invalid signed-sinh array length")
    return value


def _id(value):
    if type(value) is not str or not ID.fullmatch(value):
        raise ValueError("invalid signed-sinh identity")
    return value


def _number(value):
    if type(value) is int and abs(value) < 10**40:
        x = Fraction(value)
    elif type(value) is str and RATIONAL.fullmatch(value):
        x = Fraction(value)
    elif type(value) in (str, float, Decimal) and NUM.fullmatch(str(value)):
        d = Decimal(str(value))
        if abs(d.as_tuple().exponent) > 300:
            raise ValueError("signed-sinh numeric precision budget exceeded")
        x = Fraction(d)
    else:
        raise ValueError("expected bounded finite signed-sinh number")
    try:
        y = float(x)
    except OverflowError as exc:
        raise ValueError("number outside signed-sinh floating range") from exc
    if not math.isfinite(y) or (x and not y):
        raise ValueError("number outside signed-sinh floating range")
    return x, y


def _rows(doc, width, labeled):
    _fields(doc, "rows")
    seen = set()
    out = []
    for row in _list(doc["rows"], 1, MAX_DEVICES):
        _fields(row, "device_id stratum y" if labeled else "device_id stratum")
        device = _id(row["device_id"])
        if device in seen:
            raise ValueError("duplicate canonical device identity")
        seen.add(device)
        ys = None
        if labeled:
            ys = [None if y is None else _number(y)[1]
                  for y in _list(row["y"], width, width)]
        out.append((device, _id(row["stratum"]), ys))
    return sorted(out)


def _shape(v, v0):
    x = v / v0
    if abs(x) > MAX_SHAPE_ARG or (v and not x):
        return None
    return math.sinh(x)


def _fit(rows, candidates):
    # Every entry is an array of observed (exact V, approximate V, I)
    # belonging to exactly one device in the same branch/stratum.
    current_scale = max(abs(y) for dev in rows for _, _, y in dev) or 1.0
    ys = [[y / current_scale for _, _, y in dev] for dev in rows]
    if any(y and abs(n) < MIN_SQUAREABLE_NORMALIZED
           for dev, scaled in zip(rows, ys, strict=True)
           for (_, _, y), n in zip(dev, scaled, strict=True)):
        return None
    all_voltages = [v for dev in rows for v, _, _ in dev]
    support = min(all_voltages), max(all_voltages)
    best = None
    for v0, vf in candidates:
        raw = [[_shape(v, vf) for _, v, _ in dev] for dev in rows]
        if any(x is None for dev in raw for x in dev):
            continue
        shape_scale = max(abs(x) for dev in raw for x in dev)
        if not shape_scale:
            continue
        shapes = [[x / shape_scale for x in dev] for dev in raw]
        if any(x and abs(n) < MIN_SQUAREABLE_NORMALIZED
               for dev, scaled in zip(raw, shapes, strict=True)
               for x, n in zip(dev, scaled, strict=True)):
            continue
        def macro(fn):
            return math.fsum(
                math.fsum(fn(x, y) for x, y in zip(xs, yy, strict=True)) / len(xs)
                for xs, yy in zip(shapes, ys, strict=True)
            ) / len(rows)
        ss = macro(lambda x, _: x*x)
        a_scaled = max(0.0, macro(lambda x, y: x*y) / ss)
        score = macro(lambda x, y: (a_scaled*x-y)**2)
        if best is None or score < best["loss"]:
            best = dict(v0=v0, v0_float=vf, a=a_scaled, loss=score,
                        current_scale=current_scale, shape_scale=shape_scale,
                        support=support)
    return best


def predict(plan, train, queries):
    _fields(plan, "grid v0_volts min_devices")
    grid = []
    for row in _list(plan["grid"], 1, MAX_GRID):
        _fields(row, "branch voltage")
        grid.append((_id(row["branch"]), *_number(row["voltage"])))
    if len({(b, v) for b, v, _ in grid}) != len(grid):
        raise ValueError("duplicate branch/voltage grid coordinate")
    by_branch = defaultdict(list)
    for index, (b, v, vf) in enumerate(grid):
        by_branch[b].append((index, v, vf))
    values = [_number(x) for x in _list(plan["v0_volts"], 1, MAX_CANDIDATES)]
    if any(x <= 0 for x, _ in values) or len({f for _, f in values}) != len(values):
        raise ValueError("require positive distinct signed-sinh candidate voltages")
    minimum = plan["min_devices"]
    if type(minimum) is not int or not 2 <= minimum <= MAX_DEVICES:
        raise ValueError("require at least two training devices per model")
    train = _rows(train, len(grid), True)
    query = _rows(queries, len(grid), False)
    if {r[0] for r in train} & {r[0] for r in query}:
        raise ValueError("training/query canonical device overlap")
    if len(train)*len(grid)*len(values) > MAX_SCORES:
        raise ValueError("signed-sinh training budget exceeded")

    groups = defaultdict(list)
    for _, stratum, observed in train:
        for branch, coords in by_branch.items():
            row = [(v, vf, observed[i]) for i, v, vf in coords if observed[i] is not None]
            if row:
                groups[(stratum, branch)].append(row)
    fits, details = {}, []
    for key, rows in sorted(groups.items()):
        fit = _fit(rows, values) if len(rows) >= minimum else None
        fits[key] = fit
        details.append(dict(stratum=key[0], branch=key[1], devices=len(rows),
                            status=("TRAINED" if fit else "INSUFFICIENT_TRAINING_SUPPORT" if len(rows) < minimum
                                    else "NO_REPRESENTABLE_TRAINING_SHAPE"),
                            v0_volts=str(fit["v0"]) if fit else None,
                            amplitude_normalized=fit["a"] if fit else None,
                            shape_scale=fit["shape_scale"] if fit else None,
                            current_scale_amperes=fit["current_scale"] if fit else None,
                            normalized_train_macro_mse=fit["loss"] if fit else None,
                            observed_voltage_support_volts=[str(x) for x in fit["support"]]
                            if fit else None))
    curves = []
    for device, stratum, _ in query:
        curve, masks = [], []
        for branch, exact, voltage in grid:
            fit = fits.get((stratum, branch))
            pred = None
            if fit is None:
                reason = "NO_TRAINING_MODEL"
            elif not fit["support"][0] <= exact <= fit["support"][1]:
                reason = "OUTSIDE_TRAINING_VOLTAGE_SUPPORT"
            else:
                x = _shape(voltage, fit["v0_float"])
                if x is None:
                    reason = "UNREPRESENTABLE_PREDICTION"
                else:
                    normalized = fit["a"] * (x / fit["shape_scale"])
                    y = normalized * fit["current_scale"]
                    if not math.isfinite(y) or (normalized and not y):
                        reason = "UNREPRESENTABLE_PREDICTION"
                    else:
                        pred = str(y)
                        reason = "PREDICTED"
            curve.append(pred)
            masks.append(reason)
        curves.append(dict(device_id=device, stratum=stratum, curve=curve, status=masks))
    return dict(scope="STATIC_BRANCH_SIGNED_SINH_TRAINING_ONLY", units={"voltage": "V", "current": "A"},
                grid=[dict(branch=b, voltage=str(v)) for b, v, _ in grid],
                models=details, curves=curves)


def _read(path, pin):
    if not PIN.fullmatch(pin):
        raise ValueError("expected a lowercase SHA-256")
    data = read_bounded(Path(path))
    if sha256(data).hexdigest() != pin:
        raise ValueError("signed-sinh input pin mismatch")
    return json.loads(data.decode("utf-8"), parse_float=Decimal, object_pairs_hook=unique_fields)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "train", "query"):
        parser.add_argument("--"+name, required=True)
        parser.add_argument("--"+name+"-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = predict(*(_read(getattr(args, name), getattr(args, name+"_sha256"))
                           for name in ("plan", "train", "query")))
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"signed-sinh baseline rejected: {exc}\n")


if __name__ == "__main__":
    main()
