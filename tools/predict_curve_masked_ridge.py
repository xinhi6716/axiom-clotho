#!/usr/bin/env python3
"""Fit a deterministic masked Ridge baseline on a fixed branch/voltage grid.

Each coordinate uses complete responses for that coordinate only. The exact
mean squared loss plus alpha times squared standardized slopes has a separate
unpenalized intercept. The input feature divisors come from the pinned plan,
not query features or targets. Samples are one row per canonical device; this
tool checks IDs but does not establish physical lineage or curve smoothness.
It may extrapolate in process-feature space. Input/output rational strings
allow values from an exact linear grid alignment to survive without rounding.
"""
import argparse
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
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
RATIONAL = re.compile(r"-?[0-9]{1,40}(?:/[1-9][0-9]{0,39})?")
DECIMAL = re.compile(r"-?[0-9]{1,18}(?:\.[0-9]{1,18})?(?:[eE][+-]?[0-9]{1,2})?")
MAX_OPERATIONS = 1_250_000
MAX_BITS = 2048


def _fields(obj, expected):
    if type(obj) is not dict or obj.keys() != expected:
        raise ValueError("unexpected masked curve fields")


def _items(items, lower, upper):
    if type(items) is not list or not lower <= len(items) <= upper:
        raise ValueError("invalid masked curve array size")
    return items


def _id(value):
    if type(value) is not str or not ID.fullmatch(value):
        raise ValueError("expected a bounded exact identifier")
    return value


def _budget(value):
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_BITS:
        raise ValueError("exact masked Ridge arithmetic budget exceeded")
    return value


def _sum(vals):
    total = Fraction()
    for v in vals:
        total = _budget(total + v)
    return total


def _num(value):
    if type(value) is str and RATIONAL.fullmatch(value):
        return Fraction(value)
    if type(value) is str and DECIMAL.fullmatch(value):
        value = Decimal(value)
    if type(value) is int and abs(value) < 10**40:
        return Fraction(value)
    if type(value) is Decimal and value.is_finite():
        dec = value.as_tuple()
        if len(dec.digits) <= 36 and abs(dec.exponent) <= 36:
            return Fraction(value)
    raise ValueError("expected a bounded exact integer, decimal, or rational")


def _rows(doc, p, m, scales, with_labels):
    _fields(doc, {"rows"})
    out = {}
    for row in _items(doc["rows"], 1, 2048):
        _fields(row, {"device_id", "x", "y"} if with_labels else {"device_id", "x"})
        key = _id(row["device_id"])
        if key in out:
            raise ValueError("duplicate canonical device")
        x = tuple(_num(v) / s for v, s in zip(_items(row["x"], p, p), scales, strict=True))
        y = tuple(None if v is None else _num(v) for v in _items(row["y"], m, m)) if with_labels else ()
        out[key] = (x, y)
    return out


def _solve(gram, rhs):
    # Centering plus strictly positive ridge penalty makes the Gram SPD:
    # all leading pivots are positive, even for exactly collinear features.
    n = len(rhs)
    a = [list(row) + [r] for row, r in zip(gram, rhs, strict=True)]
    for k in range(n):
        pivot = a[k][k]
        if pivot <= 0:
            raise ValueError("nonpositive masked Ridge pivot")
        for i in range(k + 1, n):
            t = _budget(a[i][k] / pivot)
            if not t:
                continue
            for j in range(k + 1, n + 1):
                a[i][j] = _budget(a[i][j] - t * a[k][j])
    beta = [Fraction()] * n
    for i in range(n - 1, -1, -1):
        beta[i] = _budget((a[i][-1] - _sum(a[i][j] * beta[j] for j in range(i + 1, n))) / a[i][i])
    return beta


def _fit(observed, p, alpha):
    n = len(observed)
    xb = [_budget(_sum(x[i] for x, _ in observed) / n) for i in range(p)]
    yb = _budget(_sum(y for _, y in observed) / n)
    rows = [(tuple(_budget(x[i] - xb[i]) for i in range(p)), _budget(y - yb)) for x, y in observed]
    gram = [[_budget(_sum(x[i] * x[j] for x, _ in rows) + (n * alpha if i == j else 0))
             for j in range(p)] for i in range(p)]
    slopes = _solve(gram, [_sum(x[i] * y for x, y in rows) for i in range(p)])
    return _budget(yb - _sum(xb[i] * slopes[i] for i in range(p))), slopes


def predict(plan, train, queries):
    _fields(plan, {"features", "grid", "alpha", "min_devices"})
    cols = []
    for col in _items(plan["features"], 1, 12):
        _fields(col, {"name", "scale"})
        cols.append((_id(col["name"]), _num(col["scale"])))
    if len({k for k, _ in cols}) != len(cols) or any(v <= 0 for _, v in cols):
        raise ValueError("feature names must be unique and scales positive")
    grid = []
    for pair in _items(plan["grid"], 1, 512):
        _fields(pair, {"branch", "voltage"})
        grid.append((_id(pair["branch"]), _num(pair["voltage"])))
    if len(set(grid)) != len(grid):
        raise ValueError("duplicate branch/voltage coordinate")
    alpha, minimum = _num(plan["alpha"]), plan["min_devices"]
    if alpha <= 0 or type(minimum) is not int or not 2 <= minimum <= 2048:
        raise ValueError("require a positive alpha and at least two devices per coordinate")
    p, m = len(cols), len(grid)
    scales = [v for _, v in cols]
    training = _rows(train, p, m, scales, True)
    held = _rows(queries, p, m, scales, False)
    if training.keys() & held.keys():
        raise ValueError("query and training canonical device overlap")
    if m * ((len(training) + p) * p**2 + len(held) * p) > MAX_OPERATIONS:
        raise ValueError("masked Ridge computation budget exceeded")
    models, exact = [], []
    for k in range(m):
        seen = [(x, y[k]) for x, y in training.values() if y[k] is not None]
        model = _fit(seen, p, alpha) if len(seen) >= minimum else None
        intercept, beta = (str(model[0]), list(map(str, model[1]))) if model else (None, None)
        models.append({"intercept": intercept, "coefficients": beta, "observed_devices": len(seen)})
        exact.append(model)
    curves = []
    for key, (x, _) in sorted(held.items()):
        curve = []
        for fit in exact:
            if fit is None:
                curve.append(None)
            else:
                bias, beta = fit
                curve.append(str(_budget(bias + _sum(v * w for v, w in zip(x, beta, strict=True)))))
        curves.append({"device_id": key, "curve": curve})
    return {"scope": "COORDINATEWISE_MASKED_RIDGE_BASELINE_NO_CURVE_SMOOTHNESS",
            "features": [{"name": k, "scale": str(v)} for k, v in cols],
            "grid": [{"branch": k, "voltage": str(v)} for k, v in grid], "alpha": str(alpha),
            "min_devices": minimum, "models": models, "curves": curves}


def _pinned(path, digest):
    if not PIN.fullmatch(digest):
        raise ValueError("expected external lowercase SHA-256")
    raw = read_bounded(path)
    if sha256(raw).hexdigest() != digest:
        raise ValueError("external SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"), parse_float=Decimal, object_pairs_hook=unique_fields)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "train", "queries"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        names = ("plan", "train", "queries")
        pins = {name + "_sha256": getattr(args, "expected_" + name + "_sha256") for name in names}
        report = {**predict(*[_pinned(getattr(args, n), pins[n + "_sha256"]) for n in names]), **pins}
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"masked curve Ridge unavailable: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
