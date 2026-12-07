#!/usr/bin/env python3
"""Forecast signed I–V from saved fitted state and label-free preread features.

This is an inference-only command. It takes neither training rows nor
measurement labels. The saved support certificate is a conservative subset of
the training-time gate; a new query can fall back to the physical backbone
even when the original live-model gate would have permitted a correction.
Neither eligibility nor an error-coordinate cap guarantees predictive gain.
"""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

if __package__:
    from .build_predictive_iv_folds import MAX_DEVICES, _canonical
    from .compose_iv_physics_residual import KEYS, PLAN_FIELDS, _num, compose
    from .prepare_portable_ridge_queries import write_new_output
else:
    from build_predictive_iv_folds import MAX_DEVICES, _canonical
    from compose_iv_physics_residual import KEYS, PLAN_FIELDS, _num, compose
    from prepare_portable_ridge_queries import write_new_output


_SCHEMA = "clotho.iv_portable_hybrid_forecast.v1"
_PIN = re.compile(r"[0-9a-f]{64}")
_MAX_BUNDLE = 4_000_000
_MAX_QUERY = 2_000_000
_MAX_FORECAST = 24_000
_MAX_FEATURE_VALUES = 120_000
_MAX_OUTPUT = 10_000_000


def _components():
    if __package__:
        from .iv_portable_hybrid_bundle import load_bundle, validate_bundle
        from .iv_portable_native_residual import infer_native
        from .iv_portable_sinh_backbone import forecast_backbone
        from .iv_portable_support_certificate import query_certificate
    else:
        from iv_portable_hybrid_bundle import load_bundle, validate_bundle
        from iv_portable_native_residual import infer_native
        from iv_portable_sinh_backbone import forecast_backbone
        from iv_portable_support_certificate import query_certificate
    return load_bundle, validate_bundle, forecast_backbone, query_certificate, infer_native


def _table(doc, feature_count, knots):
    if type(doc) is not dict or doc.keys() != {"rows"}:
        raise ValueError("expected a label-free query rows object")
    rows = doc["rows"]
    if (type(rows) is not list or not 1 <= len(rows) <= MAX_DEVICES
            or len(rows) * knots > _MAX_FORECAST
            or len(rows) * feature_count > _MAX_FEATURE_VALUES):
        raise ValueError("hybrid query exceeds its forecast work budget")
    roster = {}
    for row in rows:
        if type(row) is not dict or row.keys() != {"device_id", "features"}:
            raise ValueError("unexpected hybrid query fields; no labels or process IDs accepted")
        device, features = row["device_id"], row["features"]
        if not _canonical(device) or device in roster:
            raise ValueError("invalid or repeated forecast device ID")
        if type(features) is not list or len(features) != feature_count:
            raise ValueError("query feature width differs from the fitted bundle")
        roster[device] = [_num(x) for x in features]
    return roster


def _voltage(value):
    if type(value) is str:
        return _num(float(Fraction(value)))
    return _num(value)


def _keys(row):
    d, b, v = (row[k] for k in ("device_id", "branch_id", "voltage_v"))
    return d, b, _num(v)


def _lookup(rows, expected, payload, what):
    if type(rows) is not list or len(rows) != len(expected):
        raise ValueError(f"{what} returned a different forecast roster")
    indexed = {}
    for row in rows:
        if type(row) is not dict or row.keys() != KEYS | payload:
            raise ValueError(f"unexpected {what} forecast fields")
        key = _keys(row)
        if key not in expected or key in indexed:
            raise ValueError(f"{what} returned an unknown or repeated forecast knot")
        indexed[key] = row
    return indexed


def _physics_rows(physics, grid, order):
    projected = [(g["branch"], _voltage(g["voltage"])) for g in physics["grid"]]
    if projected != grid:
        raise ValueError("backbone forecast grid differs from bundle")
    curves = physics["curves"]
    if type(curves) is not list or len(curves) != len(order):
        raise ValueError("backbone returned an incomplete device roster")
    by_device = {}
    for c in curves:
        d = c["device_id"]
        if d not in order or d in by_device:
            raise ValueError("backbone returned an unknown or repeated device")
        values = c["curve"]
        statuses = c["status"]
        if type(values) is not list or type(statuses) is not list or len(values) != len(grid) or len(statuses) != len(grid):
            raise ValueError("backbone returned an incomplete curve")
        if any(type(s) is not str or not s or len(s) > 120 for s in statuses):
            raise ValueError("backbone returned an invalid status")
        by_device[d] = (values, statuses)
    return [dict(device_id=d, branch_id=b, voltage_v=v, current_a=y, status=s)
            for d in order
            for (b, v), y, s in zip(grid, *by_device[d], strict=True)]


def predict_hybrid(binary, bundle, queries):
    """Return flat baseline and corrected forecasts on the saved scan grid.

    The native binary is required only when non-null backbone knots are
    certified and the saved numerical correction is enabled.
    """
    _, validate_bundle, forecast_backbone, query_certificate, infer_native = _components()
    validate_bundle(bundle)
    backbone = bundle["backbone"]
    grid = [(g["branch"], _voltage(g["voltage"])) for g in backbone["grid"]]
    order = _table(queries, backbone["feature_count"], len(grid))
    query_doc = {"rows": [{"device_id": d, "features": features}
                          for d, features in order.items()]}
    baseline = _physics_rows(forecast_backbone(backbone, query_doc), grid, order)
    coordinates = [{k: row[k] for k in KEYS} for row in baseline]
    observed_keys = {_keys(row) for row in coordinates}
    gate_rows = [dict(row, features=order[row["device_id"]]) for row in coordinates]
    cert = _lookup(query_certificate(bundle["certificate"], gate_rows),
                   observed_keys, {"eligible", "reason"}, "certificate")
    if any(type(r["eligible"]) is not bool or type(r["reason"]) is not str or
           not r["reason"] or len(r["reason"]) > 120 for r in cert.values()):
        raise ValueError("certificate returned invalid eligibility or reason")

    policy = {k: bundle[k] for k in PLAN_FIELDS}
    permitted = [row for row, base in zip(coordinates, baseline, strict=True)
                 if policy["shrinkage"] and policy["cap_asinh"] and
                 cert[_keys(row)]["eligible"] and base["current_a"] is not None]
    native = {}
    if permitted:
        if binary is None:
            raise ValueError("a native Clotho binary is required for certified correction")
        permitted_devices = {row["device_id"] for row in permitted}
        # This is query-only, and the fitted numeric native runner does not
        # encode device or process IDs as physical features.
        roster = [dict(device_id=d, process_id="forecast-query", features=x)
                  for d, x in order.items() if d in permitted_devices]
        branches = list(dict.fromkeys(b for b, _ in grid))
        native = _lookup(infer_native(binary, bundle["residual"], permitted,
                                      roster=roster, branches=branches,
                                      voltage_scale_v=bundle["voltage_scale_v"]),
                         {_keys(row) for row in permitted}, {"residual_asinh"}, "native")
        for row in native.values():
            _num(row["residual_asinh"])
    residual_rows = [dict(row, residual_asinh=native.get(_keys(row), {}).get("residual_asinh"))
                     for row in coordinates]
    eligible = [dict(row, eligible=cert[_keys(row)]["eligible"]) for row in coordinates]
    # Keep the existing composer's bounded numerical and exact rollback rules.
    rows = compose(policy, [{k: row[k] for k in KEYS | {"current_a"}} for row in baseline],
                   residual_rows, eligible)
    for row in rows:
        receipt = cert[_keys(row)]
        row.update(gate_eligible=receipt["eligible"], gate_reason=receipt["reason"])
    return {"schema_version": _SCHEMA, "baseline": baseline, "rows": rows}


def _pinned_bytes(path, digest, limit):
    if not _PIN.fullmatch(digest):
        raise ValueError("expected a lowercase SHA-256 pin")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if not 0 < len(raw) <= limit or sha256(raw).hexdigest() != digest:
        raise ValueError("invalid file size or SHA-256 pin mismatch")
    return raw


def _no_duplicates(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate query JSON field")
    return result


def _bad_constant(value):
    raise ValueError(f"unexpected nonfinite JSON constant: {value}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path)
    p.add_argument("--out", type=Path, required=True)
    for name in ("bundle", "query"):
        p.add_argument("--" + name, type=Path, required=True)
        p.add_argument("--" + name + "-sha256", required=True)
    a = p.parse_args(argv)
    try:
        load_bundle, *_ = _components()
        bundle = load_bundle(_pinned_bytes(a.bundle, a.bundle_sha256, _MAX_BUNDLE))
        queries = json.loads(_pinned_bytes(a.query, a.query_sha256, _MAX_QUERY),
                             object_pairs_hook=_no_duplicates, parse_constant=_bad_constant)
        result = predict_hybrid(a.binary, bundle, queries)
        result.update(bundle_sha256=a.bundle_sha256, query_sha256=a.query_sha256)
        out = (json.dumps(result, sort_keys=True, ensure_ascii=True, allow_nan=False,
                          separators=(",", ":")) + "\n").encode("ascii")
        if len(out) > _MAX_OUTPUT:
            raise ValueError("portable forecast exceeds output budget")
        write_new_output(a.out, out)
    except (ValueError, OSError, ArithmeticError, RecursionError, subprocess.SubprocessError) as e:
        p.exit(2, f"portable hybrid forecast rejected: {e}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
