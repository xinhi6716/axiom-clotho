"""Fit and infer an asinh-space correction with portable native Ridge.

Residual targets must have been constructed from training-only out-of-fold
backbone forecasts by the caller. This layer validates device separation, not
that upstream ancestry, nor that the correction is supported or beneficial.
"""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .build_predictive_iv_folds import MAX_DEVICES, MAX_FEATURES, _canonical, _finite
    from .iv_preread_voltage_basis import columns, encode_row
    from .prepare_branch_curve_grid import array, shape, unique_fields
    from .run_iv_native_fold import MAX_CELLS, MAX_ROWS, _bounded_bytes, _invoke, _num, _write_csv
else:
    from build_predictive_iv_folds import MAX_DEVICES, MAX_FEATURES, _canonical, _finite
    from iv_preread_voltage_basis import columns, encode_row
    from prepare_branch_curve_grid import array, shape, unique_fields
    from run_iv_native_fold import MAX_CELLS, MAX_ROWS, _bounded_bytes, _invoke, _num, _write_csv

TARGET = "residual_asinh"
DEGREE = 3
ROW_KEYS = ("device_id", "branch_id", "voltage_v")
PORTABLE = ("--ridge-inference", "true")


def _feature_roster(roster):
    features = {}
    width = None
    for row in array(roster, MAX_DEVICES, 2):
        shape(row, ("device_id", "process_id", "features"))
        d, p, x = row["device_id"], row["process_id"], row["features"]
        if not _canonical(d) or not _canonical(p) or d in features:
            raise ValueError("invalid or repeated preread device/process identity")
        array(x, MAX_FEATURES)
        if (width is not None and len(x) != width) or not all(_finite(v) for v in x):
            raise ValueError("invalid or inconsistent preread features")
        width = len(x)
        features[d] = x
    return features, width


def _prepare_rows(rows, features, branches, scale, width, fit):
    array(rows, MAX_ROWS)
    if len(rows) * width > MAX_CELLS:
        raise ValueError("residual rows exceed native cell budget")
    seen, encoded, keys = set(), [], []
    for row in rows:
        shape(row, (*ROW_KEYS, TARGET) if fit else ROW_KEYS)
        d, b, v = row["device_id"], row["branch_id"], _num(row["voltage_v"])
        if not _canonical(d) or d not in features:
            raise ValueError("residual row refers to an unknown device")
        x = encode_row(v, b, features[d], scale, DEGREE, branches)
        key = (d, b, v)
        if key in seen:
            raise ValueError("repeated residual voltage knot")
        seen.add(key)
        keys.append(key)
        encoded.append([*x, _num(row[TARGET])] if fit else x)
    return keys, encoded


def _decode(data, count):
    rd = csv.reader(io.StringIO(data.decode("ascii"), newline=""), strict=True)
    if next(rd, None) != ["row_index", "prediction"]:
        raise ValueError("unexpected native residual output format")
    predictions = []
    for i in range(count):
        row = next(rd, ())
        if len(row) != 2 or row[0] != str(i) or len(row[1]) > 60:
            raise ValueError("native residual output has wrong ordinal or length")
        predictions.append(_num(float(row[1])))
    if next(rd, None) is not None:
        raise ValueError("native residual output has extra rows")
    return predictions


def predict_residual(binary, fit_rows, query_rows, *, roster, branches, voltage_scale_v, ridge_alpha):
    """Return predictions in input query order with a hash of the fitted-only artifact."""
    scale, alpha = _num(voltage_scale_v), _num(ridge_alpha)
    if scale <= 0 or not 0 < alpha <= 1e6:
        raise ValueError("positive voltage scale and bounded alpha required")
    features, n = _feature_roster(roster)
    names = columns(n, DEGREE, branches)
    keys_fit, x_fit = _prepare_rows(fit_rows, features, branches, scale, len(names), True)
    keys_query, x_query = _prepare_rows(query_rows, features, branches, scale, len(names), False)
    if {key[0] for key in keys_fit} & {key[0] for key in keys_query}:
        raise ValueError("residual fitting and query devices overlap")
    if {key[1] for key in keys_query} - {key[1] for key in keys_fit}:
        raise ValueError("queried residual branch has no training rows")
    binary = Path(binary).resolve()
    with TemporaryDirectory(prefix="clotho-residual-") as directory:
        w = Path(directory)
        tr, q, a, out = (w / name for name in ("fit.csv", "query.csv", "artifact.json", "result.csv"))
        _write_csv(tr, [*names, TARGET], x_fit)
        _invoke(binary, ["fit", "--csv", str(tr), "--target", TARGET, "--features",
                         ",".join(names), "--model", "ridge", "--alpha", str(alpha),
                         "--out", str(a), *PORTABLE])
        raw = _bounded_bytes(a, 64 * 1024)
        model = json.loads(raw, object_pairs_hook=unique_fields)
        shape(model, ("schema_version", "features", "target", "model", "state"))
        if (model["schema_version"] != "clotho.ridge_inference.v1" or model["features"] != names
                or model["target"] != TARGET or model["model"] != "ridge"):
            raise ValueError("unexpected fitted native residual artifact metadata")
        shape(model["state"], ("feature_scalers", "coefficients", "intercept", "target_scaler"))
        # Inference gets only the fitted artifact and the outcome-free numeric CSV.
        tr.unlink()
        _write_csv(q, names, x_query)
        _invoke(binary, ["predict", "--artifact", str(a), "--csv", str(q), "--out", str(out),
                         *PORTABLE])
        vals = _decode(_bounded_bytes(out, 2_000_000), len(keys_query))
    return {"rows": [dict(zip((*ROW_KEYS, TARGET), (*key, y), strict=True))
                     for key, y in zip(keys_query, vals, strict=True)],
            "fitted_model_sha256": sha256(raw).hexdigest(), "fitted_model_bytes": len(raw)}
