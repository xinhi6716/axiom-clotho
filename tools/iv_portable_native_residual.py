"""Fit signed I–V residual Ridge once, then infer using a fitted summary alone.

The branch order, preread feature order and voltage scale are external parts
of the fitted design and must match the export plan. Column names alone do
not encode branch identities or the scale. The caller must enforce support
and training/held ancestry. Fitted coefficients/scalers may still reveal
information about the training set; this is not an anonymization mechanism.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .fit_iv_native_residual import (
        DEGREE, PORTABLE, ROW_KEYS, TARGET, MAX_DEVICES, MAX_FEATURES,
        _bounded_bytes, _canonical, _decode, _feature_roster, _finite,
        _invoke, _num, _prepare_rows, _write_csv, array, columns, shape, unique_fields,
    )
else:
    from fit_iv_native_residual import (
        DEGREE, PORTABLE, ROW_KEYS, TARGET, MAX_DEVICES, MAX_FEATURES,
        _bounded_bytes, _canonical, _decode, _feature_roster, _finite,
        _invoke, _num, _prepare_rows, _write_csv, array, columns, shape, unique_fields,
    )


SCHEMA = "clotho.ridge_inference.v1"
MAX_ARTIFACT_BYTES = 64 * 1024
STATE_FIELDS = ("feature_scalers", "coefficients", "intercept", "target_scaler")
FEATURE_SCALER_FIELDS = ("origin", "magnitude", "mean_delta", "deviation")
TARGET_SCALER_FIELDS = ("origin", "magnitude", "deviation")


def _valid_scaler(scaler, fields):
    shape(scaler, fields)
    if (not all(_finite(scaler[k]) for k in fields) or scaler["magnitude"] <= 0.0
            or scaler["deviation"] <= 0.0):
        raise ValueError("invalid fitted native scaler")


def validate_native(state, feature_count, branches):
    """Validate the exact known native summary schema and encoded width."""
    names = columns(feature_count, DEGREE, branches)
    shape(state, ("schema_version", "features", "target", "model", "state"))
    if (state["schema_version"] != SCHEMA or state["features"] != names
            or state["target"] != TARGET or state["model"] != "ridge"):
        raise ValueError("unexpected fitted native residual metadata")
    fitted = state["state"]
    shape(fitted, STATE_FIELDS)
    weights = array(fitted["coefficients"], len(names), len(names))
    if not _finite(fitted["intercept"]) or not all(_finite(x) for x in weights):
        raise ValueError("non-finite fitted native coefficient or intercept")
    for scaler in array(fitted["feature_scalers"], len(names), len(names)):
        _valid_scaler(scaler, FEATURE_SCALER_FIELDS)
    _valid_scaler(fitted["target_scaler"], TARGET_SCALER_FIELDS)


def _query_features(roster):
    features, width = {}, None
    for row in array(roster, MAX_DEVICES):
        if type(row) is dict and "process_id" in row:
            shape(row, ("device_id", "process_id", "features"))
            if not _canonical(row["process_id"]):
                raise ValueError("invalid query process identity")
        else:
            shape(row, ("device_id", "features"))
        d, x = row["device_id"], row["features"]
        if not _canonical(d) or d in features:
            raise ValueError("invalid or repeated query device identity")
        array(x, MAX_FEATURES)
        if (width is not None and len(x) != width) or not all(_finite(v) for v in x):
            raise ValueError("invalid or inconsistent query feature vectors")
        width = len(x)
        features[d] = x
    return features, width


def fit_native(binary, fit_rows, *, roster, branches, voltage_scale_v, ridge_alpha):
    """Return the strict, decoded fitted-only native Ridge artifact."""
    scale, alpha = _num(voltage_scale_v), _num(ridge_alpha)
    if scale <= 0.0 or not 0.0 < alpha <= 1e6:
        raise ValueError("positive voltage scale and bounded alpha required")
    features, n = _feature_roster(roster)
    names = columns(n, DEGREE, branches)
    _, encoded = _prepare_rows(fit_rows, features, branches, scale, len(names), True)
    with TemporaryDirectory(prefix="clotho-residual-train-") as directory:
        train, artifact = (Path(directory) / name for name in ("fit.csv", "artifact.json"))
        _write_csv(train, [*names, TARGET], encoded)
        _invoke(Path(binary).resolve(), ["fit", "--csv", str(train), "--target", TARGET,
                "--features", ",".join(names), "--model", "ridge", "--alpha", str(alpha),
                "--out", str(artifact), *PORTABLE])
        state = json.loads(_bounded_bytes(artifact, MAX_ARTIFACT_BYTES),
                           object_pairs_hook=unique_fields)
    validate_native(state, n, branches)
    return state


def infer_native(binary, state, query_rows, *, roster, branches, voltage_scale_v):
    """Infer on the held preread roster with no fit command or training inputs."""
    scale = _num(voltage_scale_v)
    if scale <= 0.0:
        raise ValueError("positive voltage scale required")
    features, n = _query_features(roster)
    validate_native(state, n, branches)
    names = columns(n, DEGREE, branches)
    keys, encoded = _prepare_rows(query_rows, features, branches, scale, len(names), False)
    raw = json.dumps(state, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
    if len(raw) > MAX_ARTIFACT_BYTES:
        raise ValueError("fitted native residual summary exceeds byte budget")
    with TemporaryDirectory(prefix="clotho-residual-infer-") as directory:
        query, artifact, output = (Path(directory) / name for name in
                                   ("query.csv", "artifact.json", "result.csv"))
        _write_csv(query, names, encoded)
        artifact.write_bytes(raw)
        _invoke(Path(binary).resolve(), ["predict", "--artifact", str(artifact), "--csv",
                str(query), "--out", str(output), *PORTABLE])
        predictions = _decode(_bounded_bytes(output, 2_000_000), len(keys))
    return [dict(zip((*ROW_KEYS, TARGET), (*key, prediction), strict=True))
            for key, prediction in zip(keys, predictions, strict=True)]
