#!/usr/bin/env python3
"""Export a portable masked Ridge model and predict without training data.

Export projects only the ordered features, branch grid, and exact weights from
the previously fitted report. It deliberately drops any previous query rows,
fit counts, and input receipts. The artifact holds no split roster: the caller
must audit group independence upstream if running a benchmark. Prediction CLI
receipts fit the downstream pinned byte limit, or are not emitted. For large
outputs, freeze smaller query shards before prediction. Nonzero terms consume
the dot-product budget; all coordinates, including masked ones, consume the
separate output-cell budget.
"""
import argparse
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_trace_split_digests import MAX_BYTES, read_bounded
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_trace_split_digests import MAX_BYTES, read_bounded
    from audit_paired_current_dwell import unique_fields

FORMAT = "MASKED_RIDGE_BRANCH_WEIGHTS_V1"
SOURCE = "COORDINATEWISE_MASKED_RIDGE_BASELINE_NO_CURVE_SMOOTHNESS"
FIELDS = {"format", "features", "grid", "weights"}
SOURCE_FIELDS = {"scope", "features", "grid", "alpha", "min_devices", "models", "curves"}
PINS = {"plan_sha256", "train_sha256", "queries_sha256"}
# Preserve the maximum coordinate count admitted by the former dense
# budget with a single declared feature. Downstream cohorts have their
# own stricter cap, independent of this standalone producer.
MAX_PREDICTION_CELLS = 1_250_000
MAX_PREDICTION_WORK = 1_250_000
PIN = re.compile(r"[0-9a-f]{64}")
IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
COEF = re.compile(r"-?[0-9]{1,617}(?:/[1-9][0-9]{0,616})?")
QUERY_RATIONAL = re.compile(r"-?[0-9]{1,40}(?:/[1-9][0-9]{0,39})?")
QUERY_EXPANDED_INTEGER = re.compile(r"-?[1-9][0-9]{40,71}")
QUERY_DECIMAL = re.compile(r"-?[0-9]{1,18}(?:\.[0-9]{1,18})?(?:[eE][+-]?[0-9]{1,2})?")


def fields(obj, keys):
    if type(obj) is not dict or obj.keys() != keys:
        raise ValueError("unexpected fields in Ridge report, artifact, or query")


def items(obj, minimum, maximum):
    if type(obj) is not list or not minimum <= len(obj) <= maximum:
        raise ValueError("invalid bounded array")
    return obj


def match(s, pattern):
    return type(s) is str and pattern.fullmatch(s) is not None


def exact(q):
    if max(q.numerator.bit_length(), q.denominator.bit_length()) > 2048:
        raise ValueError("exact prediction exceeded arithmetic budget")
    return q


def saved_number(v):
    if not match(v, COEF):
        raise ValueError("expected a bounded canonical artifact fraction")
    q = exact(Fraction(v))
    if str(q) != v:
        raise ValueError("noncanonical artifact fraction")
    return q


def query_number(v):
    if match(v, QUERY_RATIONAL):
        return Fraction(v)
    # Decimal inputs with at most 36 mantissa digits and exponent 36
    # can become up to 72 integer digits when emitted as canonical Fraction
    # strings (e.g. a shared-box corner). Accept that lossless spelling only
    # when a bounded Decimal mantissa/exponent could have produced it.
    if match(v, QUERY_EXPANDED_INTEGER) and len(v.lstrip("-").rstrip("0")) <= 36:
        return Fraction(int(v))
    if match(v, QUERY_DECIMAL):
        v = Decimal(v)
    if type(v) is int and abs(v) < 10**40:
        return Fraction(v)
    if type(v) is Decimal and v.is_finite():
        t = v.as_tuple()
        if len(t.digits) <= 36 and abs(t.exponent) <= 36:
            return Fraction(v)
    raise ValueError("expected a bounded exact query number")


def read_artifact(artifact):
    fields(artifact, FIELDS)
    if artifact["format"] != FORMAT:
        raise ValueError("unsupported portable Ridge format")
    names, scales = [], []
    for f in items(artifact["features"], 1, 12):
        fields(f, {"name", "scale"})
        if not match(f["name"], IDENT):
            raise ValueError("invalid feature name")
        names.append(f["name"])
        scales.append(saved_number(f["scale"]))
    if len(names) != len(set(names)) or any(s <= 0 for s in scales):
        raise ValueError("duplicate feature or nonpositive scale")

    coordinates = set()
    for g in items(artifact["grid"], 1, 512):
        fields(g, {"branch", "voltage"})
        if not match(g["branch"], IDENT):
            raise ValueError("invalid branch name")
        key = g["branch"], saved_number(g["voltage"])
        if key in coordinates:
            raise ValueError("duplicate branch/voltage coordinate")
        coordinates.add(key)

    models = []
    for model in items(artifact["weights"], len(coordinates), len(coordinates)):
        if model is None:
            models.append(None)
        else:
            fields(model, {"intercept", "coefficients"})
            models.append((saved_number(model["intercept"]),
                           tuple(map(saved_number, items(model["coefficients"], len(names), len(names))))))
    return names, scales, models


def export(report):
    if type(report) is not dict or report.keys() not in (SOURCE_FIELDS, SOURCE_FIELDS | PINS):
        raise ValueError("expected a fitted Ridge report")
    if report["scope"] != SOURCE or saved_number(report["alpha"]) <= 0:
        raise ValueError("invalid Ridge report scope or alpha")
    if any(k in report and not match(report[k], PIN) for k in PINS):
        raise ValueError("invalid training receipt digest")
    minimum = report["min_devices"]
    if type(minimum) is not int or not 2 <= minimum <= 2048:
        raise ValueError("invalid reported minimum support")
    weights = []
    for model in items(report["models"], 1, 512):
        fields(model, {"intercept", "coefficients", "observed_devices"})
        n = model["observed_devices"]
        if type(n) is not int or not 0 <= n <= 2048:
            raise ValueError("invalid observed device support")
        i, b = model["intercept"], model["coefficients"]
        if n < minimum:
            if i is not None or b is not None:
                raise ValueError("unsupported coordinate cannot have weights")
            weights.append(None)
        else:
            weights.append({"intercept": i, "coefficients": b[:] if type(b) is list else b})
    f = items(report["features"], 1, 12)
    g = items(report["grid"], 1, 512)
    candidate = {"format": FORMAT, "features": f, "grid": g, "weights": weights}
    read_artifact(candidate)
    if len(json.dumps(candidate, separators=(",", ":")).encode("utf-8")) + 1 > MAX_BYTES:
        raise ValueError("portable artifact would exceed input byte limit")
    return {**candidate, "features": [dict(x) for x in f], "grid": [dict(x) for x in g]}


def compact_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def predict_saved(artifact, queries, *, receipt_pins=None):
    names, scales, models = read_artifact(artifact)
    fields(queries, {"features", "rows"})
    if queries["features"] != names:
        raise ValueError("query feature order or identity does not match artifact")
    data = items(queries["rows"], 1, 2048)
    if len(data) * len(models) > MAX_PREDICTION_CELLS:
        raise ValueError("prediction coordinate limit exceeded; use smaller query shards")
    sparse_models = [
        None if model is None else
        (model[0], tuple((j, coefficient) for j, coefficient in enumerate(model[1]) if coefficient))
        for model in models
    ]
    terms_per_row = sum(len(model[1]) for model in sparse_models if model is not None)
    if len(data) * terms_per_row > MAX_PREDICTION_WORK:
        raise ValueError("prediction work limit exceeded")
    used_features = sorted({j for model in sparse_models if model is not None for j, _ in model[1]})
    result = {"scope": "PORTABLE_MASKED_RIDGE_PREDICTION_NO_REFIT",
              "grid": [dict(x) for x in artifact["grid"]], "curves": []}
    bytes_used = 0
    if receipt_pins is not None:
        fields(receipt_pins, {"artifact_sha256", "queries_sha256"})
        if not all(match(value, PIN) for value in receipt_pins.values()):
            raise ValueError("invalid prediction receipt digest")
        result.update(receipt_pins)
        # Base envelope includes an empty array; inserting whole row tokens
        # adds exactly each encoded row and commas, regardless of sort order.
        bytes_used = len(compact_json(result)) + 1  # terminal newline
    curves = {}
    for row in data:
        fields(row, {"device_id", "x"})
        k = row["device_id"]
        if not match(k, IDENT) or k in curves:
            raise ValueError("invalid or duplicate query ID")
        raw_xs = tuple(map(query_number, items(row["x"], len(names), len(names))))
        xs = {j: raw_xs[j] / scales[j] for j in used_features}
        ys = []
        for model in sparse_models:
            if model is None:
                ys.append(None)
                continue
            intercept, weights = model
            total = Fraction(0)
            # A skipped zero cannot change a previously checked partial sum.
            # Keep every nonzero term in its original order.
            for j, w in weights:
                total = exact(total + xs[j] * w)
            ys.append(str(exact(intercept + total)))
        rendered = {"device_id": k, "curve": ys}
        if receipt_pins is not None:
            bytes_used += len(compact_json(rendered)) + bool(curves)
            if bytes_used > MAX_BYTES:
                raise ValueError(
                    "prediction receipt exceeds downstream pinned byte limit; "
                    "use independently frozen smaller query shards"
                )
        curves[k] = rendered
    result["curves"] = [curves[k] for k in sorted(curves)]
    return result


def pinned(path, digest):
    raw = read_bounded(path)
    if not match(digest, PIN) or sha256(raw).hexdigest() != digest:
        raise ValueError("external SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"), parse_float=Decimal, object_pairs_hook=unique_fields)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    ex = modes.add_parser("export")
    inf = modes.add_parser("predict")
    for parser, names in ((ex, ("report",)), (inf, ("artifact", "queries"))):
        for name in names:
            parser.add_argument(name, type=Path)
            parser.add_argument(f"--expected-{name}-sha256", required=True)
    a = p.parse_args(argv)
    try:
        if a.mode == "export":
            result = export(pinned(a.report, a.expected_report_sha256))
        else:
            result = predict_saved(
                pinned(a.artifact, a.expected_artifact_sha256),
                pinned(a.queries, a.expected_queries_sha256),
                receipt_pins={"artifact_sha256": a.expected_artifact_sha256,
                              "queries_sha256": a.expected_queries_sha256},
            )
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        p.exit(2, f"portable masked Ridge unavailable: {exc}\n")
    sys.stdout.buffer.write(compact_json(result).encode("ascii") + b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
