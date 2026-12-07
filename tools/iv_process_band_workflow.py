#!/usr/bin/env python3
"""Fit and deploy a model-bound simultaneous band for a whole I–V group.

The portable point model must have been fitted independently of calibration
and target outcomes, and the signed voltage grid, modulation and independent
process-group protocol fixed before observing calibration labels. This runner
checks structural partition, grid and byte identity, not the provenance of
physical units, the clock, or exchangeability. A finite split-conformal band
targets the simultaneous frozen knots of ONE future exchangeable group,
marginally, not any particular process, an unseen mechanism, or the continuous
path between knots. The predict command has no calibration/raw-label input.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

if __package__:
    from .apply_iv_process_band import apply_process_band
    from .evaluate_iv_process_bands import evaluate
    from .iv_group_band_design import alpha_fraction, role_devices, validate_plan
    from .iv_group_band_scores import calibration_scores
    from .iv_portable_hybrid_bundle import load_bundle
    from .iv_process_conformal_rank import process_radius, validate_radius
    from .predict_iv_portable_hybrid import predict_hybrid
    from .predict_native_ridge_curve_grid import pinned
    from .prepare_branch_curve_grid import shape, unique_fields
    from .prepare_portable_ridge_queries import write_new_output
else:
    from apply_iv_process_band import apply_process_band
    from evaluate_iv_process_bands import evaluate
    from iv_group_band_design import alpha_fraction, role_devices, validate_plan
    from iv_group_band_scores import calibration_scores
    from iv_portable_hybrid_bundle import load_bundle
    from iv_process_conformal_rank import process_radius, validate_radius
    from predict_iv_portable_hybrid import predict_hybrid
    from predict_native_ridge_curve_grid import pinned
    from prepare_branch_curve_grid import shape, unique_fields
    from prepare_portable_ridge_queries import write_new_output

SCHEMA = "clotho.iv_process_band_calibration.v1"
SCOPE = "MARGINAL_SIMULTANEOUS_FOR_ONE_EXCHANGEABLE_FROZEN_PROCESS_GROUP"
PIN = re.compile(r"[a-f0-9]{64}\Z")
ROW = ("device_id", "branch_id", "voltage_v", "current_a")


def digest(raw):
    return sha256(raw).hexdigest()


def _encode(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False,
                       ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")


def _invalid_constant(x):
    raise ValueError("nonfinite JSON value")


def _decode(raw):
    if type(raw) is not bytes or not 0 < len(raw) <= 2_000_000:
        raise ValueError("expected bounded JSON bytes")
    return json.loads(raw, object_pairs_hook=unique_fields, parse_constant=_invalid_constant)


def _inputs(model_bytes, design_bytes):
    plan = validate_plan(_decode(design_bytes))
    if digest(model_bytes) != plan["model_sha256"]:
        raise ValueError("fitted hybrid model is not the frozen design model")
    model = load_bundle(model_bytes)
    design = [(r["branch_id"], Fraction(str(r["voltage_v"]))) for r in plan["grid"]]
    model_grid = [(r["branch"], Fraction(r["voltage"])) for r in model["backbone"]["grid"]]
    if design != model_grid:
        raise ValueError("frozen model and band design have different ordered branch knots")
    return model, plan


def _forecast(binary, model, plan, query_bytes, role):
    q = _decode(query_bytes)
    shape(q, ("rows",))
    expected = role_devices(plan, role)
    if type(q["rows"]) is not list or len(q["rows"]) != len(expected):
        raise ValueError("preread query does not contain the complete role enrollment")
    devices = set()
    for row in q["rows"]:
        shape(row, ("device_id", "features"))
        d = row["device_id"]
        if type(d) is not str or d not in expected or d in devices:
            raise ValueError("query mixes roles or repeats a physical device")
        devices.add(d)
    pred = predict_hybrid(binary, model, q)
    return [{k: row[k] for k in ROW} for row in pred["rows"]]


def _check_capsule(capsule, design_bytes, plan):
    shape(capsule, ("schema_version", "design_sha256", "model_sha256", "calibration_queries_sha256",
                    "calibration_truth_sha256", "calibration_forecast_sha256", "radius"))
    if capsule["schema_version"] != SCHEMA:
        raise ValueError("unknown process calibration capsule")
    for key in ("design_sha256", "model_sha256", "calibration_queries_sha256",
                "calibration_truth_sha256", "calibration_forecast_sha256"):
        if type(capsule[key]) is not str or not PIN.fullmatch(capsule[key]):
            raise ValueError("invalid calibration provenance SHA-256")
    if capsule["design_sha256"] != digest(design_bytes) or capsule["model_sha256"] != plan["model_sha256"]:
        raise ValueError("capsule belongs to a different frozen design or model")
    result = validate_radius(capsule["radius"])
    n = len(set(role_devices(plan, "calibration").values()))
    if result["calibration_groups"] != n or alpha_fraction(result["alpha"]) != alpha_fraction(plan["alpha"]):
        raise ValueError("capsule rank uses a different calibration group count or alpha")
    return result


def calibrate(binary, model_bytes, design_bytes, calibration_query_bytes, calibration_truth_bytes):
    model, plan = _inputs(model_bytes, design_bytes)
    pred = _forecast(binary, model, plan, calibration_query_bytes, "calibration")
    score = calibration_scores(plan, pred, _decode(calibration_truth_bytes))
    result = process_radius(plan["alpha"], score["scores"])
    capsule = {
        "schema_version": SCHEMA, "design_sha256": digest(design_bytes),
        "model_sha256": plan["model_sha256"], "radius": result,
        "calibration_queries_sha256": digest(calibration_query_bytes),
        "calibration_truth_sha256": digest(calibration_truth_bytes),
        "calibration_forecast_sha256": digest(_encode(pred)),
    }
    _check_capsule(capsule, design_bytes, plan)
    # Diagnostics have aggregate counts only and are not required by deployment.
    return capsule, {k: score[k] for k in ("expected_knots", "paired_knots", "complete_groups")}


def predict_bands(binary, model_bytes, design_bytes, capsule_bytes, target_query_bytes):
    model, plan = _inputs(model_bytes, design_bytes)
    radius = _check_capsule(_decode(capsule_bytes), design_bytes, plan)
    pred = _forecast(binary, model, plan, target_query_bytes, "target")
    result = apply_process_band(plan, radius, pred)
    return dict(result, schema_version="clotho.iv_process_band_forecast.v1", scope=SCOPE,
                design_sha256=digest(design_bytes), model_sha256=plan["model_sha256"],
                calibration_sha256=digest(capsule_bytes), target_queries_sha256=digest(target_query_bytes))


def score_frozen_bands(design_bytes, forecast_bytes, target_truth_bytes):
    """Join held labels only in the distinct score step after freezing issuance."""
    plan = validate_plan(_decode(design_bytes))
    report = _decode(forecast_bytes)
    shape(report, ("schema_version", "scope", "groups", "rows", "design_sha256", "model_sha256",
                   "calibration_sha256", "target_queries_sha256"))
    if (report["schema_version"] != "clotho.iv_process_band_forecast.v1" or report["scope"] != SCOPE
            or report["design_sha256"] != digest(design_bytes)
            or report["model_sha256"] != plan["model_sha256"]):
        raise ValueError("forecast is not from the frozen design and model")
    for name in ("calibration_sha256", "target_queries_sha256"):
        if type(report[name]) is not str or not PIN.fullmatch(report[name]):
            raise ValueError("invalid forecast provenance pin")
    result = evaluate(plan, report["rows"], _decode(target_truth_bytes))
    return dict(result, design_sha256=digest(design_bytes), forecast_sha256=digest(forecast_bytes),
                target_truth_sha256=digest(target_truth_bytes))


def main(argv=None):
    top = argparse.ArgumentParser(description=__doc__)
    modes = top.add_subparsers(dest="mode", required=True)
    modes_and_fields = {
        "calibrate": ("bundle", "design", "query", "truth"),
        "predict": ("bundle", "design", "query", "calibration"),
        "score": ("design", "forecast", "truth"),
    }
    for mode, fields in modes_and_fields.items():
        p = modes.add_parser(mode)
        if mode != "score":
            p.add_argument("--binary", type=Path)
        for field in fields:
            p.add_argument("--"+field, type=Path, required=True)
            p.add_argument("--"+field+"-sha256", required=True)
        p.add_argument("--out", type=Path, required=True)
    args = top.parse_args(argv)
    def read(k):
        return pinned(getattr(args,k), getattr(args,k+"_sha256"))
    try:
        design = read("design")
        if args.mode == "score":
            out = score_frozen_bands(design, read("forecast"), read("truth"))
            m = {"groups": out["planned_groups"]}
        else:
            binary = args.binary.resolve(strict=True) if args.binary is not None else None
            bundle, query = read("bundle"), read("query")
            if args.mode == "calibrate":
                out, m = calibrate(binary, bundle, design, query, read("truth"))
            else:
                out = predict_bands(binary, bundle, design, read("calibration"), query)
                m = {"groups": len(out["groups"])}
        raw = _encode(out)
        if len(raw) > 8_000_000:
            raise ValueError("process-band output exceeds budget")
        write_new_output(args.out, raw)
        print(json.dumps(dict(m, output_sha256=digest(raw))))
    except (ValueError, OSError, ArithmeticError, RecursionError, subprocess.SubprocessError) as error:
        top.exit(2, f"process band rejected: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
