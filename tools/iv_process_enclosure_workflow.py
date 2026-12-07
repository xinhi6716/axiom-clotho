#!/usr/bin/env python3
"""Fit a fixed-grid whole-process I–V band from certified finite enclosures.

Missing/unknown current is not imputed. Only the upper order statistic issues
bands, and only for the frozen grid of one exchangeable process group under
independent point-model fitting. A protocol SHA identifies the externally
frozen certificate procedure; it does not establish chronology or validate
containment, sensed bias, device history, or group exchangeability. Ordinary
compliance/saturation codes are not certified enclosures. Prediction reads
neither calibration data nor target measurements.
"""
import argparse
from pathlib import Path
import json
import subprocess

if __package__:
    from .evaluate_iv_enclosure_bands import evaluate_enclosures
    from .iv_group_enclosure_scores import enclosure_scores
    from .iv_process_enclosure_rank import enclosure_radius, validate_enclosure_radius
    from . import iv_process_band_workflow as core
else:
    from evaluate_iv_enclosure_bands import evaluate_enclosures
    from iv_group_enclosure_scores import enclosure_scores
    from iv_process_enclosure_rank import enclosure_radius, validate_enclosure_radius
    import iv_process_band_workflow as core

CAPSULE = "clotho.iv_process_enclosure_calibration.v1"
FORECAST = "clotho.iv_process_enclosure_forecast.v1"
SCOPE = "MARGINAL_ONE_EXCHANGEABLE_FROZEN_GROUP_IF_ENCLOSURES_VALID"
PROVENANCE = ("design_sha256", "model_sha256", "enclosure_protocol_sha256")
CALIBRATION = ("calibration_queries_sha256", "calibration_enclosures_sha256",
               "calibration_forecast_sha256")
PREDICTION = ("calibration_sha256", "target_queries_sha256")


def _pin(value):
    if type(value) is not str or not core.PIN.fullmatch(value):
        raise ValueError("invalid enclosure procedure or provenance SHA-256")
    return value


def _check_pins(obj, keys, design_bytes, plan):
    for name in keys:
        _pin(obj[name])
    if obj["model_sha256"] != plan["model_sha256"] or obj["design_sha256"] != core.digest(design_bytes):
        raise ValueError("enclosure artifact belongs to a different frozen design or model")


def _capsule_radius(capsule, design_bytes, plan):
    core.shape(capsule, ("schema_version", "radius_bracket", *PROVENANCE, *CALIBRATION))
    if capsule["schema_version"] != CAPSULE:
        raise ValueError("unsupported enclosure calibration capsule")
    _check_pins(capsule, PROVENANCE + CALIBRATION, design_bytes, plan)
    validate_enclosure_radius(capsule["radius_bracket"])
    upper = capsule["radius_bracket"]["upper_radius"]
    n = len(set(core.role_devices(plan, "calibration").values()))
    if upper["calibration_groups"] != n or core.alpha_fraction(upper["alpha"]) != core.alpha_fraction(plan["alpha"]):
        raise ValueError("enclosure rank uses a different roster count or alpha")
    return upper


def calibrate(binary, model_bytes, design_bytes, calibration_query_bytes,
              calibration_truth_bytes, protocol_sha256):
    protocol_sha256 = _pin(protocol_sha256)
    model, plan = core._inputs(model_bytes, design_bytes)
    prediction = core._forecast(binary, model, plan, calibration_query_bytes, "calibration")
    report = enclosure_scores(plan, prediction, core._decode(calibration_truth_bytes))
    capsule = {
        "schema_version": CAPSULE,
        "design_sha256": core.digest(design_bytes),
        "model_sha256": plan["model_sha256"],
        "enclosure_protocol_sha256": protocol_sha256,
        "calibration_queries_sha256": core.digest(calibration_query_bytes),
        "calibration_enclosures_sha256": core.digest(calibration_truth_bytes),
        "calibration_forecast_sha256": core.digest(core._encode(prediction)),
        "radius_bracket": enclosure_radius(plan["alpha"], report["scores"]),
    }
    _capsule_radius(capsule, design_bytes, plan)
    return capsule, {k: report[k] for k in ("expected_knots", "paired_knots", "complete_groups")}


def predict_bands(binary, model_bytes, design_bytes, capsule_bytes, target_query_bytes):
    model, plan = core._inputs(model_bytes, design_bytes)
    capsule = core._decode(capsule_bytes)
    upper = _capsule_radius(capsule, design_bytes, plan)
    prediction = core._forecast(binary, model, plan, target_query_bytes, "target")
    forecast = core.apply_process_band(plan, upper, prediction)
    return dict(forecast, schema_version=FORECAST, scope=SCOPE,
                design_sha256=core.digest(design_bytes), model_sha256=plan["model_sha256"],
                enclosure_protocol_sha256=capsule["enclosure_protocol_sha256"],
                calibration_sha256=core.digest(capsule_bytes),
                target_queries_sha256=core.digest(target_query_bytes))


def score_frozen_bands(design_bytes, forecast_bytes, target_truth_bytes):
    plan = core.validate_plan(core._decode(design_bytes))
    forecast = core._decode(forecast_bytes)
    core.shape(forecast, ("schema_version", "scope", "groups", "rows", *PROVENANCE, *PREDICTION))
    if forecast["schema_version"] != FORECAST or forecast["scope"] != SCOPE:
        raise ValueError("unsupported enclosure forecast")
    _check_pins(forecast, PROVENANCE + PREDICTION, design_bytes, plan)
    result = evaluate_enclosures(plan, forecast["rows"], core._decode(target_truth_bytes))
    return dict(result, design_sha256=core.digest(design_bytes),
                forecast_sha256=core.digest(forecast_bytes),
                target_enclosures_sha256=core.digest(target_truth_bytes),
                enclosure_protocol_sha256=forecast["enclosure_protocol_sha256"])


def main(argv=None):
    top = argparse.ArgumentParser(description=__doc__)
    modes = top.add_subparsers(dest="mode", required=True)
    fields = {
        "calibrate": ("bundle", "design", "query", "truth"),
        "predict": ("bundle", "design", "query", "calibration"),
        "score": ("design", "forecast", "truth"),
    }
    for mode, names in fields.items():
        parser = modes.add_parser(mode)
        for name in names:
            parser.add_argument("--" + name, type=Path, required=True)
            parser.add_argument("--" + name + "-sha256", required=True)
        parser.add_argument("--out", type=Path, required=True)
        if mode != "score":
            parser.add_argument("--binary", type=Path)
        if mode == "calibrate":
            parser.add_argument("--protocol-sha256", required=True)
    args = top.parse_args(argv)

    def read(name):
        return core.pinned(getattr(args, name), getattr(args, name + "_sha256"))

    try:
        design = read("design")
        if args.mode == "score":
            out = score_frozen_bands(design, read("forecast"), read("truth"))
            counts = {"groups": out["planned_groups"]}
        else:
            binary = args.binary.resolve(strict=True) if args.binary is not None else None
            bundle, queries = read("bundle"), read("query")
            if args.mode == "calibrate":
                out, counts = calibrate(binary, bundle, design, queries, read("truth"),
                                        args.protocol_sha256)
            else:
                out = predict_bands(binary, bundle, design, read("calibration"), queries)
                counts = {"groups": len(out["groups"])}
        raw = core._encode(out)
        if len(raw) > 8_000_000:
            raise ValueError("enclosure workflow output exceeds budget")
        core.write_new_output(args.out, raw)
        print(json.dumps(dict(counts, output_sha256=core.digest(raw))))
    except (ValueError, OSError, ArithmeticError, RecursionError, subprocess.SubprocessError) as error:
        top.exit(2, f"process enclosure band rejected: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
