#!/usr/bin/env python3
"""Keep sputter recipe duration separate from thickness evidence.

The optional independently pinned calibration declares a bounded constant
rate (nm/s), a fixed start-lag interval (s), and an inclusive validity window
on the recipe's UTC-second scale. The reported model interval is conditional
on those declarations; it is not a measurement or a material/process model
validation. A direct measurement receipt, when present, reports its own
interval and retains the model comparison separately.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .audit_joint_route_difference import interval
    from .audit_benchmark_input_parity import HEX, IDENT, token
    from .audit_feature_availability_at_origin import tick
    from .predict_curve_from_saved_ridge import exact, fields, pinned, query_number
else:
    from audit_joint_route_difference import interval
    from audit_benchmark_input_parity import HEX, IDENT, token
    from audit_feature_availability_at_origin import tick
    from predict_curve_from_saved_ridge import exact, fields, pinned, query_number


def context(row):
    names = {"chamber", "target", "configuration_sha256"}
    fields(row, names)
    return tuple(token(row[k], IDENT) for k in ("chamber", "target")) + (
        token(row["configuration_sha256"], HEX),
    )


def span(raw):
    a, b = interval(raw)
    if a < 0:
        raise ValueError("negative thickness, calibration lag or deposition rate")
    return a, b


def audit(recipe, calibration=None):
    fields(recipe, {"sample", "context", "utc_start_s", "recipe_duration_s", "measurement"})
    sample = token(recipe["sample"], IDENT)
    cfg = context(recipe["context"])
    start = tick(recipe["utc_start_s"])
    duration = query_number(recipe["recipe_duration_s"])
    if duration <= 0:
        raise ValueError("recipe duration must be positive")
    measured = recipe["measurement"]
    if measured is not None:
        fields(measured, {"sample", "thickness_nm", "evidence_sha256"})
        if token(measured["sample"], IDENT) != sample:
            raise ValueError("measurement sample mismatch")
        token(measured["evidence_sha256"], HEX)
        direct = span(measured["thickness_nm"])
    else:
        direct = None

    modeled = effective = None
    calibration_status = "UNAVAILABLE"
    if calibration is not None:
        fields(calibration, {"context", "source_sha256", "utc_valid_s",
                             "rate_nm_per_s", "start_lag_s"})
        cal_cfg = context(calibration["context"])
        token(calibration["source_sha256"], HEX)
        v0, v1 = interval(calibration["utc_valid_s"])
        for value in calibration["utc_valid_s"]:
            tick(value)
        rl, rh = span(calibration["rate_nm_per_s"])
        ll, lh = span(calibration["start_lag_s"])
        if rl <= 0:
            raise ValueError("calibrated rate must be strictly positive")
        if cal_cfg != cfg:
            calibration_status = "HOLD_CONTEXT_MISMATCH"
        elif start < v0 or exact(start + duration) > v1:
            calibration_status = "HOLD_OUTSIDE_VALIDITY"
        else:
            effective = max(0, exact(duration - lh)), max(0, exact(duration - ll))
            modeled = exact(rl * effective[0]), exact(rh * effective[1])
            calibration_status = "MODEL_AVAILABLE_CONDITIONAL"

    def serial(bounds):
        return None if bounds is None else [str(x) for x in bounds]

    label = ("DIRECT_MEASUREMENT_RECEIPT" if direct is not None else
             "MODEL_DERIVED_ONLY" if modeled is not None else "UNMEASURED_UNKNOWN")
    return {"sample": sample, "status": label, "recipe_duration_s": str(duration),
            "calibration_status": calibration_status,
            "effective_duration_support_s": serial(effective),
            "model_support_nm": serial(modeled), "direct_measurement_support_nm": serial(direct),
            "direct_model_overlap": (None if modeled is None or direct is None else
                                     max(modeled[0], direct[0]) <= min(modeled[1], direct[1])),
            "scope": "DECLARED_THICKNESS_EVIDENCE_NOT_PHYSICAL_ATTESTATION"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", type=Path)
    p.add_argument("--expected-recipe-sha256", required=True)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--expected-calibration-sha256")
    args = p.parse_args()
    try:
        if (args.calibration is None) != (args.expected_calibration_sha256 is None):
            raise ValueError("calibration file and independent pin must be supplied together")
        cal = (None if args.calibration is None else
               pinned(args.calibration, args.expected_calibration_sha256))
        out = audit(pinned(args.recipe, args.expected_recipe_sha256), cal)
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        p.exit(2, f"recipe thickness audit unavailable: {exc}\n")
    print(json.dumps(out, sort_keys=True))
    return int(out["status"] == "UNMEASURED_UNKNOWN")


if __name__ == "__main__":
    raise SystemExit(main())
