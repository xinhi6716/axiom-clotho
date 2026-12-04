#!/usr/bin/env python3
"""Pre-register wafer rosters and PMFs, then freeze joint held prediction sets.

Provide the exact plan byte digest from before calibration outcomes and a separate
calibration receipt digest. The plan has {grid, model_sha256, design, pmfs},
where design is the unit preflight input and pmfs are predictor row objects.
The receipt has {observations:[{wafer_id,cell_id,interval},...]}. Do not give
this program prospective outcomes. Persist the emitted held plan digest before
opening those outcomes; give that independent digest to the held coverage audit.
SHA values identify bytes, not chronology, training provenance or exchangeability.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from . import (audit_switch_wafer_exchangeability as unit,
                   fit_switch_wafer_conformal as fit,
                   predict_switch_nested_pmf_set as nested)
else:
    from audit_paired_current_dwell import unique_fields
    import audit_switch_wafer_exchangeability as unit
    import fit_switch_wafer_conformal as fit
    import predict_switch_nested_pmf_set as nested


MAX_BYTES = 2_000_000
DIGEST = re.compile(r"[a-f0-9]{64}\Z")
ROLES = ("TRAIN", "CALIBRATION", "PROSPECTIVE")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _nested(value):
    raw = _canonical(value)
    return nested.audit(raw, sha256(raw).hexdigest())


def _checked(raw, pin, what):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError(f"{what} must contain bounded nonempty bytes")
    if type(pin) is not str or not DIGEST.fullmatch(pin) or sha256(raw).hexdigest() != pin:
        raise ValueError(f"{what} disagrees with its external SHA-256")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def _members(rows, fields, label):
    if not isinstance(rows, list):
        raise ValueError(f"{label} must be a list")
    seen = {}
    for r in rows:
        if not isinstance(r, dict) or r.keys() != fields:
            raise ValueError(f"invalid {label} row")
        k = r["wafer_id"], r["cell_id"]
        if any(type(x) is not str or not x for x in k) or k in seen:
            raise ValueError(f"invalid or repeated {label} identity")
        seen[k] = r
    return seen


def predict(raw_plan, plan_sha256, raw_calibration, calibration_sha256):
    plan = _checked(raw_plan, plan_sha256, "deployment plan")
    receipt = _checked(raw_calibration, calibration_sha256, "calibration receipt")
    if not isinstance(plan, dict) or plan.keys() != {"grid", "model_sha256", "design", "pmfs"}:
        raise ValueError("expected grid, model_sha256, design and pmfs")
    if type(plan["model_sha256"]) is not str or not DIGEST.fullmatch(plan["model_sha256"]):
        raise ValueError("invalid frozen model SHA-256")
    if not isinstance(receipt, dict) or receipt.keys() != {"observations"}:
        raise ValueError("receipt must contain calibration observations only")

    design = plan["design"]
    preflight = unit.audit(design)
    if preflight["status"] != "PREFLIGHT_OK":
        raise ValueError("design conflicts block wafer conformal: " + json.dumps(preflight, sort_keys=True))
    wafers = {role: [] for role in ROLES}
    roster = {role: [] for role in ROLES}
    for w in sorted(design["wafers"], key=lambda r: r["wafer_id"]):
        role, wid = w["role"], w["wafer_id"]
        wafers[role].append(wid)
        roster[role].extend({"wafer_id": wid, "cell_id": cid}
                            for cid in sorted(w["planned_cell_ids"]))
    cell_ids = [r["cell_id"] for role in ROLES for r in roster[role]]
    if len(set(cell_ids)) != len(cell_ids):
        raise ValueError("cell IDs must be globally distinct across the plan")
    calibration = _members(roster["CALIBRATION"], {"wafer_id", "cell_id"}, "calibration roster")
    held = _members(roster["PROSPECTIVE"], {"wafer_id", "cell_id"}, "held roster")
    pmfs = _members(plan["pmfs"], {"wafer_id", "cell_id", "pmf"}, "frozen PMF")
    observations = _members(receipt["observations"], {"wafer_id", "cell_id", "interval"},
                            "calibration observation")
    if pmfs.keys() != (calibration.keys() | held.keys()) or observations.keys() != calibration.keys():
        raise ValueError("PMFs and observations must match their exact enrolled roster")

    cal_scores = _nested({"grid": plan["grid"], "rows": [pmfs[k] for k in calibration]})
    fit_input = {
        "alpha": design["alpha"], "grid": cal_scores["grid"],
        "roster": roster["CALIBRATION"],
        "cells": [{**r, "interval": observations[r["wafer_id"], r["cell_id"]]["interval"]}
                  for r in cal_scores["rows"]],
    }
    fitted = fit.calibrate(fit_input, fit.frozen_sha256(fit_input))
    if fitted["status"] not in ("CALIBRATED", "FULL_SUPPORT"):
        raise ValueError("calibration failed: " + fitted["reason"])
    expected = preflight["wafer"]
    if (fitted["n_wafers"] != expected["n"] or fitted["k"] != expected["k"]
            or (fitted["q"] is not None) != expected["finite_rank_arithmetically_available"]):
        raise ValueError("preflight and calibration ranks do not agree")
    held_sets = _nested({"grid": cal_scores["grid"], "threshold": fitted["q"],
                               "rows": [pmfs[k] for k in held]})
    held_plan = {
        "grid": held_sets["grid"],
        "training_wafer_ids": wafers["TRAIN"],
        "calibration_wafer_ids": wafers["CALIBRATION"],
        "roster": roster["PROSPECTIVE"],
        "predictions": [{"wafer_id": r["wafer_id"], "cell_id": r["cell_id"],
                         "covered": r["predicted_set"]} for r in held_sets["rows"]],
    }
    return {
        "status": fitted["status"], "deployment_plan_sha256": plan_sha256,
        "calibration_receipt_sha256": calibration_sha256,
        "model_sha256": plan["model_sha256"], "preflight": preflight,
        "calibration": fitted, "held_plan": held_plan,
        "held_cells_with_full_support": sum(
            len(row["covered"]) == len(held_plan["grid"]) for row in held_plan["predictions"]
        ),
        "held_plan_sha256": sha256(_canonical(held_plan)).hexdigest(),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    p.add_argument("--expected-calibration-sha256", required=True)
    args = p.parse_args(argv)
    try:
        with args.plan.open("rb") as plan, args.calibration.open("rb") as receipt:
            result = predict(plan.read(MAX_BYTES+1), args.expected_plan_sha256,
                             receipt.read(MAX_BYTES+1), args.expected_calibration_sha256)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError) as exc:
        print(json.dumps({"status": "HOLD", "reason": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
