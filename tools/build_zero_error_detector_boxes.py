#!/usr/bin/env python3
"""Construct arm-specific conditional detector boxes from scoped zero-error trials.

Inputs bind one frozen short/long trace roster, per-cell targets, failure
allocations, and IID declarations to a separate set of acquired labels.
A successful result uses the predeclared targets as one-sided upper
endpoints under the declared IID and reference-label assumptions. It does
not establish those assumptions or transfer the boxes to new protocols.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .audit_detector_validation_roster import PROTOCOL_FIELDS, audit
    from .evaluate_curve_population_contrast import _keys, _pinned
    from .plan_zero_error_detector_validation import evaluate
else:
    from audit_detector_validation_roster import PROTOCOL_FIELDS, audit
    from evaluate_curve_population_contrast import _keys, _pinned
    from plan_zero_error_detector_validation import evaluate

ARMS = ("short", "long")
ERRORS = ("false_positive", "false_negative")
SCOPE = "ZERO_ERROR_CONDITIONAL_DETECTOR_BOXES_NOT_TRANSFER_PROOF"


def build(plan, receipt):
    _keys(plan, ("calibration_plan", "family_delta", "thresholds"))
    calibration = plan["calibration_plan"]
    _keys(calibration, ("arms", "roster"))
    _keys(calibration["arms"], ARMS)
    thresholds = plan["thresholds"]
    _keys(thresholds, ARMS)
    roster = audit(calibration, receipt)
    planner_cells = {}
    for arm in ARMS:
        _keys(thresholds[arm], ERRORS)
        for error in ERRORS:
            threshold = thresholds[arm][error]
            _keys(threshold, ("delta", "target_upper", "independent"))
            counted = roster["arms"][arm][error]
            planner_cells[f"{arm}.{error}"] = {
                **threshold, "planned_n": counted["planned_n"],
                "qualified_n": counted["known_correct"] + counted["known_errors"],
                "errors": counted["known_errors"],
            }
    validation = evaluate({"family_delta": plan["family_delta"], "cells": planner_cells})

    reasons = []
    if roster["status"] != "COMPLETE":
        reasons.append("ROSTER_INCOMPLETE")
    if not validation["allocation_ok"]:
        reasons.append("FAMILY_ALLOCATION_EXCEEDED")
    for arm in ARMS:
        for error in ERRORS:
            cell = f"{arm}.{error}"
            record = validation["cells"][cell]
            if record["status"] != "PASS":
                reasons.append(f'{cell}:{record["reason"]}')
        if sum(Fraction(validation["cells"][f"{arm}.{error}"]["target_upper"])
               for error in ERRORS) >= 1:
            reasons.append(f"{arm}:BOX_NOT_STRICTLY_ORIENTED")
    boxes = None if reasons else {
        arm: {
            **{key: roster["arms"][arm][key] for key in PROTOCOL_FIELDS},
            **{error: ["0", validation["cells"][f"{arm}.{error}"]["target_upper"]]
               for error in ERRORS},
        } for arm in ARMS
    }
    return {"scope": SCOPE, "status": "HOLD" if reasons else "PASS",
            "detector_boxes": boxes, "reasons": reasons,
            "roster_report": roster, "zero_error_report": validation}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        out = build(_pinned(args.plan, args.expected_plan_sha256),
                    _pinned(args.receipt, args.expected_receipt_sha256))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    out.update(plan_sha256=args.expected_plan_sha256,
               receipt_sha256=args.expected_receipt_sha256)
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
