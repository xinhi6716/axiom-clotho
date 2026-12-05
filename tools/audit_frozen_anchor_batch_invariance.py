#!/usr/bin/env python3
"""Replay paired predictions on a fixed anchor roster across batch layouts.

The plan names anchors and an absolute decimal tolerance in output units.
The receipt records scalar outputs, not labels, from three declared layouts.
Each nonreference layout is compared to singleton independently; this does
not impose the same tolerance on the contrast between those two layouts.
Receipt row order is irrelevant to matching; runtime input order is not audited.
This audit verifies the supplied numbers and identities, not model execution,
actual group integrity, or invariance outside the fixed anchors and layouts.
"""
import argparse
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import re

if __package__:
    from .audit_benchmark_input_parity import IDENT, entries, fields, pinned, token
else:
    from audit_benchmark_input_parity import IDENT, entries, fields, pinned, token


BASE = "singleton"
PEERS = ("full_planned", "group_preserving")
LAYOUTS = {BASE, *PEERS}
DECIMAL = re.compile(r"[+-]?(?:[0-9]{1,60}(?:\.[0-9]{1,60})?|\.[0-9]{1,60})(?:[eE][+-]?[0-9]{1,3})?")


def number(value):
    if type(value) is not str or not DECIMAL.fullmatch(value):
        raise ValueError("prediction or tolerance must be a finite decimal string")
    decimal = Decimal(value)
    if not -360 <= decimal.as_tuple().exponent <= 360:
        raise ValueError("decimal exponent outside supported range")
    return Fraction(decimal)


def audit(plan, receipt):
    fields(plan, {"anchors", "absolute_tolerance"})
    fields(receipt, LAYOUTS)
    ids = [token(anchor, IDENT) for anchor in entries(plan["anchors"])]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate planned anchor")
    tolerance = number(plan["absolute_tolerance"])
    if tolerance < 0:
        raise ValueError("negative tolerance")

    anchors = set(ids)
    missing, invalid, unplanned = [], [], []
    values = {}
    for layout in sorted(LAYOUTS):
        seen = set()
        values[layout] = {}
        for row in entries(receipt[layout], 0):
            fields(row, {"anchor_id", "prediction"})
            anchor = token(row["anchor_id"], IDENT)
            if anchor in seen:
                raise ValueError("duplicate receipt anchor in one layout")
            seen.add(anchor)
            ref = {"layout": layout, "anchor_id": anchor}
            if anchor not in anchors:
                unplanned.append(ref)
            elif row["prediction"] is None:
                missing.append({**ref, "reason": "NULL_OUTPUT"})
            else:
                try:
                    values[layout][anchor] = number(row["prediction"])
                except ValueError:
                    invalid.append(ref)
        missing.extend({"layout": layout, "anchor_id": anchor, "reason": "ABSENT_OUTPUT"}
                       for anchor in anchors - seen)

    comparisons, violations = {}, []
    for layout in PEERS:
        matched = sorted(values[BASE].keys() & values[layout].keys())
        deltas = {}
        for anchor in matched:
            baseline, observed = values[BASE][anchor], values[layout][anchor]
            delta = deltas[anchor] = observed - baseline
            if abs(delta) > tolerance:
                violations.append({"layout": layout, "anchor_id": anchor,
                                   "singleton": str(baseline), "prediction": str(observed),
                                   "signed_delta": str(delta)})
        comparisons[layout] = {
            "compared_anchors": len(matched),
            "min_signed_delta": str(min(deltas.values())) if deltas else None,
            "max_signed_delta": str(max(deltas.values())) if deltas else None,
            "max_absolute_delta": str(max(map(abs, deltas.values()))) if deltas else None,
        }
    order = lambda item: (item["layout"], item["anchor_id"])
    return {"status": "HOLD" if missing or invalid or unplanned or violations else "PASS",
            "scope": "DECLARED_ANCHOR_OUTPUTS_NOT_INFERENCE_ATTESTATION",
            "reference_layout": BASE, "planned_anchors": len(anchors),
            "absolute_tolerance": str(tolerance), "comparisons": comparisons,
            "missing": sorted(missing, key=order), "invalid": sorted(invalid, key=order),
            "unplanned": sorted(unplanned, key=order), "violations": sorted(violations, key=order)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--receipt-sha256", required=True)
    args = parser.parse_args()
    try:
        result = audit(pinned(args.plan, args.plan_sha256),
                       pinned(args.receipt, args.receipt_sha256))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"anchor audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
