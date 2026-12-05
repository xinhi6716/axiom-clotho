#!/usr/bin/env python3
"""Audit two pinned portable Ridge artifacts as named exact affine maps.

This is a no-fit, no-data comparison, not a certificate of predictor runtime
success: the deployed predictor has query, intermediate arithmetic, and work
limits plus a serialized receipt byte limit. Input/coordinate order is reported separately from map equality.
Optionally replay a separately pinned finite batch on both deployed predictors.
The default aligns by feature name; use --require-identical-query-input to
check the same pinned query file without rewriting its feature order.
A blocked batch does not establish equal runtime behavior, even if both block.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import (
        IDENT, fields, items, match, pinned, predict_saved, query_number, read_artifact,
    )
else:
    from predict_curve_from_saved_ridge import (
        IDENT, fields, items, match, pinned, predict_saved, query_number, read_artifact,
    )


MAX_RUNTIME_CELLS = 8192
ARITHMETIC_LIMIT = "exact prediction exceeded arithmetic budget"
QUERY_FEATURE_MISMATCH = "query feature order or identity does not match artifact"
RECEIPT_LIMIT_PREFIX = "prediction receipt exceeds downstream pinned byte limit;"
# The deployed serializer accepts only 64 lowercase hex characters per pin.
# These fixed-width surrogates reproduce its byte budget for the reordered
# in-memory request; never emit them or assert they identify those bytes.
SIZE_ONLY_PINS = {"artifact_sha256": "0" * 64, "queries_sha256": "0" * 64}


def predictor_limit(exc):
    if str(exc) == ARITHMETIC_LIMIT:
        return "PREDICTOR_ARITHMETIC_LIMIT"
    if str(exc).startswith(RECEIPT_LIMIT_PREFIX):
        return "PREDICTOR_RECEIPT_BYTE_LIMIT"
    return None


def indexed(artifact):
    names, scales, models = read_artifact(artifact)
    coords = [(row["branch"], Fraction(row["voltage"])) for row in artifact["grid"]]
    maps = {
        c: None if model is None else (
            model[0], {n: w / s for n, w, s in zip(names, model[1], scales, strict=True)}
        )
        for c, model in zip(coords, models, strict=True)
    }
    return names, coords, maps


def show_coord(key):
    return {"branch": key[0], "voltage": str(key[1])}


def difference(names, c, a, b):
    if a == b:
        return None
    axis = None
    if a is not None and b is not None and a[0] == b[0]:
        axis = next(n for n in names if a[1][n] != b[1][n])

    def value(row):
        if row is None:
            return None
        return str(row[0] + (0 if axis is None else row[1][axis]))

    return {"coordinate": show_coord(c), "x_by_feature": {n: int(n == axis) for n in names},
            "left": value(a), "right": value(b)}


def runtime_check(artifact, names, coord_index, witness, side):
    query = {"features": names, "rows": [
        {"device_id": "comparison-witness", "x": [witness["x_by_feature"][n] for n in names]}
    ]}
    try:
        pred = predict_saved(artifact, query, receipt_pins=SIZE_ONLY_PINS)["curves"][0]["curve"][coord_index]
    except ValueError as exc:
        # The trusted predictor rejects over-budget intermediate values,
        # even when final simplified affine values would be representable.
        limit = predictor_limit(exc)
        if limit is None:
            raise
        return limit
    if pred != witness[side]:
        raise ArithmeticError("portable predictor disagrees with exact witness")
    return "REPLAY_CONFIRMED"


def compare(left, right):
    ln, lc, lm = indexed(left)
    rn, rc, rm = indexed(right)
    result = {
        "scope": "EXACT_NAMED_MASKED_RIDGE_AFFINE_MAP_NO_REFIT",
        "same_feature_order": ln == rn, "same_grid_order": lc == rc,
        "left_only_features": sorted(set(ln) - set(rn)),
        "right_only_features": sorted(set(rn) - set(ln)),
        "left_only_coordinates": [show_coord(c) for c in sorted(lm.keys() - rm.keys())],
        "right_only_coordinates": [show_coord(c) for c in sorted(rm.keys() - lm.keys())],
        "differing_coordinates": None,
        "witness": None,
    }
    if set(ln) != set(rn) or lm.keys() != rm.keys():
        return {**result, "status": "SCHEMA_MISMATCH"}
    names = sorted(ln)
    changed = [c for c in sorted(lm) if lm[c] != rm[c]]
    result["differing_coordinates"] = [show_coord(c) for c in changed]
    if not changed:
        return {**result, "status": "EXACT_AFFINE_MAP_EQUIVALENT"}
    c = changed[0]
    witness = difference(names, c, lm[c], rm[c])
    witness["left_replay"] = runtime_check(left, ln, lc.index(c), witness, "left")
    witness["right_replay"] = runtime_check(right, rn, rc.index(c), witness, "right")
    return {**result, "status": "AFFINE_MAP_DIFFERENT", "witness": witness}



def compare_runtime(left, right, result, queries, *, identical_query_receipt_pins=None):
    """Replay the finite batch with name alignment, or with unchanged pinned input."""
    identical = identical_query_receipt_pins is not None
    fields(queries, {"features", "rows"})
    names = items(queries["features"], 1, 12)
    if not all(match(n, IDENT) for n in names) or len(set(names)) != len(names):
        raise ValueError("invalid runtime query feature roster")
    rows = items(queries["rows"], 1, 2048)
    if len(rows) * max(len(left["grid"]), len(right["grid"])) > MAX_RUNTIME_CELLS:
        raise ValueError("finite runtime comparison cell budget exceeded")
    devices = set()
    for row in rows:
        fields(row, {"device_id", "x"})
        device = row["device_id"]
        if not match(device, IDENT) or device in devices:
            raise ValueError("invalid or duplicate runtime query ID")
        devices.add(device)
        for value in items(row["x"], len(names), len(names)):
            query_number(value)
    if result["status"] == "SCHEMA_MISMATCH":
        return {"status": "HOLD_NO_COMMON_ARTIFACT_SCHEMA", "rows": len(rows),
                "left": None, "right": None, "differing_cells": None}

    def predict(artifact, side):
        ordered = [f["name"] for f in artifact["features"]]
        if identical:
            request = queries
            pins = identical_query_receipt_pins[side]
        else:
            if set(ordered) != set(names):
                raise ValueError("runtime query feature set does not match artifacts")
            indices = [names.index(n) for n in ordered]
            request = {"features": ordered, "rows": [
                {"device_id": r["device_id"], "x": [r["x"][i] for i in indices]}
                for r in rows
            ]}
            pins = SIZE_ONLY_PINS
        try:
            out = predict_saved(artifact, request, receipt_pins=pins)
        except ValueError as exc:
            if identical and str(exc) == QUERY_FEATURE_MISMATCH:
                return "PREDICTOR_QUERY_FEATURE_ORDER_OR_IDENTITY_MISMATCH", None
            limit = predictor_limit(exc)
            if limit is None:
                raise
            return limit, None
        lex = sorted(range(len(out["grid"])), key=lambda i: (
            out["grid"][i]["branch"], Fraction(out["grid"][i]["voltage"])))
        return "REPLAY_CONFIRMED", [
            [row["curve"][i] for i in lex] for row in out["curves"]
        ]

    l_status, l_values = predict(left, "left")
    r_status, r_values = predict(right, "right")
    count = None
    if l_values is None or r_values is None:
        if identical:
            status = ("HOLD_BOTH_IDENTICAL_QUERY_INPUT_REJECTED"
                      if l_values is None and r_values is None
                      else "ASYMMETRIC_IDENTICAL_QUERY_INPUT_REJECTED")
        else:
            status = ("HOLD_BOTH_RUNTIME_LIMIT" if l_values is None and r_values is None
                      else "ASYMMETRIC_RUNTIME_LIMIT")
    else:
        count = sum(x != y for a, b in zip(l_values, r_values, strict=True)
                    for x, y in zip(a, b, strict=True))
        status = "DIFFERENT_ON_PINNED_BATCH" if count else "MATCH_ON_PINNED_BATCH"
    return {"status": status, "rows": len(rows), "left": l_status,
            "right": r_status, "differing_cells": count}

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("left", "right"):
        parser.add_argument(side, type=Path)
        parser.add_argument(f"--expected-{side}-sha256", required=True)
    parser.add_argument("--runtime-queries", type=Path)
    parser.add_argument("--expected-runtime-queries-sha256")
    parser.add_argument("--require-identical-query-input", action="store_true")
    args = parser.parse_args(argv)
    if (args.runtime_queries is None) != (args.expected_runtime_queries_sha256 is None):
        parser.error("--runtime-queries and its SHA-256 must be supplied together")
    if args.require_identical_query_input and args.runtime_queries is None:
        parser.error("--require-identical-query-input requires a pinned runtime query file")
    try:
        left = pinned(args.left, args.expected_left_sha256)
        right = pinned(args.right, args.expected_right_sha256)
        result = compare(left, right)
        if args.runtime_queries is not None:
            digest = args.expected_runtime_queries_sha256
            identical_pins = None
            if args.require_identical_query_input:
                identical_pins = {
                    side: {"artifact_sha256": getattr(args, f"expected_{side}_sha256"),
                           "queries_sha256": digest}
                    for side in ("left", "right")
                }
            result["runtime_batch"] = {
                **compare_runtime(
                    left, right, result, pinned(args.runtime_queries, digest),
                    identical_query_receipt_pins=identical_pins,
                ),
                "queries_sha256": digest,
            }
            if args.require_identical_query_input:
                result["runtime_batch"]["query_input_mode"] = "IDENTICAL_PINNED_FILE_NO_REORDER"
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"saved Ridge equivalence audit unavailable: {exc}\n")
    result.update(left_sha256=args.expected_left_sha256, right_sha256=args.expected_right_sha256)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
