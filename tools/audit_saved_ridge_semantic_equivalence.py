#!/usr/bin/env python3
"""Audit two pinned portable Ridge artifacts as named exact affine maps.

This is a no-fit, no-data comparison, not a certificate of predictor runtime
success: the deployed predictor has query, intermediate arithmetic, and work
limits. Input/coordinate order is reported separately from map equality.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import pinned, predict_saved, read_artifact
else:
    from predict_curve_from_saved_ridge import pinned, predict_saved, read_artifact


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
        pred = predict_saved(artifact, query)["curves"][0]["curve"][coord_index]
    except ValueError as exc:
        # The trusted predictor rejects over-budget intermediate values,
        # even when final simplified affine values would be representable.
        if str(exc) != "exact prediction exceeded arithmetic budget":
            raise
        return "PREDICTOR_ARITHMETIC_LIMIT"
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("left", "right"):
        parser.add_argument(side, type=Path)
        parser.add_argument(f"--expected-{side}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = compare(pinned(args.left, args.expected_left_sha256),
                         pinned(args.right, args.expected_right_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"saved Ridge equivalence audit unavailable: {exc}\n")
    result.update(left_sha256=args.expected_left_sha256, right_sha256=args.expected_right_sha256)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
