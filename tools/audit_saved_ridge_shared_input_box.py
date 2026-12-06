#!/usr/bin/env python3
"""Bound fitted curve contrasts over a shared device feature box, without refit.

The mathematical target is second minus first at the SAME uncertain feature
vector. Extrema of separate endpoint predictions may occur at incompatible
vectors. A box is a deterministic input set, not a confidence region, and
bounds the fitted affine map rather than the unknown physical response.
The output-row budget covers all requested contrasts, including unfitted
endpoints. The arithmetic budget covers nonzero shared-contrast features
after exact cancellation, at both extremal corners for each bound row.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import (
        IDENT, exact, fields, items, match, pinned, query_number, read_artifact,
    )
else:
    from predict_curve_from_saved_ridge import (
        IDENT, exact, fields, items, match, pinned, query_number, read_artifact,
    )

MAX_WORK = 125_000
MAX_ROWS = 12_500


def coordinate(row, number):
    fields(row, {"branch", "voltage"})
    if not match(row["branch"], IDENT):
        raise ValueError("invalid branch in contrast")
    return row["branch"], number(row["voltage"])


def by_id(rows, key, keys):
    result = {}
    for row in rows:
        fields(row, keys)
        ident = row[key]
        if not match(ident, IDENT) or ident in result:
            raise ValueError(f"invalid or duplicate {key}")
        result[ident] = row
    return result


def box_row(coords, p):
    lo, hi = (tuple(map(query_number, items(coords[name], p, p)))
              for name in ("lo", "hi"))
    if any(a > b for a, b in zip(lo, hi, strict=True)):
        raise ValueError("input box lower bound exceeds upper bound")
    return lo, hi


def optimized(bias, terms, lo, hi, *, upper):
    total = bias
    corner = list(lo)
    for feature, coefficient in terms:
        x = hi[feature] if (coefficient > 0) == upper else lo[feature]
        corner[feature] = x
        total = exact(total + exact(coefficient * x))
    return total, corner


def audit(artifact, plan):
    names, scales, models = read_artifact(artifact)
    p = len(names)
    fields(plan, {"features", "device_boxes", "contrasts"})
    if plan["features"] != names:
        raise ValueError("box feature identity or order differs from artifact")
    boxes = by_id(items(plan["device_boxes"], 1, 2048), "device_id",
                  {"device_id", "lo", "hi"})
    contrasts = by_id(items(plan["contrasts"], 1, 128), "id", {"id", "first", "second"})
    n = len(boxes) * len(contrasts)
    if n > MAX_ROWS:
        raise ValueError("shared input box output row budget exceeded")
    lookup = {coordinate(row, Fraction): i for i, row in enumerate(artifact["grid"])}
    for k in boxes:
        boxes[k] = box_row(boxes[k], p)
    coeffs = {}
    for contrast, pair in contrasts.items():
        first, second = (coordinate(pair[k], query_number) for k in ("first", "second"))
        if first not in lookup or second not in lookup:
            raise ValueError("contrast coordinate not present in artifact grid")
        fa, fb = models[lookup[first]], models[lookup[second]]
        if fa is None or fb is None:
            coeffs[contrast] = None
        else:
            terms = tuple(
                (feature, exact((b - a) / scale))
                for feature, (a, b, scale) in enumerate(zip(fa[1], fb[1], scales, strict=True))
                if a != b
            )
            coeffs[contrast] = exact(fb[0] - fa[0]), terms
    # Each nonzero is evaluated at two corners. MAX_WORK counts the
    # per-contrast terms before that fixed factor of two, as before.
    if len(boxes) * sum(len(spec[1]) for spec in coeffs.values() if spec is not None) > MAX_WORK:
        raise ValueError("shared input box work budget exceeded")
    rows = []
    for device in sorted(boxes):
        lo, hi = boxes[device]
        for contrast in sorted(contrasts):
            spec = coeffs[contrast]
            row = {"device_id": device, "contrast_id": contrast,
                   "status": "HOLD_UNFITTED_COORDINATE",
                   "lower": None, "upper": None, "argmin": None, "argmax": None, "sign": None}
            if spec is not None:
                bias, terms = spec
                lower, cmin = optimized(bias, terms, lo, hi, upper=False)
                upper, cmax = optimized(bias, terms, lo, hi, upper=True)
                sign = ("POSITIVE" if lower > 0 else "NEGATIVE" if upper < 0 else
                        "ZERO" if lower == upper == 0 else "BOUNDARY_OR_SIGN_CHANGE")
                row.update(status="BOUNDED", lower=str(lower), upper=str(upper),
                           argmin=list(map(str, cmin)), argmax=list(map(str, cmax)), sign=sign)
            rows.append(row)
    return {"scope": "EXACT_FITTED_RIDGE_CONTRAST_SHARED_INPUT_BOX_NO_REFIT",
            "contrast_direction": "SECOND_MINUS_FIRST", "features": names, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for source in ("artifact", "plan"):
        parser.add_argument(source, type=Path)
        parser.add_argument(f"--expected-{source}-sha256", required=True)
    args = parser.parse_args()
    try:
        r = audit(pinned(args.artifact, args.expected_artifact_sha256),
                  pinned(args.plan, args.expected_plan_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"shared input box audit unavailable: {exc}\n")
    r.update(artifact_sha256=args.expected_artifact_sha256, plan_sha256=args.expected_plan_sha256)
    print(json.dumps(r, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
