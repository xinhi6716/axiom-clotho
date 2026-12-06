#!/usr/bin/env python3
"""Audit a bounded passive contrast with signed, coupled source uncertainty.

Two externally pinned JSON files bind one coordinate context, primitive error
boxes and signed receipt rows. Receipt bands intersect those boxes; there is
no covariance model and no inference of independence between constrained
primitives. The residual is an independently bounded additive error. All
bounds are closed; a zero endpoint cannot certify a nonzero direction.

A nonempty bounded polytope has vertices even when its affine dimension is
lower than the number of coordinates. At each vertex the active normals
span the ambient space (otherwise a sufficiently small step in both null
directions stays feasible). Exhaustive full-rank active-set enumeration
therefore bounds the objective, including degenerate and singleton cases.

Receipt digests identify declarations, not wiring, execution, physical
calibration, confidence levels or proof that a precommit preceded acquisition.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_paired_current_dwell import budget, number, unique_fields
else:
    from audit_paired_current_dwell import budget, number, unique_fields


MAX_BYTES = 32768
MAX_DIMENSION = 4
MAX_RECEIPTS = 6
DIGEST = re.compile(r"[a-f0-9]{64}\Z")
NAME = re.compile(r"[a-z][a-z0-9_]{0,31}\Z")


def _schema(row, fields):
    if type(row) is not dict or row.keys() != set(fields.split()):
        raise ValueError("unexpected plan or receipt fields")


def _digest(value):
    if type(value) is not str or not DIGEST.fullmatch(value):
        raise ValueError("expected lowercase SHA-256")
    return value


def _open(raw, expected):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded nonempty input")
    if sha256(raw).hexdigest() != _digest(expected):
        raise ValueError("input does not match externally pinned SHA-256")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def _interval(pair):
    if type(pair) is not list or len(pair) != 2:
        raise ValueError("expected a closed interval")
    lo, hi = map(number, pair)
    if lo > hi:
        raise ValueError("reversed interval")
    return lo, hi


def _vector(row, dimension):
    if type(row) is not list or len(row) != dimension:
        raise ValueError("signed row width differs from ordered primitive roster")
    result = tuple(map(number, row))
    if not any(result):
        raise ValueError("a signed row must be nonzero")
    return result


def _dot(left, right):
    return sum((i*j for i, j in zip(left, right)), Fraction(0))


def _linear_candidate(equalities, dimension):
    rows = [list(a) + [b] for a, b in equalities]
    for column in range(dimension):
        pivot = next((k for k in range(column, dimension) if rows[k][column]), None)
        if pivot is None:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        q = rows[column][column]
        rows[column] = [v/q for v in rows[column]]
        budget(*rows[column])
        for j in range(dimension):
            if j != column and rows[j][column]:
                factor = rows[j][column]
                rows[j] = [u-factor*v for u, v in zip(rows[j], rows[column])]
                budget(*rows[j])
    return tuple(row[-1] for row in rows)


def _vertices(bands, dimension):
    inequalities = set()
    for a, (lo, hi) in bands:
        inequalities.add((a, hi))
        inequalities.add((tuple(-value for value in a), -lo))
    ordered = sorted(inequalities)
    vertices = set()
    for active in combinations(ordered, dimension):
        point = _linear_candidate(active, dimension)
        if point is not None and all(_dot(a, point) <= b for a, b in ordered):
            vertices.add(point)
    return vertices


def audit(plan_raw, plan_sha, receipt_raw, receipt_sha):
    if _digest(plan_sha) == _digest(receipt_sha):
        raise ValueError("plan and receipt must have distinct byte identities")
    plan = _open(plan_raw, plan_sha)
    receipt = _open(receipt_raw, receipt_sha)
    _schema(plan, "context_sha256 primitives receipt_rows target")
    _schema(receipt, "context_sha256 observations")
    context = _digest(plan["context_sha256"])
    if context in {plan_sha, receipt_sha}:
        raise ValueError("context must not alias the input bytes")
    observed_context = _digest(receipt["context_sha256"])
    primitives = plan["primitives"]
    if type(primitives) is not list or not 1 <= len(primitives) <= MAX_DIMENSION:
        raise ValueError("need one to four primitives")
    dimension = len(primitives)
    names, box = [], []
    for primitive in primitives:
        _schema(primitive, "name bounds")
        name = primitive["name"]
        if type(name) is not str or not NAME.fullmatch(name) or name in names:
            raise ValueError("primitive names must be unique bounded identifiers")
        bounds = _interval(primitive["bounds"])
        row = tuple(Fraction(len(names) == j) for j in range(dimension))
        box.append((row, bounds))
        names.append(name)

    plan_rows = plan["receipt_rows"]
    if type(plan_rows) is not dict or not 1 <= len(plan_rows) <= MAX_RECEIPTS:
        raise ValueError("need one to six distinct planned receipt IDs")
    forbidden = {context, plan_sha, receipt_sha}
    expected = {_digest(k): _vector(v, dimension) for k, v in plan_rows.items()}
    observations = receipt["observations"]
    if type(observations) is not dict or len(observations) > MAX_RECEIPTS:
        raise ValueError("invalid receipt roster")
    actual = {}
    for k, v in observations.items():
        _schema(v, "signed_row bounds")
        actual[_digest(k)] = (_vector(v["signed_row"], dimension), _interval(v["bounds"]))
    if forbidden.intersection(expected.keys() | actual.keys()):
        raise ValueError("receipt identity aliases a declaration role")

    target = plan["target"]
    _schema(target, "signed_row observed independent_residual_bounds")
    objective = _vector(target["signed_row"], dimension)
    observed = number(target["observed"])
    residual_lo, residual_hi = _interval(target["independent_residual_bounds"])
    result = {"scope": "DECLARED_HARD_BOUNDS_ONLY", "plan_sha256": plan_sha,
              "receipt_sha256": receipt_sha, "context_sha256": context}

    missing = sorted(expected.keys()-actual.keys())
    unexpected = sorted(actual.keys()-expected.keys())
    changed = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k][0])
    if observed_context != context or missing or unexpected or changed:
        return {**result, "status": "HOLD", "reason": "FROZEN_RECEIPTS_MISMATCH",
                "context_matches": observed_context == context, "missing": missing,
                "unexpected": unexpected, "signed_row_mismatches": changed}

    points = _vertices(box + [actual[k] for k in sorted(actual)], dimension)
    if not points:
        return {**result, "status": "HOLD", "reason": "EMPTY_FEASIBLE_SET"}
    scored = [(_dot(objective, point), point) for point in points]
    lo, witness_lo = min(scored)
    hi, witness_hi = max(scored)
    truth = observed-hi-residual_hi, observed-lo-residual_lo
    budget(lo, hi, *truth)
    direction = ("POSITIVE" if truth[0] > 0 else
                 "NEGATIVE" if truth[1] < 0 else None)
    return {**result, "status": "PASS" if direction else "HOLD",
            "reason": "STRICT_DIRECTION_CERTIFIED" if direction else "ZERO_NOT_EXCLUDED",
            "direction": direction, "vertices": len(points),
            "coupled_error_bounds": [str(lo), str(hi)], "contrast_bounds": list(map(str, truth)),
            "witness_lo": dict(zip(names, map(str, witness_lo))),
            "witness_hi": dict(zip(names, map(str, witness_hi)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--receipt-sha256", required=True)
    args = parser.parse_args()
    try:
        with args.plan.open("rb") as plan, args.receipt.open("rb") as receipt:
            result = audit(plan.read(MAX_BYTES+1), args.plan_sha256,
                           receipt.read(MAX_BYTES+1), args.receipt_sha256)
    except (ValueError, OSError, RecursionError) as error:
        print(f"invalid joint passive audit input: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
