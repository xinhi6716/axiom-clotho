#!/usr/bin/env python3
"""Fit a masked, shared bilinear CPU baseline separately for each I–V branch.

Coordinates use (process feature / frozen scale, voltage), with basis
(1, x, V, x*V). A device's observed responses within a branch have total
weight one, irrespective of its sampling density. Never fill missing
responses. Predictions outside the convex hull of observed design pairs
or on a rank-deficient branch abstain. A point inside the hull can still
lie in a voltage gap; this is a model-based prediction, not evidence that
the gap was observed. Do not use it to extend the scoring domain.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_masked_ridge import _budget, _fields, _id, _items, _num, _pinned, _rows, _sum
else:
    from predict_curve_masked_ridge import _budget, _fields, _id, _items, _num, _pinned, _rows, _sum

MAX_COORDINATE_DEVICE_PAIRS = 65_536
MAX_HULL_CHECKS = 1_000_000


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _hull(points):
    points = sorted(set(points))
    if len(points) < 2:
        return tuple(points)

    def chain(seq):
        ret = []
        for p in seq:
            while len(ret) >= 2 and _cross(ret[-2], ret[-1], p) <= 0:
                ret.pop()
            ret.append(p)
        return ret[:-1]

    return tuple(chain(points) + chain(reversed(points)))


def _inside(hull, point):
    # Rank four implies positive hull area. Boundary is included exactly.
    return len(hull) >= 3 and all(_cross(hull[i - 1], p, point) >= 0 for i, p in enumerate(hull))


def _basis(x, v):
    return Fraction(1), x, v, _budget(x * v)


def _solve(matrix):
    # This 4x4 Gram is PSD; if an eliminated diagonal vanishes the
    # basis is rank deficient, and that branch cannot produce predictions.
    for k in range(4):
        pivot = matrix[k][k]
        if pivot == 0:
            return None
        if pivot < 0:
            raise ValueError("unexpected negative Gram pivot")
        for i in range(k + 1, 4):
            ratio = _budget(matrix[i][k] / pivot)
            for j in range(k + 1, 5):
                matrix[i][j] = _budget(matrix[i][j] - ratio * matrix[k][j])
    beta = [Fraction(0)] * 4
    for i in range(3, -1, -1):
        beta[i] = _budget((matrix[i][4] - _sum(matrix[i][j] * beta[j] for j in range(i + 1, 4)))
                          / matrix[i][i])
    return tuple(beta)


@dataclass(frozen=True)
class BranchFit:
    branch: str
    coefficients: tuple | None
    hull: tuple
    observed_devices: int
    observed_pairs: int


@dataclass(frozen=True)
class FittedBasis:
    feature_name: str
    scale: Fraction
    grid: tuple
    branches: tuple
    training_ids: frozenset


def fit(plan, train):
    """Fit an in-memory artifact without retaining training response rows."""
    _fields(plan, {"features", "grid"})
    feature, = _items(plan["features"], 1, 1)
    _fields(feature, {"name", "scale"})
    name, scale = _id(feature["name"]), _num(feature["scale"])
    if scale <= 0:
        raise ValueError("process scale must be positive")
    grid = []
    indices = defaultdict(list)
    for row in _items(plan["grid"], 1, 512):
        _fields(row, {"branch", "voltage"})
        branch, voltage = _id(row["branch"]), _num(row["voltage"])
        indices[branch].append(len(grid))
        grid.append((branch, voltage))
    if len(set(grid)) != len(grid):
        raise ValueError("duplicate branch/voltage coordinate")

    rows = _rows(train, 1, len(grid), (scale,), True)
    if len(grid) * len(rows) > MAX_COORDINATE_DEVICE_PAIRS:
        raise ValueError("training coordinate budget exceeded")
    branches = []
    for branch, positions in indices.items():
        matrix = [[Fraction(0) for _ in range(5)] for _ in range(4)]
        support, ndev, npairs = set(), 0, 0
        for device in sorted(rows):
            (x,), response = rows[device]
            seen = [(grid[i][1], response[i]) for i in positions if response[i] is not None]
            if not seen:
                continue
            ndev += 1
            npairs += len(seen)
            for voltage, y in seen:
                support.add((x, voltage))
                a = _basis(x, voltage)
                for i, ai in enumerate(a):
                    for j, aj in enumerate((*a, y)):
                        matrix[i][j] = _budget(matrix[i][j] + ai * aj / len(seen))
        coefficients = _solve(matrix)
        branches.append(BranchFit(branch, coefficients, _hull(support), ndev, npairs))
    return FittedBasis(name, scale, tuple(grid), tuple(branches), frozenset(rows))


def project(artifact, queries):
    """Project features only; no refit or held response lookup."""
    rows = _rows(queries, 1, len(artifact.grid), (artifact.scale,), False)
    if artifact.training_ids & rows.keys():
        raise ValueError("query and training canonical device overlap")
    by_name = {b.branch: b for b in artifact.branches}
    if len(rows) * sum(max(1, len(by_name[b].hull)) for b, _ in artifact.grid) > MAX_HULL_CHECKS:
        raise ValueError("query hull arithmetic budget exceeded")
    reports = []
    for device, ((x,), _) in sorted(rows.items()):
        curve, states = [], []
        for branch, voltage in artifact.grid:
            model = by_name[branch]
            if model.coefficients is None:
                val, state = None, "RANK_DEFICIENT"
            elif not _inside(model.hull, (x, voltage)):
                val, state = None, "OUTSIDE_OBSERVED_DESIGN_HULL"
            else:
                val = str(_sum(c * v for c, v in zip(model.coefficients, _basis(x, voltage), strict=True)))
                state = "PREDICTED"
            curve.append(val)
            states.append(state)
        reports.append({"device_id": device, "curve": curve, "status_by_coordinate": states})
    return reports


def predict(plan, train, queries):
    artifact = fit(plan, train)
    curves = project(artifact, queries)
    return {
        "scope": "SHARED_BILINEAR_PER_BRANCH_EQUAL_DEVICE_WEIGHT_NO_EXTRAPOLATION",
        "features": [{"name": artifact.feature_name, "scale": str(artifact.scale)}],
        "grid": [{"branch": b, "voltage": str(v)} for b, v in artifact.grid],
        "basis": ["intercept", "scaled_process", "voltage", "scaled_process_x_voltage"],
        "models": [
            {"branch": model.branch,
             "coefficients": None if model.coefficients is None else list(map(str, model.coefficients)),
             "state": "RANK_DEFICIENT" if model.coefficients is None else "FIT",
             "design_hull": [list(map(str, p)) for p in model.hull],
             "observed_devices": model.observed_devices, "observed_pairs": model.observed_pairs}
            for model in artifact.branches
        ],
        "curves": curves,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    names = ("plan", "train", "queries")
    for name in names:
        p.add_argument(name, type=Path)
        p.add_argument(f"--expected-{name}-sha256", required=True)
    args = p.parse_args(argv)
    try:
        pins = {name + "_sha256": getattr(args, "expected_" + name + "_sha256") for name in names}
        result = {**predict(*[_pinned(getattr(args, n), pins[n + "_sha256"]) for n in names]), **pins}
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        p.exit(2, f"shared branch basis unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
