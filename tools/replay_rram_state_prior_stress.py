#!/usr/bin/env python3
"""Deterministic synthetic control for signed-dose vs. finite-state history."""
import json
import numpy as np

TRAIN = (-2, -1, 0, 1, 2)
HELD = (-4, -3, 3, 4)
GRID = (0.25, 0.5, 0.75, 1.0)
_ARMS = ("additive", "bounded")


def _state(commands, arm):
    z = 0.5
    for u in commands:
        z += u
        if arm == "bounded":
            z = min(1., max(0., z))
    return z


def _features(recipe, v, commands, arm):
    # Exactly the same inputs and dimensionality; only assumed state changes.
    z = _state(commands, arm)
    return (v, v * recipe, v * z, v * z * recipe)


def _truth(recipe, v, commands, shape):
    # Independent smooth sensor response not a linear fitting-head equation.
    # The source-state dynamics are deliberately either saturating or wide.
    s = _state(commands, "bounded" if shape == "rail_active" else "additive")
    return (v * (1.7 + 0.04 * recipe + 2.8 * np.tanh(s + 0.02 * recipe))
            + 0.02 * v**3 * (1 + s**2))


def _unit_rows(groups, ablated=False):
    for recipe in groups:
        if groups == TRAIN:
            p = 0.09 + 0.01 * recipe
            pulses = ((p, p), (-p, -p), (p, -p), (-p, p))
        else:
            p = 0.68 + 0.025 * abs(recipe)
            if ablated:
                p = 0.20 + 0.01 * abs(recipe)
            pulses = ((p, -p), (-p, p))
        for index, commands in enumerate(pulses):
            for v in GRID:
                yield recipe, index, commands, v


def replay():
    train = list(_unit_rows(TRAIN))
    active = list(_unit_rows(HELD))
    interior = list(_unit_rows(HELD, ablated=True))
    y = np.array([_truth(g, v, u, "rail_active") for g, _, u, v in train])
    # Both worlds agree on the entire training roster before any fit.
    if not np.array_equal(y, [_truth(g, v, u, "wide_rail") for g, _, u, v in train]):
        raise AssertionError("training worlds differ")
    coef = {}
    fit_error = {}
    for arm in _ARMS:
        x = np.array([_features(g, v, u, arm) for g, _, u, v in train])
        coef[arm], _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        if rank != x.shape[1]:
            raise AssertionError("training regression is rank deficient")
        fit_error[arm] = float(np.mean(np.abs(x @ coef[arm] - y)))
    scores = {}
    for regime, rows, shape in (("active_rail", active, "rail_active"),
                                ("wide_rail", active, "wide_rail"),
                                ("interior_control", interior, "rail_active")):
        scored = {}
        for arm in _ARMS:
            by_unit = {}
            for g, j, u, v in rows:
                pred = float(np.dot(_features(g, v, u, arm), coef[arm]))
                by_unit.setdefault((g, j), []).append(abs(pred - _truth(g, v, u, shape)))
            by_recipe = [float(np.mean([np.mean(vals) for (h, _), vals in by_unit.items()
                                       if h == g])) for g in HELD]
            scored[arm] = {"mae": float(np.mean(by_recipe)), "mae_by_recipe": by_recipe}
        scores[regime] = scored
    return {"scope": "synthetic_history_ablation_not_a_model_brand_comparison",
            "train_recipe_count": len(TRAIN), "held_recipe_count": len(HELD),
            "train_device_count": len(train) // len(GRID),
            "held_devices_per_regime": len(active) // len(GRID),
            "fit_mae": fit_error, "held": scores}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True, allow_nan=False))
