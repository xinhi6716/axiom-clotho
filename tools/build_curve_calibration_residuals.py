#!/usr/bin/env python3
"""Join frozen calibration predictions to calibration-only measurements.

Plan: {alpha, level, support: [[branch, voltage], ...],
       calibration_devices: [device, ...], query_device}.
Frozen: {calibration_predictions: [[device, level, branch, voltage, current], ...],
         query: {device, level, predictions: [[branch, voltage, current], ...]}}.
Measured: {rows: [[device, level, branch, voltage, current], ...]}.

Use the exact canonical device/level/branch/voltage key. A missing or null
required prediction/measurement produces a null residual; the conformal fit
can then report HOLD rather than quietly changing its grid or denominator.
Currents are signed amperes and residual = measured minus predicted.
Stdout is directly accepted by fit_held_device_curve_error_band.py. The
supplied byte pins do not establish causal order, physical device genealogy,
exchangeability, calibration independence, or that the fit was leakage-free.
Freeze the physical roles, predictor, predictions and support upstream.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _pinned
    from .fit_held_device_curve_error_band import (
        MAX_BYTES, MAX_ROWS, exact, fields, identifier, maybe_exact, point, rows,
    )
else:
    from evaluate_curve_population_contrast import _pinned
    from fit_held_device_curve_error_band import (
        MAX_BYTES, MAX_ROWS, exact, fields, identifier, maybe_exact, point, rows,
    )


def build(plan, frozen, measured):
    fields(plan, {"alpha", "level", "support", "calibration_devices", "query_device"})
    fields(frozen, {"calibration_predictions", "query"})
    fields(measured, {"rows"})
    alpha = exact(plan["alpha"])
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    level = identifier(plan["level"])
    grid_raw = rows(plan["support"], MAX_ROWS, 2, minimum=1)
    grid = {point(*p) for p in grid_raw}
    if len(grid) != len(grid_raw):
        raise ValueError("duplicate canonical support point")
    dev_raw = rows(plan["calibration_devices"], MAX_ROWS, minimum=1)
    devices = {identifier(d) for d in dev_raw}
    if len(devices) != len(dev_raw):
        raise ValueError("duplicate calibration device")
    if len(devices) * len(grid) > MAX_ROWS:
        raise ValueError("calibration roster grid exceeds row budget")
    query_device = identifier(plan["query_device"])
    if query_device in devices:
        raise ValueError("query device overlaps calibration roster")

    def calibration_index(data):
        out = {}
        for raw_device, raw_level, branch, voltage, current in rows(data, MAX_ROWS, 5):
            device = identifier(raw_device)
            row_level = identifier(raw_level)
            p = point(branch, voltage)
            if device not in devices or row_level != level or p not in grid:
                raise ValueError("row outside frozen calibration device, level or support")
            key = (device, *p)
            if key in out:
                raise ValueError("duplicate canonical calibration point")
            out[key] = maybe_exact(current)
        return out

    predicted = calibration_index(frozen["calibration_predictions"])
    observed = calibration_index(measured["rows"])
    q = frozen["query"]
    fields(q, {"device", "level", "predictions"})
    if (identifier(q["device"]), identifier(q["level"])) != (query_device, level):
        raise ValueError("query identity or level differs from plan")
    query = {}
    for branch, voltage, current in rows(q["predictions"], MAX_ROWS, 3):
        p = point(branch, voltage)
        if p not in grid or p in query:
            raise ValueError("unexpected or duplicate canonical query point")
        query[p] = maybe_exact(current)

    def serial(cur):
        if cur is None:
            return None
        value = str(cur)
        exact(value)  # Generated values must fit the downstream arithmetic/parser budget.
        return value

    ordered_grid = sorted(grid)
    ordered_devices = sorted(devices)
    resid = []
    for device in ordered_devices:
        for branch, voltage in ordered_grid:
            key = (device, branch, voltage)
            got, guess = observed.get(key), predicted.get(key)
            value = None if got is None or guess is None else serial(got - guess)
            resid.append([device, level, branch, serial(voltage), value])
    return {
        "alpha": serial(alpha), "level": level,
        "support": [[branch, serial(voltage)] for branch, voltage in ordered_grid],
        "calibration_devices": ordered_devices,
        "calibration_rows": resid,
        "query": {
            "device": query_device, "level": level,
            "predictions": [[branch, serial(voltage), serial(query.get((branch, voltage)))]
                            for branch, voltage in ordered_grid],
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("plan", "frozen", "measured")
    for name in names:
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        payload = build(*(_pinned(getattr(args, name), getattr(args, f"expected_{name}_sha256"))
                          for name in names))
        out = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        if len(out) + 1 > MAX_BYTES:
            raise ValueError("output exceeds downstream JSON byte budget")
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
