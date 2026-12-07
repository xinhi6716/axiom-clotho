"""Conservative fitted support for portable I–V residual prediction.

Only caller-frozen feature cells, exact branch/voltage knots, and eligibility
bits are returned. One witness per distinct process must independently cover
the entire closed box, with its own branch support. Different devices in the
same process cannot be stitched into a witness. This guarantees a subset of
the empirical training gate at the certified coordinates, not accuracy,
confidentiality, differential privacy, or safety under mechanism shift.
"""
from bisect import bisect_right

if __package__:
    from .iv_residual_support_gate import (
        _id, _num, _object, _parse_known, _positive, _seq, _MAX_DEVICES,
        _MAX_FEATURES, _MAX_QUERIES,
    )
else:
    from iv_residual_support_gate import (
        _id, _num, _object, _parse_known, _positive, _seq, _MAX_DEVICES,
        _MAX_FEATURES, _MAX_QUERIES,
    )

SCHEMA = "clotho.iv_portable_support_certificate.v1"
MAX_CELLS = 512
MAX_KNOTS = 12_000
MAX_MASK = 200_000
MAX_WORK = 12_000_000


def _design(cells, grid):
    parsed = []
    for cell in _seq(cells, 1, MAX_CELLS):
        box = []
        for interval in _seq(cell, 1, _MAX_FEATURES):
            lo, hi = map(_num, _seq(interval, 2, 2))
            if lo > hi:
                raise ValueError("cell intervals must be ordered")
            box.append((lo, hi))
        if parsed and len(box) != len(parsed[0]):
            raise ValueError("cell feature widths disagree")
        parsed.append(tuple(box))
    if len(set(parsed)) != len(parsed):
        raise ValueError("duplicate frozen feature cell")
    knots = []
    for row in _seq(grid, 1, MAX_KNOTS):
        _object(row, ("branch", "voltage"))
        knots.append((_id(row["branch"]), _num(row["voltage"])))
    if len(set(knots)) != len(knots):
        raise ValueError("duplicate frozen branch/voltage knot")
    if len(parsed) * len(knots) > MAX_MASK:
        raise ValueError("certificate mask budget exceeded")
    return parsed, knots


def _decode(state):
    _object(state, ("schema_version", "cells", "grid", "eligible"))
    if state["schema_version"] != SCHEMA:
        raise ValueError("unknown portable support schema")
    cells, knots = _design(state["cells"], state["grid"])
    mask = _seq(state["eligible"], len(cells), len(cells))
    for row in mask:
        if any(type(x) is not bool for x in _seq(row, len(knots), len(knots))):
            raise ValueError("certificate mask entries must be boolean")
    return cells, knots, mask


def validate_certificate(state):
    """Validate only portable state structure, not training evidence or origin."""
    _decode(state)
    return state


def certify(plan, known):
    """Compile a fixed design and private training gate into an eligibility mask."""
    _object(plan, ("feature_scales", "radius", "min_processes", "cells", "grid"))
    cells, knots = _design(plan["cells"], plan["grid"])
    width = len(cells[0])
    scales = tuple(map(_positive, _seq(plan["feature_scales"], width, width)))
    radius = _positive(plan["radius"])
    need = plan["min_processes"]
    if type(need) is not int or not 1 <= need <= _MAX_DEVICES:
        raise ValueError("invalid minimum distinct process count")
    n = len(_seq(known, 0, _MAX_DEVICES))
    if len(cells) * n * (width + len(knots)) > MAX_WORK:
        raise ValueError("certificate fitting budget exceeded")
    rows, _ = _parse_known(known, width) if n else ([], set())
    marginals = [(min(col), max(col)) for col in zip(*(row[1] for row in rows))]
    tolerance = tuple(s * radius for s in scales)
    mask = []
    for cell in cells:
        qualifies = bool(rows) and all(a <= lo <= hi <= z
                            for (lo, hi), (a, z) in zip(cell, marginals))
        witnesses = [(process, branches) for process, near, branches in rows
                     if qualifies and all(max(abs(lo-x), abs(hi-x)) <= t
                                      for (lo, hi), x, t in zip(cell, near, tolerance))]
        found = []
        for branch, v in knots:
            processes = set()
            for process, branches in witnesses:
                if process in processes or branch not in branches:
                    continue
                lows, highs = branches[branch]
                index = bisect_right(lows, v) - 1
                if index >= 0 and v <= highs[index]:
                    processes.add(process)
                    if len(processes) >= need:
                        break
            found.append(len(processes) >= need)
        mask.append(found)
    return {
        "schema_version": SCHEMA,
        "cells": [[[lo, hi] for lo, hi in cell] for cell in cells],
        "grid": [{"branch": branch, "voltage": v} for branch, v in knots],
        "eligible": mask,
    }


def query_certificate(state, queries):
    """Evaluate this certificate without training rows, outcomes, or fitting."""
    cells, knots, mask = _decode(state)
    width = len(cells[0])
    if len(_seq(queries, 1, _MAX_QUERIES)) * len(cells) * width > MAX_WORK:
        raise ValueError("certificate inference budget exceeded")
    lookup = {k: i for i, k in enumerate(knots)}
    seen, per_device, out = set(), {}, []
    for row in queries:
        _object(row, ("device_id", "branch_id", "voltage_v", "features"))
        device, branch, voltage = _id(row["device_id"]), _id(row["branch_id"]), _num(row["voltage_v"])
        features = tuple(map(_num, _seq(row["features"], width, width)))
        key = device, branch, voltage
        if key in seen or per_device.setdefault(device, features) != features:
            raise ValueError("duplicate knot or inconsistent query features")
        seen.add(key)
        if (branch, voltage) not in lookup:
            reason = "OUTSIDE_FROZEN_GRID"
        else:
            k = lookup[(branch, voltage)]
            present = [i for i, cell in enumerate(cells)
                       if all(lo <= x <= hi for (lo, hi), x in zip(cell, features))]
            reason = ("SUPPORTED" if any(mask[i][k] for i in present) else
                      "UNCERTIFIED_CELL_KNOT" if present else "OUTSIDE_FROZEN_CELLS")
        out.append({"device_id": device, "branch_id": branch, "voltage_v": voltage,
                    "eligible": reason == "SUPPORTED", "reason": reason})
    return out
