#!/usr/bin/env python3
"""Predict two fixed geometric hypotheses on identical signed I–V support.

p=0 averages observed currents, one response per training device and grid
coordinate. p=1 first divides each current by its nominal relative electrode
area (diameter/reference)^2, averages those normalized currents equally by
device, and scales by the query area. This is equal weighting in normalized
units, not least squares in raw amperes for p=1. Neither arm uses query labels.

Coordinates without enough observed training devices or without any observed
training response at the query diameter are null in both arms. This is a
same-diameter-support comparison; no geometry extrapolation or material
mechanism is inferred. Optional frozen floors additionally require multiple
observed training devices at the query diameter or multiple observed diameter
levels at the coordinate. These are support counts, not calibration or evidence
for either law. Canonical IDs must be validated physically upstream.
"""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from .audit_trace_split_digests import read_bounded
    from .predict_curve_masked_ridge import _budget, _fields, _id, _items, _num, PIN
else:
    from audit_paired_current_dwell import unique_fields
    from audit_trace_split_digests import read_bounded
    from predict_curve_masked_ridge import _budget, _fields, _id, _items, _num, PIN


MAX_CELLS = 262144


def _positive(d):
    d = _num(d)
    if d <= 0:
        raise ValueError("require positive nominal diameter")
    return d


def _parse_rows(document, width, allowed, training):
    _fields(document, {"rows"})
    accepted = {}
    for row in _items(document["rows"], 1, 2048):
        fields = {"device_id", "diameter_um"}
        _fields(row, fields | {"y"} if training else fields)
        identity = _id(row["device_id"])
        if identity in accepted:
            raise ValueError("duplicate canonical device")
        diameter = _positive(row["diameter_um"])
        if diameter not in allowed:
            raise ValueError("nominal diameter not in frozen design")
        response = (tuple(None if v is None else _num(v)
                          for v in _items(row["y"], width, width)) if training else ())
        accepted[identity] = (diameter, response)
    return accepted


def predict(plan, train, queries):
    required = {"grid", "diameter_um", "reference_diameter_um", "min_devices"}
    extra = {"min_same_diameter_devices", "min_distinct_diameters"}
    if not isinstance(plan, dict) or not required <= plan.keys() <= required | extra:
        raise ValueError("invalid area support plan fields")
    diameters = [_positive(d) for d in _items(plan["diameter_um"], 1, 64)]
    if len(set(diameters)) != len(diameters):
        raise ValueError("duplicate exact nominal diameter")
    ref = _positive(plan["reference_diameter_um"])
    if ref not in diameters:
        raise ValueError("reference diameter not in frozen design")
    areas = {d: _budget((d / ref) ** 2) for d in diameters}
    minimum = plan["min_devices"]
    if type(minimum) is not int or not 1 <= minimum <= 2048:
        raise ValueError("require a positive minimum training-device count")
    local_min = plan.get("min_same_diameter_devices", 1)
    diversity_min = plan.get("min_distinct_diameters", 1)
    if type(local_min) is not int or not 1 <= local_min <= 2048:
        raise ValueError("invalid minimum same-diameter training-device count")
    if type(diversity_min) is not int or not 1 <= diversity_min <= len(diameters):
        raise ValueError("invalid minimum observed diameter-level count")
    explicit_support = bool(extra & plan.keys())
    grid = []
    for p in _items(plan["grid"], 1, 512):
        _fields(p, {"branch", "voltage"})
        grid.append((_id(p["branch"]), _num(p["voltage"])))
    if len(grid) != len(set(grid)):
        raise ValueError("duplicate exact branch/voltage coordinate")
    train_rows = _parse_rows(train, len(grid), areas, True)
    held_rows = _parse_rows(queries, len(grid), areas, False)
    if train_rows.keys() & held_rows.keys():
        raise ValueError("query and training canonical device overlap")
    if len(grid) * (len(train_rows) + len(held_rows)) > MAX_CELLS:
        raise ValueError("area baseline computation budget exceeded")

    counts = [0] * len(grid)
    seen = [Counter() for _ in grid]
    zero = [Fraction() for _ in grid]
    one = zero.copy()
    # A deterministic canonical traversal also makes budget outcomes invariant
    # to source row ordering.
    for identity in sorted(train_rows):
        d, y = train_rows[identity]
        for j, current in enumerate(y):
            if current is not None:
                counts[j] += 1
                seen[j][d] += 1
                zero[j] = _budget(zero[j] + current)
                one[j] = _budget(one[j] + _budget(current / areas[d]))

    out = []
    for identity in sorted(held_rows):
        d = held_rows[identity][0]
        free, scaled = [], []
        for count, local, s0, s1 in zip(counts, seen, zero, one, strict=True):
            if count >= minimum and local[d] >= local_min and len(local) >= diversity_min:
                free.append(str(_budget(s0 / count)))
                scaled.append(str(_budget((s1 / count) * areas[d])))
            else:
                free.append(None)
                scaled.append(None)
        row = {"device_id": identity, "diameter_um": str(d),
               "area_free": free, "area_law": scaled}
        if explicit_support:
            row["observed_same_diameter_devices"] = [levels[d] for levels in seen]
        out.append(row)

    result = {"scope": "FIXED_NOMINAL_AREA_HYPOTHESES_ON_COMMON_TRAIN_SUPPORT",
              "grid": [{"branch": b, "voltage": str(v)} for b, v in grid],
              "observed_training_devices": counts, "curves": out}
    if explicit_support:
        result.update(min_same_diameter_devices=local_min,
                      min_distinct_diameters=diversity_min,
                      observed_distinct_diameters=[len(levels) for levels in seen])
    return result


def _pinned(path, expected):
    if not PIN.fullmatch(expected):
        raise ValueError("require lowercase SHA-256")
    data = read_bounded(path)
    if sha256(data).hexdigest() != expected:
        raise ValueError("input SHA-256 mismatch")
    return json.loads(data, object_pairs_hook=unique_fields)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    names = ("plan", "train", "queries")
    for name in names:
        ap.add_argument(name, type=Path)
        ap.add_argument(f"--expected-{name}-sha256", required=True)
    args = ap.parse_args(argv)
    try:
        pins = [getattr(args, f"expected_{name}_sha256") for name in names]
        result = predict(*(_pinned(getattr(args, name), pin)
                           for name, pin in zip(names, pins, strict=True)))
        result["input_sha256"] = dict(zip(names, pins, strict=True))
    except (OSError, ValueError, RecursionError) as exc:
        ap.exit(2, f"{ap.prog}: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
