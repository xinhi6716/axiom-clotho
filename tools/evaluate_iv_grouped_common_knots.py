#!/usr/bin/env python3
"""Compare signed I–V predictions at identical enrolled measured knots.

One knot is (device_id, branch_id, voltage_v) using exact binary64 voltage
equality (+0 and -0 are the same). Never interpolate, extrapolate, or substitute
commanded voltage for measured voltage. The input must use one branch ID per
sweep/trace being scored; if repeated visits cannot be distinguished, this
tool rejects duplicate knots rather than collapsing them. The evaluator sees
outcomes and is not a source of features, splits, or tuning decisions.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

MAX_ROWS = 500_000
MAX_ARMS = 32
MAX_BYTES = 64 * 1024 * 1024
TRUTH_FIELDS = {"device_id", "process_id", "branch_id", "voltage_v", "current_a"}
PRED_FIELDS = {"arm", "device_id", "branch_id", "voltage_v", "current_a"}
CLI_FIELDS = {"rows", "truth", "arms", "current_scale_a", "exact_same_support"}


def _fields(obj, keys):
    if type(obj) is not dict or obj.keys() != keys:
        raise ValueError(f"expected fields {', '.join(sorted(keys))}")


def _unique_fields(items):
    out = dict(items)
    if len(items) != len(out):
        raise ValueError("duplicate JSON field")
    return out


def _id(value):
    if (
        type(value) is not str
        or not 0 < len(value) <= 128
        or not value.isprintable()
        or value != value.strip()
    ):
        raise ValueError("expected a clean bounded identifier")
    return value


def _float(value):
    if type(value) not in (int, float):
        raise ValueError("expected a finite numeric value")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("number outside binary64 range") from exc
    if not math.isfinite(result) or (type(value) is int and int(result) != value):
        raise ValueError("expected a finite binary64 numeric value")
    return result


def _signed_asinh(value, scale):
    ratio = value / scale
    if math.isfinite(ratio):
        return math.asinh(ratio)
    # Overflow only implies an extremely large ratio. At this magnitude the
    # relative correction to asinh(x) = log(2*x) is below binary64 resolution.
    magnitude = math.log(abs(value)) - math.log(scale) + math.log(2)
    return math.copysign(magnitude, value)


def _key(row):
    return _id(row["device_id"]), _id(row["branch_id"]), _float(row["voltage_v"])


def _ledgers(counts, n):
    return {"knots": n, "branches": len(counts[0]), "devices": len(counts[1]), "processes": len(counts[2])}


def _groups(keys, owners):
    branch = {(device, name) for device, name, _ in keys}
    device = {device for device, _ in branch}
    return branch, device, {owners[dev] for dev in device}


def _average(values):
    return math.fsum(values) / len(values)


def _mean_arms(children, arms):
    if not children:
        return None
    return {arm: _average([child[arm] for child in children]) for arm in arms}


def evaluate(rows, truth, arms, current_scale_a, exact_same_support=False):
    """Return coverage and process-balanced macro MAE on the same exact knots.

    Pass the full declared enrolled measured truth, even if an arm abstains.
    Common mode drops a knot from *all* arms if any arm abstains. It scores
    surviving knots equally within a branch, then branches equally within a
    device, devices equally within a process, and processes equally. When
    support is incomplete this does not estimate the enrolled-cohort error.
    """
    if type(exact_same_support) is not bool:
        raise ValueError("exact_same_support must be boolean")
    if type(arms) is not list or not 2 <= len(arms) <= MAX_ARMS:
        raise ValueError("expected at least two arms in a bounded list")
    arms = sorted(_id(arm) for arm in arms)
    if len(set(arms)) != len(arms):
        raise ValueError("duplicate arm")
    if type(truth) is not list or not 0 < len(truth) <= MAX_ROWS:
        raise ValueError("expected nonempty bounded truth list")
    if type(rows) is not list or not 0 <= len(rows) <= MAX_ROWS:
        raise ValueError("expected bounded prediction list")
    scale = _float(current_scale_a)
    if scale <= 0:
        raise ValueError("current_scale_a must be positive")

    observed, owners = {}, {}
    for row in truth:
        _fields(row, TRUTH_FIELDS)
        key = _key(row)
        if key in observed:
            raise ValueError("duplicate measured knot")
        process = _id(row["process_id"])
        if owners.setdefault(key[0], process) != process:
            raise ValueError("device cannot belong to multiple processes")
        observed[key] = _signed_asinh(_float(row["current_a"]), scale)
    predicted = {arm: {} for arm in arms}
    for row in rows:
        _fields(row, PRED_FIELDS)
        name = _id(row["arm"])
        key = _key(row)
        if name not in predicted:
            raise ValueError("prediction uses undeclared arm")
        if key not in observed:
            raise ValueError("prediction outside enrolled measured knots")
        arm = predicted[name]
        if key in arm:
            raise ValueError("duplicate prediction knot")
        current = row["current_a"]
        arm[key] = None if current is None else _signed_asinh(_float(current), scale)

    valid = {arm: {key for key, value in entries.items() if value is not None}
             for arm, entries in predicted.items()}
    common = set.intersection(*valid.values())
    enrolled_groups, common_groups = _groups(observed, owners), _groups(common, owners)
    full = len(common) == len(observed)
    score = bool(common) and (full or not exact_same_support)
    support_by_arm = {}
    for arm, keys in valid.items():
        support_by_arm[arm] = {
            **_ledgers(_groups(keys, owners), len(keys)),
            "missing_rows": len(observed) - len(predicted[arm]),
            "explicit_abstentions": len(predicted[arm]) - len(keys),
        }

    enrolled_knots = Counter((device, branch) for device, branch, _ in observed)
    common_knots = Counter((device, branch) for device, branch, _ in common)
    by_branch, by_device, by_process = {}, {}, {}
    branch_losses = {key: {arm: [] for arm in arms} for key in common_groups[0]} if score else {}
    if score:
        for key in sorted(common):
            for arm in arms:
                branch_losses[key[:2]][arm].append(abs(predicted[arm][key] - observed[key]))
    branches_by_device = {}
    for device, name in sorted(enrolled_groups[0]):
        key = device, name
        losses = branch_losses.get(key)
        branch_score = {arm: _average(losses[arm]) for arm in arms} if losses else None
        by_branch.setdefault(device, {})[name] = {
            "enrolled_knots": enrolled_knots[key],
            "common_knots": common_knots[key],
            "mae_by_arm": branch_score,
        }
        if branch_score is not None:
            branches_by_device.setdefault(device, []).append(branch_score)
    devices_by_process = {}
    enrolled_devices_by_process = Counter(owners.values())
    common_devices_by_process = Counter(owners[d] for d in common_groups[1])
    for dev in sorted(owners):
        process = owners[dev]
        device_score = _mean_arms(branches_by_device.get(dev, []), arms)
        branches = by_branch[dev]
        by_device[dev] = {
            "process_id": process,
            "enrolled_branches": len(branches),
            "common_branches": sum(bool(branch["common_knots"]) for branch in branches.values()),
            "mae_by_arm": device_score,
            "branches": branches,
        }
        if device_score is not None:
            devices_by_process.setdefault(process, []).append(device_score)
    for process in sorted(enrolled_groups[2]):
        by_process[process] = {
            "enrolled_devices": enrolled_devices_by_process[process],
            "common_devices": common_devices_by_process[process],
            "mae_by_arm": _mean_arms(devices_by_process.get(process, []), arms),
        }
    return {
        "status": "PASS" if score else "HOLD",
        "reason": None if score else (
            "NO_COMMON_KNOTS" if not common else "INCOMPLETE_ENROLLED_SUPPORT"
        ),
        "scope": (
            "FULL_ENROLLED_EXACT_KNOTS" if full else "COMMON_ONLY_EXACT_KNOTS"
        ) if score else "NONE",
        "current_scale_a": scale,
        "coverage": {
            "enrolled": _ledgers(enrolled_groups, len(observed)),
            "by_arm": support_by_arm,
            "common": _ledgers(common_groups, len(common)),
        },
        "macro_asinh_mae_by_arm": _mean_arms(
            [value["mae_by_arm"] for value in by_process.values() if value["mae_by_arm"] is not None], arms
        ),
        "processes": by_process,
        "devices": by_device,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.input.open("rb") as source:
            raw = source.read(MAX_BYTES + 1)
        if not 0 < len(raw) <= MAX_BYTES:
            raise ValueError("input JSON must be nonempty and bounded")
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
        _fields(doc, CLI_FIELDS)
        result = evaluate(**doc)
    except (OSError, ValueError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
