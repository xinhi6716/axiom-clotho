#!/usr/bin/env python3
"""Choose a physics-residual weight using only sealed inner-validation evidence.

Freeze the outer training device→process roster, outer held device IDs, exact
inner knots and selection thresholds before producing evidence. Each row gives
baseline and truth in the same signed asinh current coordinate. A true support
gate permits a finite residual in that coordinate, already clipped exactly as
in deployment; a false gate requires null and leaves the backbone unchanged
for every weight. Do not use final held labels. This tool validates membership
and paired support, not whether claimed upstream fold fits actually happened;
the caller must establish the doubly nested training/selection ancestry.

Score knots equally within branch, branches within device, devices within
process, then processes equally. Require a strictly better mean than the
backbone, the frozen minimum gain, and maximum absolute error *increase*
allowed on each inner process. No claim is made about future error or coverage.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

MAX_ROWS = 200_000
MAX_DEVICES = 4096
MAX_LAMBDAS = 33
MAX_WORK = 2_000_000
MAX_FILE_BYTES = 64_000_000
# Signed asinh of any ratio of finite binary64 currents/scales has magnitude
# below 1,500. This wider cap permits externally clipped residuals and also
# keeps additions, absolute losses and accumulation safely finite.
MAX_ABS = 1_000_000
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
SHA = re.compile(r"[a-f0-9]{64}")
KEY_FIELDS = {"device_id", "branch_id", "voltage_v"}
ROW_FIELDS = KEY_FIELDS | {"baseline_asinh", "truth_asinh", "residual_asinh", "gate"}
PLAN_FIELDS = {"lambdas", "min_macro_improvement", "max_group_harm", "min_groups",
               "outer_train_roster", "outer_held_device_ids", "knots"}


def _fields(obj, expected):
    if type(obj) is not dict or set(obj) != expected:
        raise ValueError("unexpected or missing field")


def _array(value, lower, upper):
    if type(value) is not list or not lower <= len(value) <= upper:
        raise ValueError("unexpected or oversized list")
    return value


def _id(value):
    if type(value) is not str or not ID.fullmatch(value):
        raise ValueError("expected a canonical identifier")
    return value


def _num(value):
    if type(value) not in (float, int) or abs(value) > MAX_ABS or not math.isfinite(value):
        raise ValueError("expected bounded finite number")
    return float(value)


def _key(row):
    return (_id(row["device_id"]), _id(row["branch_id"]), _num(row["voltage_v"]))


def _mean(values):
    return math.fsum(values) / len(values)


def _validate(plan, rows):
    _fields(plan, PLAN_FIELDS)
    values = [_num(w) for w in _array(plan["lambdas"], 1, MAX_LAMBDAS)]
    if values[0] != 0 or values[-1] > 1 or any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError("weights must be unique, ascending, begin at zero and lie in [0, 1]")
    weights = [0.0, *values[1:]]
    gain, harm = _num(plan["min_macro_improvement"]), _num(plan["max_group_harm"])
    minimum = plan["min_groups"]
    if gain < 0 or harm < 0 or type(minimum) is not int or not 2 <= minimum <= MAX_DEVICES:
        raise ValueError("invalid gain, harm or minimum-group policy")
    owner = {}
    for item in _array(plan["outer_train_roster"], 1, MAX_DEVICES):
        _fields(item, {"device_id", "process_id"})
        d, p = _id(item["device_id"]), _id(item["process_id"])
        if d in owner:
            raise ValueError("duplicate frozen outer-train device")
        owner[d] = p
    held = [_id(d) for d in _array(plan["outer_held_device_ids"], 1, MAX_DEVICES)]
    if len(set(held)) != len(held) or set(held) & owner.keys():
        raise ValueError("outer-held enrollment duplicates or overlaps outer training")
    knots = set()
    for row in _array(plan["knots"], 1, MAX_ROWS):
        _fields(row, KEY_FIELDS)
        key = _key(row)
        if key[0] not in owner or key in knots:
            raise ValueError("duplicate or off-roster frozen inner knot")
        knots.add(key)
    if {d for d, _, _ in knots} != owner.keys():
        raise ValueError("every frozen outer-train device must have an enrolled inner knot")
    if len(knots) * len(weights) > MAX_WORK:
        raise ValueError("selection compute budget exceeded")
    found = {}
    for row in _array(rows, 0, MAX_ROWS):
        _fields(row, ROW_FIELDS)
        key = _key(row)
        if key not in knots or key in found:
            raise ValueError("duplicate or off-roster inner validation evidence")
        gate = row["gate"]
        if type(gate) is not bool:
            raise ValueError("gate must be a boolean")
        residual = row["residual_asinh"]
        if not gate and residual is not None:
            raise ValueError("disabled residual gate requires explicit null")
        if gate:
            residual = _num(residual)
        found[key] = (_num(row["baseline_asinh"]), _num(row["truth_asinh"]), residual)
    return weights, gain, harm, minimum, owner, knots, found


def _group_losses(weights, owner, found):
    branches = defaultdict(list)
    for (d, b, v), (backbone, truth, correction) in sorted(found.items()):
        branches[d, b].append([
            abs(backbone - truth) if w == 0 or correction is None else
            abs((backbone + w * correction) - truth)
            for w in weights
        ])
    devices = defaultdict(list)
    for (d, b), knot_losses in branches.items():
        devices[d].append([_mean(list(losses)) for losses in zip(*knot_losses)])
    groups = defaultdict(list)
    for d, branch_losses in devices.items():
        groups[owner[d]].append([_mean(list(losses)) for losses in zip(*branch_losses)])
    return {p: [_mean(list(losses)) for losses in zip(*ds)] for p, ds in sorted(groups.items())}


def select(plan, rows):
    """Return a nested-training selection; incompleteness never removes a hard row."""
    weights, gain, harm, minimum, owner, knots, found = _validate(plan, rows)
    enabled = [key for key, (_, _, correction) in found.items() if correction is not None]
    n_groups = len(set(owner.values()))
    active_groups = len({owner[d] for d, _, _ in enabled})
    result = {"schema": "clotho.iv_residual_shrinkage_selection.v1", "lambda": 0.0,
              "coverage": {"enrolled_knots": len(knots), "paired_knots": len(found),
                           "enabled_knots": len(enabled), "enrolled_devices": len(owner),
                           "enrolled_groups": n_groups, "enabled_groups": active_groups},
              "status": None, "candidates": []}
    for hold, reason in [
        (len(knots) != len(found), "BASELINE_ONLY_INCOMPLETE_SUPPORT"),
        (n_groups < minimum, "BASELINE_ONLY_INSUFFICIENT_GROUPS"),
        (active_groups < minimum, "BASELINE_ONLY_INSUFFICIENT_ENABLED_GROUPS"),
    ]:
        if hold:
            return dict(result, status=reason)
    group_losses = _group_losses(weights, owner, found)
    macro = [_mean(list(losses)) for losses in zip(*group_losses.values())]
    for i, weight in enumerate(weights):
        deltas = {p: v[i] - v[0] for p, v in group_losses.items()}
        worst = max(deltas.values())
        improvement = macro[0] - macro[i]
        result["candidates"].append(
            {"lambda": weight, "macro_asinh_mae": macro[i],
             "macro_improvement_vs_baseline": improvement, "worst_group_harm": worst,
             "group_harm": deltas, "qualifies": weight > 0 and improvement > 0
             and improvement >= gain and worst <= harm})
    chosen = min((r for r in result["candidates"] if r["qualifies"]),
                 key=lambda r: (r["macro_asinh_mae"], r["lambda"]), default=None)
    if chosen is None:
        return dict(result, status="BASELINE_ONLY_NO_QUALIFIED_GAIN")
    return dict(result, status="CORRECTION_SELECTED", **{"lambda": chosen["lambda"]})


def _unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("duplicate JSON field")
    return d


def _bad_constant(token):
    raise ValueError(f"invalid JSON constant: {token}")


def _pinned(path, digest):
    if not SHA.fullmatch(digest):
        raise ValueError("expected canonical input SHA-256")
    with Path(path).open("rb") as f:
        raw = f.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES or sha256(raw).hexdigest() != digest:
        raise ValueError("input exceeded size limit or differs from its SHA-256")
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_bad_constant)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "rows"):
        p.add_argument("--" + field, required=True, type=Path)
        p.add_argument("--" + field + "-sha256", required=True)
    args = p.parse_args(argv)
    try:
        report = select(_pinned(args.plan, args.plan_sha256), _pinned(args.rows, args.rows_sha256))
    except (ValueError, OSError, RecursionError) as e:
        p.exit(2, f"inner selection rejected: {e}\n")
    report.update(plan_sha256=args.plan_sha256, rows_sha256=args.rows_sha256)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
