#!/usr/bin/env python3
"""Freeze doubly nested device/process partitions for a physics-residual model.

The outer holdout uses a physical device or a whole process. Within the
remaining roster, every validation and residual-generation holdout is by
process. In one validation fold, residual-training labels must be built by
rerunning its backbone in its own nested crossfits, not by subsetting the
outer-training out-of-fold predictions: those other backbone fits can have
seen the very process being scored in validation.

The returned partition is a schedule, not evidence that a downstream fitter
executed it; a consumer must check fit membership and preprocessing receipts.
No model, features derived from outcomes, or current measurements are read.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .build_predictive_iv_folds import (
        MAX_MEMBERSHIPS, MAX_ROSTER_BYTES, _SHA, _bad_constant,
        _unique_dict, build_folds,
    )
else:
    from build_predictive_iv_folds import (
        MAX_MEMBERSHIPS, MAX_ROSTER_BYTES, _SHA, _bad_constant,
        _unique_dict, build_folds,
    )


def _assert_schedule(folds, expected_pool, owner):
    """Fail if any fold loses a member, or splits a physical process."""
    pool = set(expected_pool)
    seen = set()
    for fold in folds:
        train_ids, held_ids = fold["train_device_ids"], fold["test_device_ids"]
        train, held = set(train_ids), set(held_ids)
        if (not held or not train or len(train) != len(train_ids)
                or len(held) != len(held_ids) or train & held or seen & held
                or train | held != pool):
            raise ValueError("invalid nested membership or repeated inner holdout")
        held_groups = {owner[x] for x in held}
        if (len(held_groups) != 1 or {owner[x] for x in train} & held_groups
                or fold["fold_id"] != "process:" + next(iter(held_groups))):
            raise ValueError("an inner holdout must be exactly one complete process")
        seen.update(held)
    if seen != pool:
        raise ValueError("incomplete nested crossfit coverage")


def build_nested(roster, outer_axis, outer_fold_id):
    """Return deterministic plan for one selected outer fold.

    `crossfit` uses outer training for final residual-model training.
    `validation` contains each validation fold and its strictly smaller
    crossfit plan. An outer training roster with only two processes permits
    final crossfit but cannot independently select a residual hyperparameter;
    status is HOLD and no validation partitions are returned. With only one
    process neither operation is available. HOLD does not forbid a baseline.
    Fold identifiers are namespaced by position in this plan, not globally
    unique. A caller proving execution should retain the full ancestry.
    """
    if type(outer_fold_id) is not str:
        raise ValueError("outer_fold_id must be a canonical fold identifier")
    outer = next((f for f in build_folds(roster, outer_axis)
                  if f["fold_id"] == outer_fold_id), None)
    if outer is None:
        raise ValueError("outer fold does not belong to the frozen roster and axis")
    by_id = {r["device_id"]: r for r in roster}
    owner = {d: r["process_id"] for d, r in by_id.items()}
    train_ids = outer["train_device_ids"]
    n = len(train_ids)
    g = len({owner[d] for d in train_ids})
    # Every row includes N memberships over the train/held lists. Sum exact
    # membership counts before allocating nested objects. When g>=3:
    # outer crossfits g*N, validation folds g*N, and their crossfits
    # (g-1)*sum_v(N-n_v)=(g-1)^2*N.
    memberships = len(roster) + (g*n if g >= 2 else 0)
    if g >= 3:
        memberships += (g + (g-1)**2)*n
    if memberships > MAX_MEMBERSHIPS:
        raise ValueError("nested fold membership budget exceeded")
    crossfit = build_folds([by_id[d] for d in train_ids], "process") if g >= 2 else []
    if crossfit:
        _assert_schedule(crossfit, train_ids, owner)
    status = "READY" if g >= 3 else "HOLD_INSUFFICIENT_PROCESSES"
    reason = None if g >= 3 else (
        "nested residual validation requires at least three outer-training processes"
    )
    validation = []
    if g >= 3:
        for fold in crossfit:
            # Validation fold is a detached copy: editing its arrays cannot
            # mutate another entry in this in-memory schedule.
            validation_fold = {
                "fold_id": fold["fold_id"],
                "train_device_ids": list(fold["train_device_ids"]),
                "test_device_ids": list(fold["test_device_ids"]),
            }
            inner_ids = fold["train_device_ids"]
            inner = build_folds([by_id[d] for d in inner_ids], "process")
            _assert_schedule(inner, inner_ids, owner)
            validation.append({"fold": validation_fold, "crossfit": inner})
    return {
        "outer": outer, "crossfit": crossfit, "validation": validation,
        "status": status, "reason": reason,
    }


def freeze_nested(path, digest, outer_axis, outer_fold_id):
    if type(digest) is not str or not _SHA.fullmatch(digest):
        raise ValueError("expected a lowercase roster SHA-256")
    with Path(path).open("rb") as source:
        raw = source.read(MAX_ROSTER_BYTES+1)
    if len(raw) > MAX_ROSTER_BYTES:
        raise ValueError("roster file exceeds input budget")
    if sha256(raw).hexdigest() != digest:
        raise ValueError("roster SHA-256 mismatch")
    roster = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_dict,
                        parse_constant=_bad_constant)
    return {
        "schema": "clotho.iv_nested_residual_folds.v1",
        "roster_sha256": digest,
        "outer_axis": outer_axis,
        **build_nested(roster, outer_axis, outer_fold_id),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", required=True, type=Path)
    parser.add_argument("--roster-sha256", required=True)
    parser.add_argument("--outer-axis", required=True, choices=("device", "process"))
    parser.add_argument("--outer-fold-id", required=True)
    parser.add_argument("--output", type=Path, help="new file only; omit for stdout")
    args = parser.parse_args(argv)
    try:
        plan = freeze_nested(args.roster, args.roster_sha256, args.outer_axis, args.outer_fold_id)
        line = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if args.output is None:
            print(line)
        else:
            with args.output.open("x", encoding="utf-8", newline="\n") as result:
                result.write(line + "\n")
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"nested I–V fold roster rejected: {exc}\n")
    return 0 if plan["status"] == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
