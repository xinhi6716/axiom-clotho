#!/usr/bin/env python3
"""Audit which outcome-free crossed holdout rows are tested across a schedule."""

import argparse
import csv
import json
from pathlib import Path

if __package__:
    from .audit_rram_crossed_consumption import _unique_json_keys
    from .plan_rram_crossed_holdout import load_roster, plan_split
else:
    from audit_rram_crossed_consumption import _unique_json_keys
    from plan_rram_crossed_holdout import load_roster, plan_split

SCHEMA = "clotho/rram-crossed-fold-coverage/v1"


def audit_fold_coverage(rows, folds):
    """Report unique and repeat exposure without presuming repeated tests are errors."""
    if not isinstance(folds, dict) or len(folds) < 2:
        raise ValueError("expected a JSON object containing at least two named folds")
    if any(not isinstance(name, str) or not name or name != name.strip() or "\x00" in name
           for name in folds):
        raise ValueError("fold names must be nonempty and canonical")
    rows = list(rows)
    reports, exposure = {}, {}
    for name, spec in sorted(folds.items()):
        if not isinstance(spec, dict) or set(spec) != {"held_devices", "held_epochs"}:
            raise ValueError(f"{name}: expected held_devices and held_epochs")
        if not all(isinstance(spec[k], list) for k in ("held_devices", "held_epochs")):
            raise ValueError(f"{name}: held_devices and held_epochs must be arrays")
        try:
            plan = plan_split(rows, **spec)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        reports[name] = plan["counts"]
        for partition, ids in plan["partitions"].items():
            for row_id in ids:
                test_folds = exposure.setdefault(row_id, [])
                if partition == "test_double_cold":
                    test_folds.append(name)

    untested, repeated = [], []
    for row_id, test_folds in sorted(exposure.items()):
        if not test_folds:
            untested.append(row_id)
        elif len(test_folds) > 1:
            repeated.append(row_id)
    distinct = len(rows) - len(untested)
    return {
        "schema": SCHEMA,
        "total_rows": len(rows),
        "distinct_test_rows": distinct,
        "total_test_appearances": sum(map(len, exposure.values())),
        "untested_rows": untested,
        "repeated_test_rows": repeated,
        "exactly_once": not untested and not repeated,
        "fold_partition_counts": reports,
        "test_folds_by_row": dict(sorted(exposure.items())),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path, help="UTF-8 CSV with IDs only; no outcomes")
    parser.add_argument("folds", type=Path, help="JSON object keyed by fold name")
    parser.add_argument("--require-exactly-once", action="store_true",
                        help="exit 1 if any roster row is not tested once")
    args = parser.parse_args(argv)
    try:
        with args.folds.open(encoding="utf-8") as file:
            folds = json.load(file, object_pairs_hook=_unique_json_keys)
        with args.roster.open(encoding="utf-8-sig", newline="") as file:
            report = audit_fold_coverage(load_roster(file), folds)
    except (OSError, ValueError, csv.Error, RecursionError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2))
    return int(args.require_exactly_once and not report["exactly_once"])


if __name__ == "__main__":
    raise SystemExit(main())
