#!/usr/bin/env python3
"""Compare crossed holdout rosters with the row IDs logged by each model arm."""

import argparse
import csv
import json
from pathlib import Path

if __package__:
    from .plan_rram_crossed_holdout import load_roster, plan_split
else:
    from plan_rram_crossed_holdout import load_roster, plan_split

STAGES = ("fit", "tune", "preprocess_fit", "calibrate", "predict")


def _ids(values, label):
    if not isinstance(values, list) or any(
        not isinstance(value, str) or not value or value != value.strip()
        or "\x00" in value for value in values
    ):
        raise ValueError(f"{label}: expected a list of nonempty, canonical row IDs")
    if len(values) != len(set(values)):
        raise ValueError(f"{label}: duplicate row ID")
    return set(values)


def audit_consumption(manifest, arms):
    """Report disagreements using exact logged IDs, never inferred from outcomes."""
    fit_pool = set(manifest["partitions"]["fit_pool"])
    held = set(manifest["partitions"]["test_double_cold"])
    if not isinstance(arms, dict) or len(arms) < 2:
        raise ValueError("expected a JSON object containing at least two named arms")
    if any(not isinstance(name, str) or not name or name != name.strip() for name in arms):
        raise ValueError("arm names must be nonempty and canonical")
    findings, fits = {}, {}
    for name, stages in sorted(arms.items()):
        if not isinstance(stages, dict) or set(stages) != set(STAGES):
            raise ValueError(f"{name}: expected exactly {', '.join(STAGES)}")
        ids = {stage: _ids(stages[stage], f"{name}.{stage}") for stage in STAGES}
        fits[name] = ids["fit"]
        if not fits[name]:
            raise ValueError(f"{name}.fit: must contain at least one row ID")
        differences = {f"outside_fit_pool_{stage}": sorted(ids[stage] - fit_pool)
                       for stage in STAGES if stage != "predict" and ids[stage] - fit_pool}
        for key, values in (("missing_predictions", held - ids["predict"]),
                            ("unexpected_predictions", ids["predict"] - held)):
            if values:
                differences[key] = sorted(values)
        if differences:
            findings[name] = differences
    reference = next(iter(fits))
    for name, ids in fits.items():
        if ids != fits[reference]:
            findings.setdefault(name, {})["fit_row_difference"] = sorted(ids ^ fits[reference])
    return {"ok": not findings, "fit_reference_arm": reference, "differences": findings}


def _unique_json_keys(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise ValueError(f"duplicate JSON key {key!r}")
        output[key] = value
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("consumption", type=Path, help="JSON keyed by arm with five stage arrays")
    parser.add_argument("--held-device", action="append", required=True)
    parser.add_argument("--held-epoch", action="append", required=True)
    args = parser.parse_args(argv)
    try:
        with args.roster.open(encoding="utf-8-sig", newline="") as file:
            manifest = plan_split(load_roster(file), held_devices=args.held_device, held_epochs=args.held_epoch)
        with args.consumption.open(encoding="utf-8") as file:
            arms = json.load(file, object_pairs_hook=_unique_json_keys)
        report = audit_consumption(manifest, arms)
    except (OSError, ValueError, RecursionError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
