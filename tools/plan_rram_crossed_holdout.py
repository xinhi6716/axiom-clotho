#!/usr/bin/env python3
"""Build an outcome-free crossed device/calibration-epoch split manifest."""

import argparse
import csv
import json
from pathlib import Path

FIELDS = ("row_id", "device_id", "calibration_epoch")
SCHEMA = "clotho/rram-crossed-holdout/v1"


def _identifier(value, field):
    if not isinstance(value, str) or not value or value != value.strip() or "\x00" in value:
        raise ValueError(f"{field}: expected a nonempty identifier without outer whitespace")
    return value


def _holdout(values, field):
    ids = [_identifier(v, field) for v in values]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{field}: expected at least one distinct identifier, each listed once")
    return set(ids)


def plan_split(rows, *, held_devices, held_epochs):
    """Partition rows by whether each of the two marginal IDs is held."""
    devices = _holdout(held_devices, "held devices")
    epochs = _holdout(held_epochs, "held calibration epochs")
    seen_rows, seen_devices, seen_epochs = set(), set(), set()
    partitions = {
        "fit_pool": [], "test_double_cold": [],
        "excluded_device_only": [], "excluded_epoch_only": [],
    }
    for i, row in enumerate(rows, 2):
        if set(row) != set(FIELDS):
            raise ValueError(f"row {i}: expected exactly {', '.join(FIELDS)}")
        row_id, device, epoch = (_identifier(row[key], f"row {i} {key}") for key in FIELDS)
        if row_id in seen_rows:
            raise ValueError(f"row {i}: duplicate row_id {row_id!r}")
        seen_rows.add(row_id)
        seen_devices.add(device)
        seen_epochs.add(epoch)
        if device in devices:
            key = "test_double_cold" if epoch in epochs else "excluded_device_only"
        else:
            key = "excluded_epoch_only" if epoch in epochs else "fit_pool"
        partitions[key].append(row_id)
    if devices - seen_devices or epochs - seen_epochs:
        raise ValueError("held identifiers must occur in the input roster")
    if not partitions["fit_pool"] or not partitions["test_double_cold"]:
        raise ValueError("fit pool and double-cold test must both contain rows")
    return {
        "schema": SCHEMA,
        "held_devices": sorted(devices),
        "held_epochs": sorted(epochs),
        "partitions": {key: sorted(ids) for key, ids in partitions.items()},
        "counts": {key: len(ids) for key, ids in partitions.items()},
        "total_rows": len(seen_rows),
    }


def load_roster(file):
    reader = csv.DictReader(file, strict=True)
    if len(reader.fieldnames or ()) != len(FIELDS) or set(reader.fieldnames or ()) != set(FIELDS):
        raise ValueError(f"roster header must contain exactly {', '.join(FIELDS)}")
    return reader


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path, help="UTF-8 CSV with IDs only; no outcomes")
    parser.add_argument("--held-device", action="append", required=True, help="repeat for multiple IDs")
    parser.add_argument("--held-epoch", action="append", required=True, help="repeat for multiple IDs")
    args = parser.parse_args(argv)
    try:
        with args.roster.open(encoding="utf-8-sig", newline="") as file:
            report = plan_split(load_roster(file), held_devices=args.held_device, held_epochs=args.held_epoch)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
