#!/usr/bin/env python3
"""Reconcile pinned no-refit Ridge reports against a frozen query-shard roster.

Pass roster.json and the fitted artifact, plus any --report PATH SHA256 pairs.
The roster has artifact_sha256 and shards [{queries_sha256,device_ids}].
Supply one --query PATH SHA256 for every roster shard to independently
check the roster against pinned query bytes, even when reports are missing.
This does not run predictions or verify prediction arithmetic.
Use --require-aggregate-replay-budget to reject frozen cohorts too large for
a single exact replay even when every report is valid or only partly delivered.
This counts nonzero saved coefficients for every frozen owner, as exact replay
does for delivered owners. All grid cells still count against the separate
coordinate limit. This is not a guarantee of arithmetic or receipt byte size.
Pins must come from a trusted external record. Passing checks establishes
roster coverage and byte agreement, not how the pinned numbers were generated.
The JSON receipt must fit the pinned byte limit of the downstream audit.
Exit 0 means complete, 1 means a valid but incomplete result, and 2 means invalid.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__:
    from .predict_curve_from_saved_ridge import (
        IDENT, MAX_BYTES, PIN, fields, items, match, pinned, query_number, read_artifact, saved_number,
    )
else:
    from predict_curve_from_saved_ridge import (
        IDENT, MAX_BYTES, PIN, fields, items, match, pinned, query_number, read_artifact, saved_number,
    )

MAX_SHARDS = 32
MAX_DEVICES = 2048
MAX_CELLS = 250_000
MAX_REPLAY_WORK = 1_250_000
SOURCE = "PORTABLE_MASKED_RIDGE_PREDICTION_NO_REFIT"


def read_roster(plan):
    fields(plan, {"artifact_sha256", "shards"})
    if not match(plan["artifact_sha256"], PIN):
        raise ValueError("invalid artifact SHA-256 in roster")
    shards, owners = {}, {}
    for shard in items(plan["shards"], 1, MAX_SHARDS):
        fields(shard, {"queries_sha256", "device_ids"})
        key = shard["queries_sha256"]
        if not match(key, PIN) or key in shards:
            raise ValueError("invalid or duplicate query shard SHA-256")
        ids = items(shard["device_ids"], 1, MAX_DEVICES)
        for device in ids:
            if not match(device, IDENT) or device in owners:
                raise ValueError("invalid or duplicate device ID in frozen roster")
            owners[device] = key
        if len(owners) > MAX_DEVICES:
            raise ValueError("frozen roster device limit exceeded")
        shards[key] = set(ids)
    return shards, owners


def verify_aggregate_replay_budget(plan, artifact):
    """Check the complete frozen cohort, not only its currently delivered rows."""
    _, owners = read_roster(plan)
    _, _, models = read_artifact(artifact)
    cells = len(owners) * len(models)
    if cells > MAX_CELLS:
        raise ValueError("frozen roster coordinate limit exceeded")
    # Match sparse exact replay: masked cells and exact zero coefficients
    # consume no dot-product terms, but every frozen owner counts here.
    terms_per_owner = sum(bool(coefficient) for model in models if model is not None
                          for coefficient in model[1])
    if len(owners) * terms_per_owner > MAX_REPLAY_WORK:
        raise ValueError(
            "frozen roster exceeds aggregate replay work limit; "
            "use independently frozen smaller rosters"
        )


def verify_query_roster(plan, artifact, inputs):
    """Check owner identity for all frozen input shards, even unreported ones."""
    shards, _ = read_roster(plan)
    names, _, _ = read_artifact(artifact)
    seen = set()
    for pin, queries in inputs:
        if not match(pin, PIN) or pin not in shards or pin in seen:
            raise ValueError("unexpected or repeated query SHA-256 for roster verification")
        seen.add(pin)
        fields(queries, {"features", "rows"})
        if queries["features"] != names:
            raise ValueError("query feature order or identity does not match saved artifact")
        expected = shards[pin]
        ids = set()
        for row in items(queries["rows"], len(expected), len(expected)):
            fields(row, {"device_id", "x"})
            device = row["device_id"]
            if not match(device, IDENT) or device not in expected or device in ids:
                raise ValueError("query devices do not match frozen shard roster")
            ids.add(device)
            for value in items(row["x"], len(names), len(names)):
                query_number(value)
    if seen != shards.keys():
        raise ValueError("query roster verification requires every frozen query shard")


def merge(plan, artifact, reports):
    """Consume (report SHA-256, parsed report) pairs from the pin-checked caller."""
    shards, owners = read_roster(plan)
    _, _, models = read_artifact(artifact)
    if len(owners) * len(models) > MAX_CELLS:
        raise ValueError("frozen roster coordinate limit exceeded")
    grid = artifact["grid"]
    seen_shards, seen_pins, curves = {}, set(), {}
    for pin, report in reports:
        if not match(pin, PIN) or pin in seen_pins:
            raise ValueError("invalid or repeated prediction report SHA-256")
        seen_pins.add(pin)
        fields(report, {"scope", "artifact_sha256", "queries_sha256", "grid", "curves"})
        if report["scope"] != SOURCE or report["artifact_sha256"] != plan["artifact_sha256"]:
            raise ValueError("prediction scope or artifact SHA-256 does not match roster")
        if report["grid"] != grid:
            raise ValueError("prediction grid does not match saved artifact")
        key = report["queries_sha256"]
        if not match(key, PIN) or key not in shards or key in seen_shards:
            raise ValueError("unexpected or repeated prediction query shard")
        seen_shards[key] = pin
        for row in items(report["curves"], 1, len(shards[key])):
            fields(row, {"device_id", "curve"})
            device = row["device_id"]
            if not match(device, IDENT) or device not in shards[key] or device in curves:
                raise ValueError("unexpected, misplaced or duplicate prediction ID")
            values = items(row["curve"], len(models), len(models))
            for val, model in zip(values, models, strict=True):
                if (val is None) != (model is None):
                    raise ValueError("prediction support mask differs from saved artifact")
                if val is not None:
                    saved_number(val)
            curves[device] = list(values)
    return {
        "scope": "PORTABLE_MASKED_RIDGE_SHARD_RECONCILIATION",
        "status": "COMPLETE" if len(curves) == len(owners) else "HOLD",
        "artifact_sha256": plan["artifact_sha256"],
        "grid": grid,
        "expected_devices": len(owners),
        "received_devices": len(curves),
        "curves": [{"device_id": k, "curve": curves.get(k),
                    "status": "PREDICTED" if k in curves else "MISSING_PREDICTION"}
                   for k in sorted(owners)],
        "shards": [{"queries_sha256": key, "report_sha256": seen_shards.get(key),
                    "missing_device_ids": sorted(shards[key] - curves.keys())}
                   for key in sorted(shards)],
    }


def serialize_receipt(result):
    """Prepare a complete downstream-readable JSON line without partial stdout."""
    parts, size = [], 1  # Include the canonical final newline.
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    for part in encoder.iterencode(result):
        # Encoded JSON is ASCII, so the character count is the UTF-8 byte size.
        size += len(part)
        if size > MAX_BYTES:
            raise ValueError(
                "merged receipt exceeds downstream pinned byte limit; "
                "use independently frozen smaller rosters"
            )
        parts.append(part)
    return "".join(parts).encode("ascii") + b"\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--expected-roster-sha256", required=True)
    parser.add_argument("--report", action="append", nargs=2, metavar=("PATH", "SHA256"), default=[])
    parser.add_argument("--query", action="append", nargs=2, metavar=("PATH", "SHA256"),
                        default=[], help="Check pinned query roster; provide every frozen shard.")
    parser.add_argument("--require-aggregate-replay-budget", action="store_true",
                        help="Require the full frozen roster to fit one exact replay's work limit.")
    a = parser.parse_args(argv)
    try:
        if len(a.report) > MAX_SHARDS:
            raise ValueError("prediction report limit exceeded")
        if len(a.query) > MAX_SHARDS:
            raise ValueError("query roster verification shard limit exceeded")
        plan = pinned(a.roster, a.expected_roster_sha256)
        read_roster(plan)
        artifact = pinned(a.artifact, plan["artifact_sha256"])
        if a.require_aggregate_replay_budget:
            verify_aggregate_replay_budget(plan, artifact)
        if a.query:
            verify_query_roster(plan, artifact, (
                (pin, pinned(Path(path), pin)) for path, pin in a.query
            ))
        result = merge(plan, artifact,
                       ((pin, pinned(Path(path), pin)) for path, pin in a.report))
        result["roster_sha256"] = a.expected_roster_sha256
        serialized = serialize_receipt(result)
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"prediction shard reconciliation unavailable: {exc}\n")
    sys.stdout.buffer.write(serialized)
    return 0 if result["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
