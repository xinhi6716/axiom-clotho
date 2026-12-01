#!/usr/bin/env python3
"""Audit declared equal-information train/query views before running comparators.

Freeze a protocol with required arm names and named feature views. Each arm
records the actual pre-model feature view it consumed, before any internal
model encoding. A raw-command protocol accepts recipe and command columns;
a shared-derived protocol explicitly also requires a command-derived column.
Digests are lowercase SHA-256 over the common producer's canonical view bytes,
including the ordered row identities and missingness, not just feature names.
Use the same producer/serialization for each arm and freeze the protocol before
outcomes. This is a receipt consistency check, not an attestation of provenance,
causal availability, split integrity, model usage, or benchmark performance.

Receipt keys: schema, protocol, arms. Set schema to
clotho/rram-comparator-command-views/v1. The protocol holds condition,
required_arms (arm names), and features. An arm holds name and features.
A feature holds name, kind (recipe, command, derived_command), unit, and
three independent digests: definition_sha256, train_view_sha256, and
query_view_sha256. Use unit "1" for a dimensionless value.

Supply a regular UTF-8 JSON file no larger than 1 MiB. Exit 0 for a
match, 1 for an inventory mismatch, 2 for an invalid receipt.
"""

import argparse
import json
import os
from pathlib import Path
import re
import stat
import sys


MAX_RECEIPT_BYTES = 1 << 20
SCHEMA = "clotho/rram-comparator-command-views/v1"
VIEW_FIELDS = (
    "kind", "unit", "definition_sha256", "train_view_sha256", "query_view_sha256"
)
KINDS = {"recipe", "command", "derived_command"}
CONDITIONS = {"raw-command", "shared-derived"}


def _fields(obj, expected, path):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f"{path}: expected exactly {', '.join(expected)}")


def _label(value, path):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{path}: expected nonempty text without outer whitespace")
    return value


def _list(value, minimum, path):
    if not isinstance(value, list) or len(value) < minimum:
        raise ValueError(f"{path}: expected list with at least {minimum} entries")
    return value


def _unique_names(values, path):
    names = set()
    for value in values:
        name = _label(value, path)
        if name in names:
            raise ValueError(f"{path}: duplicate name {name!r}")
        names.add(name)
    return names


def _views(values, path):
    result = {}
    for i, obj in enumerate(_list(values, 0, path)):
        where = f"{path}[{i}]"
        _fields(obj, ("name", *VIEW_FIELDS), where)
        name = _label(obj["name"], f"{where}.name")
        if name in result:
            raise ValueError(f"{path}: duplicate feature name {name!r}")
        if _label(obj["kind"], f"{where}.kind") not in KINDS:
            raise ValueError(f"{where}.kind: expected recipe, command, or derived_command")
        _label(obj["unit"], f"{where}.unit")
        for key in VIEW_FIELDS[2:]:
            if not isinstance(obj[key], str) or not re.fullmatch(r"[0-9a-f]{64}", obj[key]):
                raise ValueError(f"{where}.{key}: expected lowercase SHA-256")
        result[name] = obj
    return result


def audit_receipt(receipt):
    """Return a deterministic mismatch report; malformed receipts raise ValueError."""
    _fields(receipt, ("schema", "protocol", "arms"), "receipt")
    if receipt["schema"] != SCHEMA:
        raise ValueError(f"receipt.schema: expected {SCHEMA}")
    protocol = receipt["protocol"]
    _fields(protocol, ("condition", "required_arms", "features"), "protocol")
    condition = _label(protocol["condition"], "protocol.condition")
    if condition not in CONDITIONS:
        raise ValueError("protocol.condition: expected raw-command or shared-derived")
    required = _unique_names(_list(protocol["required_arms"], 2, "protocol.required_arms"),
                             "protocol.required_arms")
    expected = _views(protocol["features"], "protocol.features")
    if not any(f["kind"] == "command" for f in expected.values()):
        raise ValueError("protocol.features: expected at least one raw command")
    has_derived = any(f["kind"] == "derived_command" for f in expected.values())
    if has_derived != (condition == "shared-derived"):
        raise ValueError("protocol.features: derived_command required only in shared-derived")

    arms = {}
    for i, arm in enumerate(_list(receipt["arms"], 0, "arms")):
        where = f"arms[{i}]"
        _fields(arm, ("name", "features"), where)
        name = _label(arm["name"], f"{where}.name")
        if name in arms:
            raise ValueError(f"arms: duplicate arm name {name!r}")
        arms[name] = _views(arm["features"], f"{where}.features")

    missing_arms = sorted(required - arms.keys())
    unexpected_arms = sorted(arms.keys() - required)
    mismatches = {}
    for name in sorted(required & arms.keys()):
        observed = arms[name]
        missing = sorted(expected.keys() - observed.keys())
        unexpected = sorted(observed.keys() - expected.keys())
        different = {}
        for feature in sorted(expected.keys() & observed.keys()):
            fields = [key for key in VIEW_FIELDS if expected[feature][key] != observed[feature][key]]
            if fields:
                different[feature] = fields
        if missing or unexpected or different:
            mismatches[name] = {"missing_features": missing, "unexpected_features": unexpected,
                                "different_fields": different}
    return {"status": "mismatch" if missing_arms or unexpected_arms or mismatches else "matched",
            "condition": condition, "required_arm_count": len(required),
            "expected_feature_count": len(expected), "missing_arms": missing_arms,
            "unexpected_arms": unexpected_arms, "arm_mismatches": mismatches}


def _no_duplicate_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("receipt", type=Path, help="v1 JSON with frozen protocol and actual arm inventories")
    args = parser.parse_args(argv)
    try:
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(args.receipt, flags), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("expected a regular file")
            raw = stream.read(MAX_RECEIPT_BYTES + 1)
        if len(raw) > MAX_RECEIPT_BYTES:
            raise ValueError("receipt exceeds the 1 MiB limit")
        receipt = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_json_keys)
        report = audit_receipt(receipt)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(report["status"] != "matched")


if __name__ == "__main__":
    raise SystemExit(main())
