#!/usr/bin/env python3
"""Freeze leave-one-device or leave-one-process I–V folds before loading labels.

Input is an array of device declarations containing exactly `device_id`,
`process_id` and `features` (one finite pre-read feature vector per device,
with a common ordered feature definition). All rows/sweeps subsequently joined
to a device inherit its one role in each fold. A held process excludes every
declared device in that process. IDs are canonical, case-sensitive tokens.
The caller must establish the physical genealogy and that declarations and
features are pre-outcome; the splitter cannot infer either from a JSON file.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
_SHA = re.compile(r"[0-9a-f]{64}")
_UNRESOLVED = {"unknown", "unreported", "not_reported", "n/a", "na", "null", "none"}
_FIELDS = {"device_id", "process_id", "features"}
MAX_DEVICES = 4096
MAX_FEATURES = 64
MAX_MEMBERSHIPS = 262_144
MAX_ROSTER_BYTES = 2_097_152


def _canonical(value):
    return (type(value) is str and _ID.fullmatch(value)
            and value.casefold() not in _UNRESOLVED)


def _finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def build_folds(roster, axis):
    """Return leave-one-group fold dictionaries in canonical ID order.

    Each enrollment belongs to exactly one test group over the complete
    schedule; each fold uses all other enrollments as training devices.
    """
    if axis not in ("device", "process"):
        raise ValueError("axis must be 'device' or 'process'")
    if type(roster) is not list or not 2 <= len(roster) <= MAX_DEVICES:
        raise ValueError(f"roster requires 2 to {MAX_DEVICES} devices")

    device_groups = {}
    width = None
    field = f"{axis}_id"
    for declaration in roster:
        if type(declaration) is not dict or declaration.keys() != _FIELDS:
            raise ValueError("expected only device_id, process_id and pre-read features")
        device, process = declaration["device_id"], declaration["process_id"]
        if not _canonical(device) or not _canonical(process):
            raise ValueError("device and process IDs must be resolved canonical tokens")
        if device in device_groups:
            raise ValueError(f"repeated device_id: {device}")
        features = declaration["features"]
        if (type(features) is not list or not 1 <= len(features) <= MAX_FEATURES
                or any(not _finite(value) for value in features)):
            raise ValueError("pre-read features require a bounded nonempty finite numeric vector")
        if width is not None and len(features) != width:
            raise ValueError("pre-read feature widths must agree")
        width = len(features)
        device_groups[device] = declaration[field]

    devices = sorted(device_groups)
    groups = defaultdict(list)
    for device in devices:
        groups[device_groups[device]].append(device)
    if len(groups) < 2:
        raise ValueError(f"leave-one-{axis} requires at least two distinct groups")
    if len(groups) * len(devices) > MAX_MEMBERSHIPS:
        raise ValueError("fold membership budget exceeded")
    return [
        {
            "fold_id": f"{axis}:{held}",
            "train_device_ids": [d for d in devices if device_groups[d] != held],
            "test_device_ids": groups[held],
        }
        for held in sorted(groups)
    ]


def _unique_dict(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _bad_constant(value):
    raise ValueError(f"not a JSON number: {value}")


def freeze_roster(path, digest, axis):
    """Verify exact input bytes, then return the outcome-free fold manifest."""
    if type(digest) is not str or not _SHA.fullmatch(digest):
        raise ValueError("expected a lowercase roster SHA-256")
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_ROSTER_BYTES + 1)
    if len(raw) > MAX_ROSTER_BYTES:
        raise ValueError("roster file exceeds input budget")
    if sha256(raw).hexdigest() != digest:
        raise ValueError("roster SHA-256 mismatch")
    roster = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_dict,
                        parse_constant=_bad_constant)
    return {
        "schema": "clotho.predictive_iv_folds.v1",
        "axis": axis,
        "roster_sha256": digest,
        "folds": build_folds(roster, axis),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", required=True, type=Path)
    parser.add_argument("--roster-sha256", required=True)
    parser.add_argument("--axis", choices=("device", "process"), required=True)
    parser.add_argument("--output", type=Path, help="new file only; omit for stdout")
    args = parser.parse_args(argv)
    try:
        result = freeze_roster(args.roster, args.roster_sha256, args.axis)
        line = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if args.output is None:
            print(line)
        else:
            with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(line + "\n")
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"fold roster rejected: {exc}\n")


if __name__ == "__main__":
    main()
