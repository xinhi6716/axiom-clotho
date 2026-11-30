"""Check frozen panel condition declarations without reading outcome artifacts."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import stat
import unicodedata

_MAX_PANELS = 512
_MAX_CHANNELS = 64
_MAX_BYTES = 8_000_000


def _label(value):
    return (type(value) is str and 1 <= len(value) <= 128 and value == value.strip()
            and not any(unicodedata.category(ch) in ("Cc", "Cs") for ch in value)
            and value.casefold() not in {"unknown", "unreported", "not_reported"})


def _roster(items, minimum, maximum):
    if (type(items) is not list or not minimum <= len(items) <= maximum
            or not all(_label(value) for value in items) or len(set(items)) != len(items)):
        raise ValueError("invalid frozen label roster")
    return frozenset(items)


def audit_panel_labels(manifest):
    """Report feasibility of exact, one-to-one, metadata-only condition declarations."""
    keys = {"schema_version", "panels", "conditions", "required_channels", "declarations"}
    if (type(manifest) is not dict or set(manifest) != keys
            or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1):
        raise ValueError("invalid panel label manifest")
    panels = _roster(manifest["panels"], 2, _MAX_PANELS)
    conditions = _roster(manifest["conditions"], len(panels), len(panels))
    channels = _roster(manifest["required_channels"], 1, _MAX_CHANNELS)
    declarations = manifest["declarations"]
    expected = len(panels) * len(channels)
    if type(declarations) is not list or len(declarations) > expected:
        raise ValueError("invalid declaration population")
    observed = set()
    labels = defaultdict(set)
    explicit_unknown = 0
    for record in declarations:
        if type(record) is not dict or set(record) != {"panel", "channel", "condition"}:
            raise ValueError("invalid panel declaration")
        panel, channel, condition = (record[k] for k in ("panel", "channel", "condition"))
        if (not _label(panel) or panel not in panels or not _label(channel) or channel not in channels
                or (condition is not None and (not _label(condition) or condition not in conditions))):
            raise ValueError("declaration outside frozen roster")
        if (panel, channel) in observed:
            raise ValueError("duplicate panel-channel declaration")
        observed.add((panel, channel))
        if condition is None:
            explicit_unknown += 1
        else:
            labels[panel].add(condition)

    # An undeclared panel can use any remaining condition. Hence existence
    # reduces to nonconflicting singleton constraints and no singleton reuse.
    discordant = sum(len(values) > 1 for values in labels.values())
    known_agreeing = [next(iter(values)) for values in labels.values() if len(values) == 1]
    reused = len(known_agreeing) - len(set(known_agreeing))
    absent = expected - len(observed)
    status = ("HOLD_LABEL" if discordant or reused else
              "HOLD_INCOMPLETE" if absent or explicit_unknown else "LABEL_CONSISTENT")
    return {
        "schema_version": 1,
        "status": status,
        "panels": len(panels),
        "required_channels": len(channels),
        "expected_declarations": expected,
        "absent_declarations": absent,
        "explicit_unknown_declarations": explicit_unknown,
        "panels_with_conflicting_labels": discordant,
        "excess_panels_reusing_agreed_labels": reused,
    }


def _unique_object(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate JSON object key")
        obj[key] = value
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path, help="bounded JSON metadata manifest")
    args = parser.parse_args(argv)
    try:
        with os.fdopen(os.open(args.manifest, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                               | getattr(os, "O_BINARY", 0)), "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise ValueError("manifest must be a regular file")
            raw = source.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("manifest is too large")
        report = audit_panel_labels(json.loads(raw.decode("utf-8"),
                                               object_pairs_hook=_unique_object))
    except (OSError, ValueError, RecursionError):
        parser.exit(2, "error: invalid or unreadable panel label manifest\n")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report["status"] == "LABEL_CONSISTENT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
