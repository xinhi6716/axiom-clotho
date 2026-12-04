#!/usr/bin/env python3
"""Audit one fit's declared device ancestry and the claimed holdout unit.

A wafer label is local to (fab, lot), and a lot label is local to fab.
Device and recipe IDs must already be canonical across releases. A new
wafer-recipe *combination* is weaker than both wafer and recipe being unseen.
Check scopes separately and never concatenate unrelated fits. The frozen plan
and executed memberships have independent external SHA-256 pins. A pass is
conditional on declared genealogy and memberships, not proof of either, and
does not establish predictive validity or a complete expected test roster.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

if __package__:
    from .audit_cross_release_entity_alias import ID, ROLES, _pinned
else:
    from audit_cross_release_entity_alias import ID, ROLES, _pinned

LEVELS = ("DEVICE", "WAFER", "LOT", "RECIPE", "WAFER_RECIPE")
REQUIRED_AXES = {
    "DEVICE": ("DEVICE",),
    "WAFER": ("DEVICE", "WAFER"),
    "LOT": ("DEVICE", "LOT"),
    "RECIPE": ("DEVICE", "RECIPE"),
    "WAFER_RECIPE": ("DEVICE", "WAFER_RECIPE"),
    "WAFER_AND_RECIPE": ("DEVICE", "WAFER", "RECIPE"),
}
ANCESTRY = ("fab_id", "lot_id", "wafer_id", "recipe_id")
UNRESOLVED = {"unknown", "unresolved", "unreported", "not_reported", "not_available",
              "missing", "none", "null", "na", "n.a.", "n.a", "n-a", "n_a", "nan", "-", "."}
LIMIT = 20_000


def _exact_fields(record, fields, label):
    if type(record) is not dict or record.keys() != set(fields):
        raise ValueError(f"unexpected {label} fields")


def _identifier(value, label):
    if type(value) is not str or not ID.fullmatch(value) or value.casefold() in UNRESOLVED:
        raise ValueError(f"expected resolved {label}")
    return value


def _rows(rows, label):
    if type(rows) is not list or not 1 <= len(rows) <= LIMIT:
        raise ValueError(f"require 1 to {LIMIT} {label}")
    return rows


def audit(plan, memberships):
    """Return scoped overlap counts and one canonical witness per role/group."""
    _exact_fields(plan, ("required_holdout", "devices"), "frozen plan")
    _exact_fields(memberships, ("memberships",), "executed roster")
    required = plan["required_holdout"]
    if type(required) is not str or required not in REQUIRED_AXES:
        raise ValueError("unrecognized required holdout")
    ancestry = {}
    for row in _rows(plan["devices"], "ancestry declarations"):
        _exact_fields(row, ("device_id", *ANCESTRY), "device ancestry")
        device = _identifier(row["device_id"], "device_id")
        if device in ancestry:
            raise ValueError("duplicate or contradictory device ancestry")
        ancestry[device] = tuple(_identifier(row[field], field) for field in ANCESTRY)

    by_level = {level: defaultdict(dict) for level in LEVELS}
    unknown = []
    seen = set()
    counts = Counter()
    for row in _rows(memberships["memberships"], "memberships"):
        _exact_fields(row, ("role", "device_id"), "membership")
        role = row["role"]
        if type(role) is not str or role not in ROLES:
            raise ValueError("unrecognized membership role")
        device = _identifier(row["device_id"], "device_id")
        if (role, device) in seen:
            raise ValueError("repeat membership; use one device row per role")
        seen.add((role, device))
        counts[role] += 1
        if device not in ancestry:
            unknown.append({"role": role, "device_id": device})
            continue
        fab, lot, wafer, recipe = ancestry[device]
        units = ((device,), (fab, lot, wafer), (fab, lot), (recipe,), (fab, lot, wafer, recipe))
        for level, unit in zip(LEVELS, units):
            witnesses = by_level[level][unit]
            witnesses[role] = min(witnesses.get(role, device), device)

    overlaps = {}
    for level, units in by_level.items():
        overlaps[level] = [
            {"unit_key": list(unit), "device_witness_by_role": dict(sorted(witnesses.items()))}
            for unit, witnesses in sorted(units.items()) if len(witnesses) > 1
        ]
    axes = REQUIRED_AXES[required]
    failures = (["MISSING_TRAIN_OR_TEST"] if not {"TRAIN", "TEST"} <= counts.keys() else [])
    if unknown:
        failures.append("UNDECLARED_DEVICE_ANCESTRY")
    if any(overlaps[k] for k in axes):
        failures.append("REQUIRED_UNIT_CROSSES_ROLES")
    return {
        "schema": "clotho.benchmark_hierarchy_holdout.v1",
        "scope": "ONE_FIT_DECLARED_CANONICAL_ANCESTRY",
        "required_holdout": required,
        "required_disjoint_axes": list(axes),
        "status": "HOLD" if failures else "PASS",
        "reason_codes": failures,
        "memberships_by_role": dict(sorted(counts.items())),
        "unknown_memberships": sorted(unknown, key=lambda r: (r["role"], r["device_id"])),
        "shared_unit_counts": {level: len(rows) for level, rows in overlaps.items()},
        "shared_units": overlaps,
        "physical_genealogy_verified": False,
        "expected_roster_completeness_verified": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="required_holdout and frozen devices roster")
    parser.add_argument("memberships", type=Path, help="executed one-fit memberships")
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-memberships-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        plan = _pinned(args.plan, args.expected_plan_sha256)
        rows = _pinned(args.memberships, args.expected_memberships_sha256)
        report = {**audit(plan, rows), "plan_sha256": args.expected_plan_sha256,
                  "memberships_sha256": args.expected_memberships_sha256}
    except (ValueError, OSError, RecursionError) as exc:
        report = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
