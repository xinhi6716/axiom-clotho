#!/usr/bin/env python3
"""Reconcile executed nested-CV entity roles against a frozen fit plan.

Each JSON file contains {"fits": [...]}. A fit has repeat, outer_fold,
inner_fold (null for an outer fit), train, and held; the last two are lists
of already resolved canonical entity IDs. Held means TEST for an outer fit
and VALIDATION for an inner fit. IDs are exact and fit order is immaterial.

The plan covers one outer partition per repeat and one inner partition per
outer training roster. This tool checks an arm's selection split roster
once per fit scope; candidate and preprocessing boundaries must separately
be bound to the same executed roster. It does not resolve aliases, verify
source rows or the timing/truth of a receipt, or score predictions.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields

ID = re.compile(r"[A-Za-z0-9_.:-]{1,96}\Z")
SHA = re.compile(r"[a-f0-9]{64}\Z")
MAX_BYTES = 4_000_000
MAX_FITS = 2000
MAX_MEMBERSHIPS = 200_000
FIT_KEYS = {"repeat", "outer_fold", "inner_fold", "train", "held"}


def _id(x):
    if type(x) is not str or not ID.fullmatch(x):
        raise ValueError("invalid exact fit or canonical entity ID")
    return x


def _parse(payload):
    if type(payload) is not dict or payload.keys() != {"fits"}:
        raise ValueError("expected an exact fits object")
    rows = payload["fits"]
    if type(rows) is not list or not 1 <= len(rows) <= MAX_FITS:
        raise ValueError("expected a nonempty bounded fit list")
    fits = {}
    total = 0
    for row in rows:
        if type(row) is not dict or row.keys() != FIT_KEYS:
            raise ValueError("unexpected fit fields")
        inner = row["inner_fold"]
        key = (_id(row["repeat"]), _id(row["outer_fold"]), None if inner is None else _id(inner))
        if key in fits:
            raise ValueError("duplicate fit scope")
        roles = []
        for name in ("train", "held"):
            members = row[name]
            if type(members) is not list or not members:
                raise ValueError("expected nonempty train and held roles")
            total += len(members)
            if total > MAX_MEMBERSHIPS:
                raise ValueError("fit membership limit exceeded")
            role = frozenset(map(_id, members))
            if len(role) != len(members):
                raise ValueError("duplicate canonical entity within role")
            roles.append(role)
        fits[key] = tuple(roles)
    return fits


def _scope_order(key):
    return (key[0], key[1], key[2] is not None, key[2] or "")


def _validate(fits):
    """Yield (reason, scope) deterministically, not the private entity IDs."""
    outer_by_repeat = defaultdict(list)
    inner_by_outer = defaultdict(list)
    for key in sorted(fits, key=_scope_order):
        tr, he = fits[key]
        if tr & he:
            yield "CROSS_ROLE_ENTITY", key
        if key[2] is None:
            outer_by_repeat[key[0]].append(key)
        else:
            outer = (*key[:2], None)
            inner_by_outer[outer].append(key)
            if outer not in fits:
                yield "MISSING_PARENT_OUTER_FIT", key
            elif (tr | he) != fits[outer][0]:
                yield "INNER_NOT_EXACT_OUTER_TRAIN_PARTITION", key

    universe = None
    for repeat, keys in sorted(outer_by_repeat.items()):
        tr, he = fits[keys[0]]
        current = tr | he
        if universe is None:
            universe = current
        elif current != universe:
            yield "REPEAT_UNIVERSE_MISMATCH", (repeat, None, None)
        held = set()
        for key in keys:
            tr, he = fits[key]
            if tr | he != current:
                yield "OUTER_UNIVERSE_MISMATCH", key
            if held & he:
                yield "REPEATED_OUTER_HELD_ENTITY", key
            held.update(he)
            inner = inner_by_outer[key]
            if len(inner) < 2:
                yield "NEED_TWO_INNER_FOLDS", key
            v = set()
            for inner_key in inner:
                val = fits[inner_key][1]
                if v & val:
                    yield "REPEATED_INNER_VALIDATION_ENTITY", inner_key
                v.update(val)
            if v != tr:
                yield "INCOMPLETE_INNER_VALIDATION_PARTITION", key
        if len(keys) < 2:
            yield "NEED_TWO_OUTER_FOLDS", (repeat, None, None)
        if held != current:
            yield "INCOMPLETE_OUTER_HELD_PARTITION", (repeat, None, None)


def audit(plan, executed):
    planned, observed = _parse(plan), _parse(executed)
    findings = []
    for role, fits in (("plan", planned), ("executed", observed)):
        for code, scope in _validate(fits):
            findings.append({"source": role, "code": code, "scope": scope})
    for key in sorted(planned.keys() | observed.keys(), key=_scope_order):
        if key not in observed:
            code = "MISSING_EXECUTED_FIT"
        elif key not in planned:
            code = "UNEXPECTED_EXECUTED_FIT"
        elif planned[key] != observed[key]:
            code = "EXECUTED_ROLE_MEMBERSHIP_DIFFERS"
        else:
            continue
        findings.append({"source": "comparison", "code": code, "scope": key})
    return {
        "status": "HOLD" if findings else "PASS",
        "scope": "CANONICAL_ENTITY_ROLES_PER_NESTED_CV_FIT_ONLY",
        "planned_fit_count": len(planned),
        "executed_fit_count": len(observed),
        "findings": findings,
    }


def _read_pinned(path, digest):
    if not SHA.fullmatch(digest):
        raise ValueError("expected externally recorded lowercase SHA-256")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != digest:
        raise ValueError("input size or external SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("executed", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-executed-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(_read_pinned(args.plan, args.expected_plan_sha256),
                       _read_pinned(args.executed, args.expected_executed_sha256))
        result.update(plan_sha256=args.expected_plan_sha256,
                      executed_sha256=args.expected_executed_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
