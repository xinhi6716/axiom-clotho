#!/usr/bin/env python3
"""Check declared recipe/wafer additive-design aliasing before training.

Rows represent unique, resolved physical chips, never individual repeated
measurements. The design has full recipe and wafer indicator columns without
an intercept. In each bipartite connected component its nullspace has exactly
one opposite shift of recipe and wafer effects: each edge imposes u_r+v_w=0.
Recipe differences are therefore estimable exactly inside a component. A path
through other recipes is not direct within-wafer replication, and neither
graph connectedness nor rank implies causal effects, power or transfer.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields

MAX_BYTES = 1_500_000
MAX_CHIPS = 10_000
MAX_RECIPES = 64
MAX_WAFERS = 128
TOKEN = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
UNRESOLVED = {"unknown", "unreported", "not_reported", "na", "none", "null"}


def _resolved(value):
    return (isinstance(value, str) and TOKEN.fullmatch(value)
            and value.casefold() not in UNRESOLVED)


def _components(by_r, by_w, removed=None):
    # Typed nodes distinguish a wafer and a recipe with the same text ID.
    group_of = {}
    groups = []
    for root in sorted(by_r):
        if (0, root) in group_of:
            continue
        index = len(groups)
        members = ([], [])
        pending = [(0, root)]
        group_of[0, root] = index
        while pending:
            kind, value = pending.pop()
            members[kind].append(value)
            nxt = by_r[value] if kind == 0 else by_w[value]
            for other in nxt:
                nd = (1-kind, other)
                if (kind == 0 and other == removed) or nd in group_of:
                    continue
                group_of[nd] = index
                pending.append(nd)
        groups.append({"recipes": sorted(members[0]), "wafers": sorted(members[1])})
    return group_of, groups


def audit(raw, expected_sha256):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded training roster bytes")
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("training roster SHA-256 mismatch")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if type(obj) is not dict or obj.keys() != {"chips"}:
        raise ValueError("expected exactly the training chips roster")
    rows = obj["chips"]
    if type(rows) is not list or not 1 <= len(rows) <= MAX_CHIPS:
        raise ValueError("expected 1 to 10000 declared chips")
    unique = set()
    by_r, by_w = {}, {}
    counts = Counter()
    for row in rows:
        if type(row) is not dict or row.keys() != {"chip_id", "wafer_id", "recipe_id"}:
            raise ValueError("invalid physical chip roster fields")
        c, w, r = (row[k] for k in ("chip_id", "wafer_id", "recipe_id"))
        if not all(map(_resolved, (c, w, r))):
            raise ValueError("require resolved physical chip, wafer and recipe IDs")
        if c in unique:
            raise ValueError("repeated physical chip or conflicting assignment")
        unique.add(c)
        by_r.setdefault(r, set()).add(w)
        by_w.setdefault(w, set()).add(r)
        counts[r, w] += 1
    if len(by_r) > MAX_RECIPES or len(by_w) > MAX_WAFERS:
        raise ValueError("training roster exceeds 64 recipes or 128 wafers")
    total = len(by_r) + len(by_w)
    group_of, groups = _components(by_r, by_w)
    deletion = {}
    fragile_wafers = {}
    for w in sorted(by_w):
        dep, de_groups = _components(by_r, by_w, w)
        deletion[w] = dep
        if len(de_groups) > len(groups):
            fragile_wafers[w] = {"remaining_design_rank": total-1-len(de_groups),
                                 "remaining_components": len(de_groups),
                                 "recipes_without_training_wafer": sorted(
                                     r for r in by_w[w] if len(by_r[r]) == 1)}
    pairs = []
    for a, b in combinations(sorted(by_r), 2):
        direct = sorted(by_r[a] & by_r[b])
        connected = group_of[0, a] == group_of[0, b]
        breaking = [w for w, dep in deletion.items()
                    if connected and dep[0, a] != dep[0, b]]
        pairs.append({"recipes": [a, b], "shared_wafers": direct,
                      "estimable_fixed_effect_contrast": connected,
                      "remains_estimable_after_any_one_wafer_deletion": connected and not breaking,
                      "breaking_wafer_deletions": breaking})
    # Keys with no outgoing edges after removal remain explicit isolated
    # recipe columns. Every remaining wafer still has an incident recipe.
    return {"scope": "TRAIN_ROSTER_ADDITIVE_DESIGN_NOT_CAUSAL_OR_TRANSFER_EVIDENCE",
            "training_roster_sha256": digest, "chips": len(unique),
            "raw_indicator_columns": total, "design_rank": total-len(groups),
            "nullity": len(groups), "components": groups,
            "recipe_wafer_cells": [
                {"recipe_id": r, "wafer_id": w, "chips": n} for (r,w), n in sorted(counts.items())
            ], "wafer_deletions_increasing_nullity": fragile_wafers,
            "recipe_pair_contrasts": pairs}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--expected-sha256", required=True)
    a = p.parse_args(argv)
    try:
        with a.receipt.open("rb") as file:
            result = audit(file.read(MAX_BYTES+1), a.expected_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        print(f"recipe-wafer design audit unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
