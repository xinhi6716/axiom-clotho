#!/usr/bin/env python3
"""Check split leakage caused by renamed entities across data releases.

Freeze a roster of physical entity IDs and directly verified links to those
entities. A nominal identifier is local to a release; never infer identity
from spelling, date proximity, or transitive alias chains. Evidence digests
identify the operator's cited evidence, not its correctness. Freeze the
link plan independently of model outcomes, and hash the membership receipt
separately. An unknown link is HOLD, not a new independent entity.
"""
import argparse
from collections import Counter, defaultdict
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
ROLES = ("TRAIN", "CALIBRATION", "VALIDATION", "TEST")
LIMIT = 20_000
MAX_BYTES = 3_000_000
DIRECT = {"canonical_entities", "aliases"}


def _fields(x, keys, label):
    if type(x) is not dict or x.keys() != keys:
        raise ValueError(f"unexpected {label} fields")


def _rows(x, what):
    if type(x) is not list or not 1 <= len(x) <= LIMIT:
        raise ValueError(f"expected nonempty bounded {what}")
    return x


def _identifier(x):
    if type(x) is not str or not ID.fullmatch(x):
        raise ValueError("expected an exact release, nominal or canonical ID")
    return x


def audit(payload):
    _fields(payload, DIRECT | {"rows"}, "audit")
    declared = _rows(payload["canonical_entities"], "canonical entity roster")
    canonical = set(map(_identifier, declared))
    if len(canonical) != len(declared):
        raise ValueError("duplicate canonical entity")
    links = {}
    for row in _rows(payload["aliases"], "verified direct alias links"):
        _fields(row, {"release_id", "nominal_id", "entity_id", "evidence_sha256"}, "link")
        key = tuple(_identifier(row[k]) for k in ("release_id", "nominal_id"))
        entity = _identifier(row["entity_id"])
        if key in links:
            raise ValueError("duplicate or contradictory direct alias link")
        if entity not in canonical:
            raise ValueError("an alias must link directly to a predeclared canonical entity")
        digest = row["evidence_sha256"]
        if type(digest) is not str or not SHA.fullmatch(digest):
            raise ValueError("missing or invalid direct link evidence SHA-256")
        links[key] = entity, digest

    used = defaultdict(lambda: defaultdict(list))
    unknown = []
    seen = set()
    counts = Counter()
    for row in _rows(payload["rows"], "split memberships"):
        _fields(row, {"role", "release_id", "nominal_id"}, "membership")
        role = row["role"]
        if type(role) is not str or role not in ROLES:
            raise ValueError("unrecognized split role")
        key = tuple(_identifier(row[k]) for k in ("release_id", "nominal_id"))
        ident = role, *key
        if ident in seen:
            raise ValueError("repeat membership; provide one row per role and nominal key")
        seen.add(ident)
        counts[role] += 1
        member = {"release_id": key[0], "nominal_id": key[1]}
        if key not in links:
            unknown.append({**member, "role": role})
            continue
        entity, digest = links[key]
        used[entity][role].append({**member, "evidence_sha256": digest})

    aliases_in_conflict = [
        {"entity_id": entity, "by_role": {role: sorted(rows, key=lambda r: (r["release_id"], r["nominal_id"]))
                                         for role, rows in sorted(mapping.items())}}
        for entity, mapping in sorted(used.items()) if len(mapping) > 1
    ]
    one_role = len(counts) < 2
    return {
        "scope": "DECLARED_VERIFIED_DIRECT_CROSS_RELEASE_LINKS_ONLY",
        "status": "HOLD" if unknown or aliases_in_conflict or one_role else "PASS",
        "reason_codes": (["UNKNOWN_NOMINAL_KEYS"] if unknown else [])
            + (["PHYSICAL_ENTITY_CROSSES_SPLITS"] if aliases_in_conflict else [])
            + (["NEED_AT_LEAST_TWO_NONEMPTY_ROLES"] if one_role else []),
        "memberships_by_role": dict(sorted(counts.items())),
        "resolved_entity_counts_by_role": {
            role: sum(role in roles for roles in used.values()) for role in sorted(counts)
        },
        "resolved_membership_count": len(seen) - len(unknown),
        "unknown_memberships": sorted(unknown, key=lambda r: (r["role"], r["release_id"], r["nominal_id"])),
        "cross_role_entities": aliases_in_conflict,
    }


def _pinned(path, digest):
    if type(digest) is not str or not SHA.fullmatch(digest):
        raise ValueError("expected externally collected lowercase SHA-256")
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != digest:
        raise ValueError("receipt size or external SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("links", type=Path)
    p.add_argument("memberships", type=Path)
    p.add_argument("--expected-links-sha256", required=True)
    p.add_argument("--expected-memberships-sha256", required=True)
    a = p.parse_args(argv)
    try:
        link_plan = _pinned(a.links, a.expected_links_sha256)
        memberships = _pinned(a.memberships, a.expected_memberships_sha256)
        _fields(link_plan, DIRECT, "frozen link plan")
        _fields(memberships, {"rows"}, "membership receipt")
        result = {**audit({**link_plan, **memberships}), "link_plan_sha256": a.expected_links_sha256,
                  "memberships_sha256": a.expected_memberships_sha256}
    except (ValueError, OSError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
