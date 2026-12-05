#!/usr/bin/env python3
"""Audit a frozen roster's paired binary-event contrast over declared worlds.

Receipt fields: endpoint_id (one predeclared binary event), roster (a list of
{"pair_id":"...", "device_id":"..."} rows), world_ids (the frozen nonempty
world roster), and world_masks (one object per world ID, each mapping every
pair ID to a nonempty list from FF, FS, SF, SS). First letter is the control
outcome and second is treatment; S denotes occurrence of the named event.
Use all four classes for a fully unresolved pair, not an omitted pair.

Each world must be qualified upstream. Corners are sharp only if the
relevant combinations of per-pair classes are jointly feasible in that
world; without such evidence these are outer bounds over the declared
worlds, not proof of global coverage, measurement validity, or causality.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

MAX_BYTES = 1_500_000
CONTRAST = {"FF": 0, "FS": 1, "SF": -1, "SS": 0}
SCOPE = "DECLARED_SHARED_WORLDS_CONDITIONAL_PRODUCT_OUTER_BOUND"


def _require_keys(value, keys, label):
    if type(value) is not dict or value.keys() != keys:
        raise ValueError(f"{label} has missing or unexpected fields")


def _identifier(value, label):
    if (type(value) is not str or not value.strip() or len(value) > 128
            or any(ord(c) < 32 or ord(c) == 127 or 0xD800 <= ord(c) <= 0xDFFF
                   for c in value)):
        raise ValueError(f"invalid {label}")
    return value


def _nonempty_list(value, label):
    if type(value) is not list or not value:
        raise ValueError(f"{label} must be a nonempty list")
    return value


def _unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON field")
        obj[key] = value
    return obj


def audit(payload):
    """Return exact rational bounds; reject structurally incomplete receipts."""
    _require_keys(payload, {"endpoint_id", "roster", "world_ids", "world_masks"}, "receipt")
    endpoint = _identifier(payload["endpoint_id"], "endpoint ID")
    roster = {}
    for row in _nonempty_list(payload["roster"], "pair roster"):
        _require_keys(row, {"pair_id", "device_id"}, "roster row")
        pair, device = (_identifier(row[k], k) for k in ("pair_id", "device_id"))
        if pair in roster:
            raise ValueError("duplicate pair ID in frozen roster")
        roster[pair] = device
    counts = Counter(roster.values())
    worlds = {}
    for world in _nonempty_list(payload["world_ids"], "world roster"):
        world = _identifier(world, "world ID")
        if world in worlds:
            raise ValueError("duplicate world ID in frozen roster")
        worlds[world] = None
    _require_keys(payload["world_masks"], worlds.keys(), "world-mask roster")

    weights = {device: Fraction(1, n * len(counts)) for device, n in counts.items()}
    union = {pair: set() for pair in roster}
    rows = []
    for world in worlds:
        masks = payload["world_masks"][world]
        _require_keys(masks, roster.keys(), "pair-mask roster in a world")
        low_device, high_device = Counter(), Counter()
        for pair, device in roster.items():
            classes = _nonempty_list(masks[pair], "pair class mask")
            if (len(classes) > len(CONTRAST)
                    or any(type(c) is not str or c not in CONTRAST for c in classes)
                    or len(classes) != len(set(classes))):
                raise ValueError("invalid or duplicate pair class in a mask")
            union[pair].update(classes)
            possible = [CONTRAST[c] for c in classes]
            low_device[device] += min(possible)
            high_device[device] += max(possible)
        lo, hi = (sum((device_total[g] * w for g, w in weights.items()), Fraction())
                  for device_total in (low_device, high_device))
        rows.append((world, lo, hi))

    low = min(rows, key=lambda r: (r[1], r[0]))
    high = min(rows, key=lambda r: (-r[2], r[0]))
    # Diagnostics: what would happen if per-pair marginal worlds could mix.
    marginal = [
        sum((choose(CONTRAST[c] for c in classes) * weights[roster[pair]]
             for pair, classes in union.items()), Fraction())
        for choose in (min, max)
    ]
    return {
        "status": "BOUNDED",
        "scope": SCOPE,
        "endpoint_id": endpoint,
        "orientation": "TREATMENT_MINUS_CONTROL",
        "weighting": "EQUAL_DEVICE_THEN_EQUAL_PLANNED_PAIR_WITHIN_DEVICE",
        "world_count": len(worlds),
        "device_count": len(counts),
        "planned_pair_count": len(roster),
        "contrast": [str(low[1]), str(high[2])],
        "marginal_union_contrast": list(map(str, marginal)),
        "extremizing_product_world_ids": [low[0], high[0]],
        "world_bounds": [{"world_id": w, "contrast": [str(l), str(h)]} for w, l, h in rows],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--expected-sha256", required=True)
    args = p.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            raw = f.read(MAX_BYTES + 1)
        if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != args.expected_sha256:
            raise ValueError("receipt size or external SHA-256 mismatch")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "BOUNDED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
