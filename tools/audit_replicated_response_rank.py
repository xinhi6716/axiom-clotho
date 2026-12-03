#!/usr/bin/env python3
"""Compare repeated derivative boxes at one predeclared preparation center.

One scalar state implies rank <= 1 within a repeat under the assumptions of
the existing audit. A common Jacobian is an additional, stronger replication
assumption: protocol, slopes' units, response definitions and state-preparing
conditions must be the same. A declared protocol digest is not a physical
identity check or evidence of statistically independent measurements.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_joint_response_rank import solve_boxes
    from .audit_multi_response_rank import ID, audit as audit_minors, unique_fields
else:
    from audit_joint_response_rank import solve_boxes
    from audit_multi_response_rank import ID, audit as audit_minors, unique_fields

MAX_BYTES = 1_048_576
MAX_REPEATS = 12
SHA256 = re.compile(r"[a-f0-9]{64}\Z")


def _sha(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def audit(raw, expected_sha256):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("manifest must be bounded raw bytes")
    if not _sha(expected_sha256) or sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("manifest does not match the external SHA-256")
    r = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(r, dict) or r.keys() != {"protocol_sha256", "feature_ids", "repeats"}:
        raise ValueError("expected one protocol digest, a feature roster, and repeats")
    if not _sha(r["protocol_sha256"]):
        raise ValueError("expected a declared protocol SHA-256")
    reps = r["repeats"]
    if not isinstance(reps, list) or not 2 <= len(reps) <= MAX_REPEATS:
        raise ValueError("require two to twelve named repetitions")
    ids = r["feature_ids"]
    seen, summaries, mapped = set(), [], {}
    for rep in reps:
        if not isinstance(rep, dict) or rep.keys() != {"repeat_id", "axes"}:
            raise ValueError("expected a repeat ID and its two ordered preparation axes")
        key = rep["repeat_id"]
        if not isinstance(key, str) or not ID.fullmatch(key) or key in seen:
            raise ValueError("invalid or duplicate repeat ID")
        seen.add(key)
        screen = audit_minors({"feature_ids": ids, "axes": rep["axes"]})
        boxes = screen["jacobian_entry_intervals"]
        summaries.append({"repeat_id": key, "inconsistent_entries": screen["inconsistent_entries"],
                          "scalar_rank_compatible": None})
        if boxes is not None:
            rows = [tuple(tuple(map(Fraction, bounds)) for bounds in boxes[f]) for f in ids]
            summaries[-1]["scalar_rank_compatible"] = solve_boxes(rows)[1] is not None
            mapped[key] = rows

    result = {
        "scope": "COMMON_CENTER_JACOBIAN_CONDITIONAL_ON_DECLARED_PROTOCOL_AND_BOUNDS",
        "manifest_sha256": expected_sha256,
        "declared_protocol_sha256": r["protocol_sha256"],
        "feature_ids": ids,
        "repeat_summaries": summaries,
        "shared_direction_compatible": None,
        "between_repeat_conflicts": [],
        "common_jacobian_intervals": None,
        "witness": None,
        "decision": "HOLD_WITHIN_REPEAT_CONFLICT",
    }
    if len(mapped) != len(reps):
        return result

    sets = list(mapped.values())
    result["shared_direction_compatible"] = (
        solve_boxes([row for rows in sets for row in rows])[1] is not None
    )
    result["decision"] = "HOLD_BETWEEN_REPEAT_CONFLICT"
    common = []
    for i, f in enumerate(ids):
        row = []
        for axis in (0, 1):
            lows = {k: v[i][axis][0] for k, v in mapped.items()}
            highs = {k: v[i][axis][1] for k, v in mapped.items()}
            lo, hi = max(lows.values()), min(highs.values())
            row.append((lo, hi))
            if lo > hi:
                result["between_repeat_conflicts"].append({
                    "feature_id": f, "axis_index": axis,
                    "required_lower_limit": str(lo), "required_upper_limit": str(hi),
                    "lower_limit_repeat_ids": sorted(k for k, v in lows.items() if v == lo),
                    "upper_limit_repeat_ids": sorted(k for k, v in highs.items() if v == hi),
                })
        common.append(tuple(row))
    if result["between_repeat_conflicts"]:
        return result

    result["common_jacobian_intervals"] = {
        f: [list(map(str, interval)) for interval in row] for f, row in zip(ids, common)
    }
    _, witness = solve_boxes(common)
    if witness is None:
        result["decision"] = "COMMON_SCALAR_JACOBIAN_EXCLUDED"
    else:
        kind, slope, points = witness
        result["decision"] = "COMMON_SCALAR_JACOBIAN_COMPATIBLE"
        result["witness"] = {
            "kind": kind, "slope": str(slope) if slope is not None else None,
            "jacobian_rows": {f: list(map(str, p)) for f, p in zip(ids, points)},
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.manifest.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        result = audit(raw, args.expected_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"replicated response rank unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["decision"].startswith("HOLD_"))


if __name__ == "__main__":
    raise SystemExit(main())
