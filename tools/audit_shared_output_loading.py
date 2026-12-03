#!/usr/bin/env python3
"""Exact shared output loading for two predeclared responses across centers.

If F_c = G(z_c) and z_c is scalar, the local chain rule gives J_c =
G'(z_c) grad(z_c). A center can have its own rank-one J_c and even the same
input direction as other centers while its output direction changes. Only
if a common projected output loading is hypothesized (e.g. same latent
state, common differentiable response map) must the selected horizontal
2-by-(2C) concatenation admit rank <= 1. The test does not establish state
matching, units, a common physical map, or the rank of unselected outputs.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_joint_response_rank import solve_boxes
    from .audit_multi_response_rank import ID, audit as audit_minors, unique_fields
    from .audit_replicated_response_rank import MAX_BYTES, MAX_REPEATS, _sha
else:
    from audit_joint_response_rank import solve_boxes
    from audit_multi_response_rank import ID, audit as audit_minors, unique_fields
    from audit_replicated_response_rank import MAX_BYTES, MAX_REPEATS, _sha


def audit(raw, expected_sha256):
    if (not isinstance(raw, bytes) or len(raw) > MAX_BYTES
            or not _sha(expected_sha256) or sha256(raw).hexdigest() != expected_sha256):
        raise ValueError("expected a bounded raw manifest with matching external SHA-256")
    r = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(r, dict) or r.keys() != {
            "protocol_sha256", "feature_ids", "output_pair", "centers"}:
        raise ValueError("expected protocol digest, feature roster, selected output pair, and centers")
    ids, outputs, centers = r["feature_ids"], r["output_pair"], r["centers"]
    if not _sha(r["protocol_sha256"]):
        raise ValueError("invalid declared protocol digest")
    if (not isinstance(ids, list) or not isinstance(outputs, list) or len(outputs) != 2
            or any(not isinstance(k, str) or k not in ids for k in outputs)
            or outputs[0] == outputs[1]):
        raise ValueError("expected two distinct predeclared outputs from the roster")
    if not isinstance(centers, list) or not 2 <= len(centers) <= MAX_REPEATS:
        raise ValueError("require two to twelve centers")

    result = {
        "scope": "PROJECTED_SHARED_OUTPUT_LOADING_CONDITIONAL_ON_DECLARED_BOXES",
        "manifest_sha256": expected_sha256,
        "declared_protocol_sha256": r["protocol_sha256"],
        "feature_ids": ids,
        "output_pair": outputs,
        "centers": [],
        "common_input_direction_compatible": None,
        "shared_output_loading_compatible": None,
        "loading_direction_branches": None,
        "output_rank_witness": None,
        "decision": "HOLD_INCONSISTENT_ENTRY_BOUNDS",
    }
    seen, full, projected, column_ids = set(), [], [], []
    for c in centers:
        if not isinstance(c, dict) or c.keys() != {"center_id", "axes"}:
            raise ValueError("expected center ID and two ordered preparation axes")
        name = c["center_id"]
        if not isinstance(name, str) or not ID.fullmatch(name) or name in seen:
            raise ValueError("invalid or duplicate center ID")
        seen.add(name)
        screen = audit_minors({"feature_ids": ids, "axes": c["axes"]})
        entries = screen["jacobian_entry_intervals"]
        summary = {"center_id": name, "rank_one_compatible": None,
                   "inconsistent_entries": screen["inconsistent_entries"]}
        result["centers"].append(summary)
        if entries is None:
            continue
        boxes = {key: [tuple(map(Fraction, q)) for q in row] for key, row in entries.items()}
        rows = [boxes[key] for key in ids]
        summary["rank_one_compatible"] = solve_boxes(rows)[1] is not None
        full.extend(rows)
        for axis in (0, 1):
            projected.append(tuple(boxes[k][axis] for k in outputs))
            column_ids.append((name, axis))
    if any(c["inconsistent_entries"] for c in result["centers"]):
        return result

    # Each projected COLUMN is a two-dimensional vector. Putting it in
    # the row solver is transposition, not an input direction comparison.
    result["common_input_direction_compatible"] = solve_boxes(full)[1] is not None
    branches, wit = solve_boxes(projected)
    result["loading_direction_branches"] = branches
    result["shared_output_loading_compatible"] = wit is not None
    if wit is None:
        result["decision"] = "PROJECTED_SHARED_OUTPUT_LOADING_EXCLUDED"
    else:
        kind, slope, points = wit
        result["decision"] = "PROJECTED_SHARED_OUTPUT_LOADING_COMPATIBLE"
        result["output_rank_witness"] = {
            "kind": kind, "second_per_first_feature_slope": None if slope is None else str(slope),
            "projected_columns": [
                {"center_id": name, "axis_index": axis,
                 "derivative_by_output": dict(zip(outputs, map(str, point)))}
                for (name, axis), point in zip(column_ids, points)
            ],
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.manifest.open("rb") as f:
            raw = f.read(MAX_BYTES + 1)
        report = audit(raw, args.expected_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"shared output loading unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(report["decision"].startswith("HOLD_"))


if __name__ == "__main__":
    raise SystemExit(main())
