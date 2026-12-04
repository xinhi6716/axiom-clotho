#!/usr/bin/env python3
"""Stress PWL scoring by thinning a single acquired branch at frozen indices.

This is an offline numerical sensitivity check, not reconstruction of the
physical curve between raw observations. The two models, voltage gap cap,
and acquisition are identical across resolutions. Ladders contain zero-based
indices in acquisition order, including both ends and all raw mask knots.
A rank reversal is called only when the nonempty paired voltage domains
are exactly the same, not merely equal in length.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from . import evaluate_masked_curve_integral as curve
    from .audit_trace_split_digests import read_bounded
else:
    import evaluate_masked_curve_integral as curve
    from audit_trace_split_digests import read_bounded


MAX_LEVELS = 32
_SCOPE = "SAME_ACQUIRED_BRANCH_FIXED_PWL_REFERENCE_RESOLUTION"


def _domains(prepared):
    """Common segment union, with touching intervals merged canonically."""
    domains = []
    indices = [0, 0, 0]
    while all(i < len(trace) for i, trace in zip(indices, prepared)):
        triplet = [trace[i] for i, trace in zip(indices, prepared)]
        left = max(segment[0][0] for segment in triplet)
        right = min(segment[1][0] for segment in triplet)
        if left < right:
            if domains and domains[-1][1] == left:
                domains[-1] = (domains[-1][0], right)
            else:
                domains.append((left, right))
        for k, segment in enumerate(triplet):
            if segment[1][0] == right:
                indices[k] += 1
    return domains


def _compare(previous, current):
    if previous is None:
        return None
    pd, ps = previous
    cd, cs = current
    if pd != cd:
        return "SUPPORT_CHANGED"
    if not pd:
        return "NO_COMMON_SUPPORT"
    if ps * cs < 0:
        return "SAME_SUPPORT_RANK_FLIP"
    if bool(ps) != bool(cs):
        return "SAME_SUPPORT_TIE_CHANGE"
    return "SAME_SUPPORT_RANK_STABLE"


def audit(payload):
    curve.fields(payload, {"branch", "ladders"})
    branch, levels = payload["branch"], payload["ladders"]
    curve.fields(branch, {"direction", "max_gap_v", *curve.TRACES})
    direction, cap = branch["direction"], curve.exact(branch["max_gap_v"])
    if direction not in ("INCREASING", "DECREASING") or cap <= 0:
        raise ValueError("require a branch direction and positive voltage gap limit")
    if type(levels) is not list or not 1 <= len(levels) <= MAX_LEVELS:
        raise ValueError("expected a bounded nonempty ladder of coarser resolutions")
    rows = [branch[tag] for tag in curve.TRACES]
    if not all(type(x) is list and len(x) >= 2 for x in rows):
        raise ValueError("each trace must have at least two points")
    if sum(map(len, rows)) > curve.MAX_POINTS:
        raise ValueError("maximum total trace points exceeded")
    ascending = direction == "INCREASING"
    observed, candidate, baseline = [curve.segments(x, ascending, cap) for x in rows]
    original = branch["observed"]
    full_indices = list(range(len(original)))
    required = {0, len(original) - 1}
    required.update(i for i, row in enumerate(original) if row[1] is None)
    prev_indices = set(full_indices)
    prepared = [(full_indices, observed)]
    for level in levels:
        if (type(level) is not list or not 2 <= len(level) < len(prev_indices)
                or any(type(i) is not int or not 0 <= i < len(original) for i in level)
                or any(left >= right for left, right in zip(level, level[1:]))):
            raise ValueError("each ladder level must retain a proper sorted subset")
        selected = set(level)
        if not selected < prev_indices:
            raise ValueError("each ladder level must be nested within the previous level")
        if not required <= selected:
            raise ValueError("each ladder level must retain endpoints and all raw mask knots")
        prepared.append((level, curve.segments([original[i] for i in level], ascending, cap)))
        prev_indices = selected

    records = []
    full = previous = None
    for indices, reference in prepared:
        traces = [reference, candidate, baseline]
        domain = _domains(traces)
        common, a_int, b_int = curve._paired_support(traces)
        obs_width = curve.eligible_width(reference)
        a_mae, b_mae = (a_int / common, b_int / common) if common else (None, None)
        delta = a_mae - b_mae if common else None
        sign = (delta > 0) - (delta < 0) if common else None
        current = (domain, sign)
        records.append({
            "retained_indices": indices,
            "common_intervals_v": [[str(a), str(b)] for a, b in domain],
            "common_width_v": str(common),
            "reference_width_v": str(obs_width),
            "common_fraction_of_reference": curve._format(common / obs_width if obs_width else None),
            "candidate_mae_a": curve._format(a_mae),
            "baseline_mae_a": curve._format(b_mae),
            "delta_mae_a": curve._format(delta),
            "comparison_to_previous": _compare(previous, current),
            "comparison_to_full": _compare(full, current),
        })
        if full is None:
            full = current
        previous = current
    return {"scope": _SCOPE, "levels": records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolution_json", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        raw = read_bounded(args.resolution_json)
        if not 0 < len(raw) <= curve.MAX_BYTES:
            raise ValueError("resolution JSON must be nonempty and bounded")
        digest = hashlib.sha256(raw).hexdigest()
        if not re.fullmatch(r"[a-f0-9]{64}", args.expected_sha256) or digest != args.expected_sha256:
            raise ValueError("resolution JSON SHA-256 mismatch")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=curve.unique_fields))
        result["input_sha256"] = digest
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        print(json.dumps({"scope": _SCOPE, "status": "HOLD", "reason": str(exc)}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
