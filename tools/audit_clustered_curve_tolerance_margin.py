#!/usr/bin/env python3
"""Compare equal-cluster and equal-row tolerance misses on one shared support.

Each cluster is one matched evaluation unit. The macro estimand averages its
within-cluster miss fractions, giving one vote to each declared unit; the
row-weighted comparator weights by recorded row count. Both use the exact
same frozen residuals and calibration displacement. Clusters are supplied
and pinned, not inferred to be independent. No fitting or physical claims.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_curve_threshold_loss import (
        MAX_BYTES, MAX_ROWS, ROW_ID, _bands, _fields, _margin_events, unique_pairs,
    )
else:
    from audit_paired_curve_threshold_loss import (
        MAX_BYTES, MAX_ROWS, ROW_ID, _bands, _fields, _margin_events, unique_pairs,
    )


def _events(clusters):
    if type(clusters) is not dict or not 1 <= len(clusters) <= MAX_ROWS:
        raise ValueError("expected bounded nonempty matched clusters")
    if any(type(rows) is not dict or not rows for rows in clusters.values()):
        raise ValueError("every cluster needs matched rows")
    row_count = sum(map(len, clusters.values()))
    if row_count > MAX_ROWS:
        raise ValueError("too many matched rows across clusters")
    points = defaultdict(lambda: [Fraction(), Fraction(), 0, 0])
    macro = Fraction()
    micro = 0
    for cluster, rows in clusters.items():
        if ROW_ID.fullmatch(cluster) is None:
            raise ValueError("invalid cluster identifier")
        constant, events = _margin_events(rows)
        weight = Fraction(1, len(clusters)*len(rows))
        macro += constant*weight
        micro += constant
        for p, (start, end) in events.items():
            item = points[p]
            item[0] += start*weight
            item[1] += end*weight
            item[2] += start
            item[3] += end
    return points, macro, micro, row_count


def audit(raw_bytes, expected_sha256):
    if type(raw_bytes) is not bytes or not 0 < len(raw_bytes) <= MAX_BYTES:
        raise ValueError("receipt must be nonempty and within byte cap")
    pin = sha256(raw_bytes).hexdigest()
    if pin != expected_sha256:
        raise ValueError("receipt SHA-256 differs from external pin")
    doc = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=unique_pairs)
    _fields(doc, {"support", "clusters"})
    bands = _bands(doc["support"])
    events, macro, micro, n = _events(doc["clusters"])
    for lo, hi in bands:
        events[lo]
        events[hi]
    points = sorted(events)
    band_idx = 0
    attained = {}
    for i, x in enumerate(points):
        while band_idx < len(bands) and bands[band_idx][1] < x:
            band_idx += 1
        if band_idx == len(bands):
            break
        lo, hi = bands[band_idx]
        m_start, m_end, r_start, r_end = events[x]
        at_macro, at_micro = macro+m_start, micro+r_start
        macro, micro = at_macro-m_end, at_micro-r_end
        if x < lo:
            continue
        attained.setdefault((at_macro, Fraction(at_micro, n)), (x, "CLOSED_POINT"))
        if x < hi:
            attained.setdefault((macro, Fraction(micro, n)), ((x+points[i+1])/2, "OPEN_CELL"))
    pairs = sorted(attained)
    return {
        "scope": "FROZEN_MACRO_AND_ROW_TOLERANCE_MISS_FRACTION_B_MINUS_A_SHARED_DISPLACEMENT_NO_FIT",
        "sha256": pin, "fits_performed": 0, "rows": n, "clusters": len(doc["clusters"]),
        "attained_margin_pairs": [
            {"macro_margin": str(m), "row_weighted_margin": str(r),
             "displacement": str(attained[m, r][0]), "cell_kind": attained[m, r][1]}
            for m, r in pairs
        ],
        "possible": {
            "strict_rank_reversal": any(a*b < 0 for a, b in pairs),
            "macro_tie": any(a == 0 for a, _ in pairs),
            "row_weighted_tie": any(b == 0 for _, b in pairs),
            "both_tie": (0, 0) in attained,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as h:
            r = audit(h.read(MAX_BYTES+1), args.expected_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"clustered curve tolerance audit unavailable: {exc}\n")
    print(json.dumps(r, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
