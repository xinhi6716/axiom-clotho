#!/usr/bin/env python3
"""Bound paired switching-voltage error advantage with one common truth bracket."""
import argparse
import json
import os
import stat
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

from audit_iv_switching_brackets import _id, _keys, _number, _unique

_SCHEMA = "iv-switching-advantage-v1"
_MAX_BYTES = 4 * 1024 * 1024
_MAX_ATTEMPTS = 20000


def _bounds(left, right, baseline, candidate):
    def advantage(truth):
        return abs(baseline - truth) - abs(candidate - truth)

    return tuple(sorted((advantage(left), advantage(right))))


def _state(lower, upper):
    if lower > 0:
        return "candidate_strictly_better"
    if upper < 0:
        return "baseline_strictly_better"
    if lower == upper == 0:
        return "exact_tie"
    return "strict_order_not_identified"


def audit(manifest):
    _keys(manifest, ("schema", "trajectories"))
    if manifest["schema"] != _SCHEMA:
        raise ValueError("unsupported schema")
    rows = manifest["trajectories"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= _MAX_ATTEMPTS:
        raise ValueError("expected bounded nonempty attempted trajectory roster")
    seen = set()
    results = []
    counts = Counter()
    for row in rows:
        _keys(row, ("trajectory", "observed_bracket", "baseline", "candidate"))
        name = _id(row["trajectory"])
        if name in seen:
            raise ValueError("duplicate attempted trajectory")
        seen.add(name)
        bracket = row["observed_bracket"]
        values = [row["baseline"], row["candidate"]]
        points = [None if v is None else Fraction(_number(v)) for v in values]
        observed = None
        if bracket is not None:
            if not isinstance(bracket, list) or len(bracket) != 2:
                raise ValueError("observed_bracket must be null or [lower, upper]")
            observed = tuple(Fraction(_number(v)) for v in bracket)
            if observed[0] > observed[1]:
                raise ValueError("observed bracket must be sorted by voltage")
        result = {"trajectory": name, "missing_observed_bracket": observed is None,
                  "missing_baseline": points[0] is None, "missing_candidate": points[1] is None,
                  "advantage_lower": None, "advantage_upper": None,
                  "state": "unavailable"}
        if observed is not None and None not in points:
            lower, upper = _bounds(*observed, *points)
            result.update(advantage_lower=str(lower), advantage_upper=str(upper),
                          state=_state(lower, upper))
        counts[result["state"]] += 1
        results.append(result)
    return {"schema": _SCHEMA, "attempted_trajectories": len(rows),
            "jointly_comparable_trajectories": len(rows) - counts["unavailable"],
            "counts": dict(counts), "trajectories": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    try:
        fd = os.open(args.manifest, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("manifest input must be a regular file")
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("manifest exceeds 4 MiB")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"switching-advantage: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
