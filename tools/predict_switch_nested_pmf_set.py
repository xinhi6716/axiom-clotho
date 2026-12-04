#!/usr/bin/env python3
"""Score and form nested switch-time sets from a pinned, already-fitted PMF.

Receipt: {"grid":[...],"rows":[{"wafer_id":...,"cell_id":...,"pmf":[...]}],
"threshold":...}. Omitting threshold gives only a score table; null requests
the complete support; an exact threshold q gives all atoms with score <= q.
The grid must be declared in increasing order and used unchanged by
calibration and deployment. If modelling a beyond-horizon atom, give it its
own last numeric label; the label is an atom, not an observed event time.

Score(atom) is the sum of masses of atoms with strictly higher PMF mass.
Ties enter together. This tool neither fits a PMF nor calibrates a threshold;
a set's model probability or size is not a coverage guarantee.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from . import audit_paired_current_dwell as exact
else:
    import audit_paired_current_dwell as exact


MAX_ATOMS = 129
MAX_ROWS = 4096
MAX_SCORE_CHARS = 2048
MAX_OUTPUT_CHARS = 4_500_000
ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")


def _number(value, max_chars=64):
    if type(value) is str and len(value) <= max_chars and exact.EXACT.fullmatch(value):
        return Fraction(value)
    return exact.number(value)


def _label(value):
    if type(value) is not str or not ID.fullmatch(value):
        raise ValueError("invalid wafer or cell ID")
    return value


def _scores(values, width):
    if type(values) is not list or len(values) != width:
        raise ValueError("expected exactly one probability for each declared grid atom")
    pmf = [_number(x) for x in values]
    if any(p < 0 or p > 1 for p in pmf):
        raise ValueError("PMF probabilities must lie in [0,1]")
    by_mass = {}
    above = Fraction()
    for mass, count in sorted(Counter(pmf).items(), reverse=True):
        by_mass[mass] = above
        above += mass * count
        exact.budget(above)
    if above != 1:
        raise ValueError("PMF must sum exactly to 1")
    return [by_mass[p] for p in pmf]


def audit(raw, expected_sha256):
    if type(raw) is not bytes or not 0 < len(raw) <= exact.MAX_BYTES:
        raise ValueError("expected a nonempty bounded PMF receipt")
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("PMF receipt SHA-256 mismatch")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=exact.unique_fields)
    if type(doc) is not dict or doc.keys() not in (
        {"grid", "rows"}, {"grid", "rows", "threshold"},
    ):
        raise ValueError("expected grid, rows and optional threshold")
    atoms = doc["grid"]
    if type(atoms) is not list or not 1 <= len(atoms) <= MAX_ATOMS:
        raise ValueError("expected a nonempty bounded grid")
    grid = [exact.number(x) for x in atoms]
    if grid[0] < 0 or any(a >= b for a, b in zip(grid, grid[1:])):
        raise ValueError("grid must be nonnegative and strictly increasing")
    grid_labels = [str(x) for x in grid]
    if any(len(label) > 48 for label in grid_labels):
        raise ValueError("canonical grid label exceeds the portable exact-number limit")
    make_sets = "threshold" in doc
    threshold = doc.get("threshold")
    if threshold is not None:
        threshold = _number(threshold, MAX_SCORE_CHARS)
        exact.budget(threshold)
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0,1]")
    rows = doc["rows"]
    if type(rows) is not list or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("expected a nonempty bounded PMF roster")
    seen = set()
    out = []
    output_chars = 0
    for row in rows:
        if type(row) is not dict or row.keys() != {"wafer_id", "cell_id", "pmf"}:
            raise ValueError("each row must provide wafer_id, cell_id and pmf")
        key = (_label(row["wafer_id"]), _label(row["cell_id"]))
        if key in seen:
            raise ValueError("duplicate wafer/cell ID")
        seen.add(key)
        scores = _scores(row["pmf"], len(grid))
        serialized = list(map(str, scores))
        if any(len(value) > MAX_SCORE_CHARS for value in serialized):
            raise ValueError("score exceeds the portable exact-number limit")
        result = {"wafer_id": key[0], "cell_id": key[1], "scores": serialized}
        if make_sets:
            result["predicted_set"] = [
                label for label, score in zip(grid_labels, scores)
                if threshold is None or score <= threshold
            ]
        output_chars += len(json.dumps(result))
        if output_chars > MAX_OUTPUT_CHARS:
            raise ValueError("nested set output exceeds the portable size limit")
        out.append(result)
    result = {
        "scope": "FROZEN_PMF_STRICT_HIGHER_MASS_SETS_NO_COVERAGE_CLAIM",
        "receipt_sha256": digest,
        "fits_performed": 0,
        "grid": grid_labels,
        "rows": out,
    }
    if make_sets:
        result["threshold"] = None if threshold is None else str(threshold)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as receipt:
            result = audit(receipt.read(exact.MAX_BYTES + 1), args.expected_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"nested PMF set unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
