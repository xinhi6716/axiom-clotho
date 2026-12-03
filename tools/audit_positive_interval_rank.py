#!/usr/bin/env python3
"""Audit exact rank-one feasibility for strictly positive interval matrices.

The supplied closed Cartesian entry intervals are not probabilities. They
must already represent the desired metrology model; no common gain/offset is
estimated or interpreted as a physical state. Matrices with a nonpositive
lower bound receive a rank-zero check but no rank-one decision.

A positive rank-one matrix factors as r_i/c_j with all factors positive.
An entry [L,U] implies r_i <= U*c_j and c_j <= r_i/L. Exact multiplicative
Bellman–Ford checks these difference constraints without evaluating logs.
A feasible set of node potentials gives a rational outer-product witness;
a directed cycle with product < 1 gives a checkable contradiction.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_affine_nuisance_response_rank import MAX_BYTES, _number, _pair, _unique
else:
    from audit_affine_nuisance_response_rank import MAX_BYTES, _number, _pair, _unique

MAX_DIMENSION = 32
# A certificate multiplies at most 64 terms. Bound each term so rendering
# exact products is safe under Python's default integer string limit.
MAX_ENDPOINT_CHARS = 60


def _endpoint(value):
    if isinstance(value, str) and len(value) > MAX_ENDPOINT_CHARS:
        raise ValueError("entry endpoint exceeds 60 characters")
    return _number(value)


def _parse_matrix(value):
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_DIMENSION:
        raise ValueError("matrix must have 1 to 32 rows")
    result = []
    for row in value:
        if not isinstance(row, list) or not 1 <= len(row) <= MAX_DIMENSION:
            raise ValueError("matrix must have 1 to 32 columns")
        if result and len(row) != len(result[0]):
            raise ValueError("matrix must be rectangular")
        entries = tuple(tuple(map(_endpoint, _pair(cell))) for cell in row)
        if any(lo > hi for lo, hi in entries):
            raise ValueError("entry bounds are reversed")
        result.append(entries)
    return result


def _audit_positive(box):
    m, n = len(box), len(box[0])
    edges = []
    for i, row in enumerate(box):
        for j, (lo, hi) in enumerate(row):
            edges.extend(((m+j, i, hi), (i, m+j, 1/lo)))

    factors = [Fraction(1)]*(m+n)
    paths = [()]*(m+n)
    for _ in range(m+n):
        updated = factors.copy()
        updated_paths = paths.copy()
        changed = None
        for u, v, bound in edges:
            proposal = factors[u]*bound
            if proposal < updated[v]:
                updated[v] = proposal
                updated_paths[v] = (*paths[u], (u, v, bound))
                changed = v
        if changed is None:
            return {
                "rank_one_feasible": True,
                "certificate": {
                    "kind": "EXACT_RATIONAL_OUTER_PRODUCT",
                    "row_factors": list(map(str, factors[:m])),
                    "column_factors": [str(1/q) for q in factors[m:]],
                },
            }
        factors, paths = updated, updated_paths

    # The improving path on pass V must use V edges (otherwise the
    # V−1 pass would already include it). It revisits a vertex; removing
    # any cycle of product >=1 would yield an equally good shorter path,
    # contradicting the strict improvement.
    path = paths[changed]
    first_visit = {}
    for end, (u, _, _) in enumerate(path):
        if u in first_visit:
            cycle = path[first_visit[u]:end]
            break
        first_visit[u] = end
    else:
        cycle = path[first_visit[path[-1][1]]:]
    product = Fraction(1)
    for _, _, bound in cycle:
        product *= bound
    if not product < 1:
        raise RuntimeError("internal certificate error: expected strict cycle")

    def node(k):
        return {"kind": "row", "index": k} if k < m else {"kind": "column", "index": k-m}

    return {
        "rank_one_feasible": False,
        "certificate": {
            "kind": "STRICT_MULTIPLICATIVE_CONTRADICTION",
            "cycle_product": str(product),
            "edges": [
                {"from": node(u), "to": node(v), "factor_bound": str(bound)}
                for u, v, bound in cycle
            ],
        },
    }


def audit(raw, expected_sha256):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("expected bounded raw receipt bytes")
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("receipt bytes do not match the external SHA-256")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict) or obj.keys() != {"matrix_bounds"}:
        raise ValueError("expected exactly matrix_bounds")
    box = _parse_matrix(obj["matrix_bounds"])
    zero = all(lo <= 0 <= hi for row in box for lo, hi in row)
    positive = all(lo > 0 for row in box for lo, _ in row)
    if positive:
        result = _audit_positive(box)
        decision = ("COMPATIBLE_RANK_ONE" if result["rank_one_feasible"]
                    else "EXCLUDED_RANK_AT_MOST_ONE")
    else:
        decision = ("ALL_ZERO_MATRIX_FEASIBLE" if zero
                    else "RANK_ONE_UNDECIDED_REQUIRES_STRICT_POSITIVITY")
        result = {"rank_one_feasible": None, "certificate": None}
    return {
        "scope": "PINNED_CLOSED_CARTESIAN_ENTRY_INTERVALS",
        "receipt_sha256": digest,
        "shape": [len(box), len(box[0])],
        "rank_zero_feasible": zero,
        "decision": decision,
        **result,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as stream:
            result = audit(stream.read(MAX_BYTES+1), args.expected_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"positive interval response rank unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
