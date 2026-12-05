#!/usr/bin/env python3
"""Bind two-arm replay receipts to each frozen pair and fit artifact.

The plan declares distinct pairs by split, fold, replicate, seed protocol,
layout and common evidence. Both receipts must describe that same context;
the arm-specific fit digests need not coincide. The evidence digest should
cover the ordered query roster and declared replay inputs. This reconciles
declared identities, not model execution, RNG equivalence or independence.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .audit_benchmark_input_parity import HEX, IDENT, entries, fields, pinned, token
else:
    from audit_benchmark_input_parity import HEX, IDENT, entries, fields, pinned, token

IDS = ("split", "fold", "replicate")
DIGESTS = ("seed_protocol_sha256", "layout_sha256", "evidence_sha256")
CONTEXT = (*IDS, *DIGESTS)
BASE = {"pair", *CONTEXT}
MAX_PAIRS = 5_000


def context(row):
    return {name: token(row[name], IDENT if name in IDS else HEX) for name in CONTEXT}


def audit(plan, receipt):
    fields(plan, {"arms", "pairs"})
    fields(receipt, {"runs"})
    arms = tuple(token(x, IDENT) for x in entries(plan["arms"], 2, 2))
    if arms[0] == arms[1]:
        raise ValueError("distinct planned arms are required")
    expected, contexts = {}, set()
    for row in entries(plan["pairs"], 1, MAX_PAIRS):
        fields(row, BASE | {"fit_artifacts"})
        pair, c = token(row["pair"], IDENT), context(row)
        composite = tuple(c.values())
        if pair in expected or composite in contexts:
            raise ValueError("duplicate planned pair identity")
        art = row["fit_artifacts"]
        fields(art, set(arms))
        expected[pair] = (c, {a: token(art[a], HEX) for a in arms})
        contexts.add(composite)

    def label(pair, arm):
        return {"pair": pair, "arm": arm}

    seen, unexpected, conflicts = set(), [], []
    for row in entries(receipt["runs"], 0, 2 * MAX_PAIRS):
        fields(row, BASE | {"arm", "fit_artifact_sha256"})
        pair, arm = token(row["pair"], IDENT), token(row["arm"], IDENT)
        c, fit = context(row), token(row["fit_artifact_sha256"], HEX)
        if (pair, arm) in seen:
            raise ValueError("duplicate receipt for pair and arm")
        seen.add((pair, arm))
        if pair not in expected or arm not in arms:
            unexpected.append(label(pair, arm))
            continue
        expected_c, expected_art = expected[pair]
        difference = {k: {"expected": expected_c[k], "observed": c[k]}
                      for k in CONTEXT if expected_c[k] != c[k]}
        if expected_art[arm] != fit:
            difference["fit_artifact_sha256"] = {"expected": expected_art[arm], "observed": fit}
        if difference:
            conflicts.append({**label(pair, arm), "differences": difference})

    needed = {(p, a) for p in expected for a in arms}
    missing = [label(*key) for key in sorted(needed - seen)]
    sortkey = lambda x: (x["pair"], x["arm"])
    status = "CONTRADICTED" if unexpected or conflicts else "HOLD_MISSING" if missing else "MATCH"
    return {"status": status,
            "scope": "FROZEN_TWO_ARM_PAIR_AND_FIT_IDENTITY_NOT_EXECUTION_ATTESTATION",
            "expected_runs": len(needed), "receipt_rows": len(seen),
            "missing": missing, "unexpected": sorted(unexpected, key=sortkey),
            "conflicts": sorted(conflicts, key=sortkey)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    a = parser.parse_args(argv)
    try:
        result = audit(pinned(a.plan, a.expected_plan_sha256),
                       pinned(a.receipt, a.expected_receipt_sha256))
        result.update(plan_sha256=a.expected_plan_sha256, receipt_sha256=a.expected_receipt_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"paired run provenance unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] != "MATCH")


if __name__ == "__main__":
    raise SystemExit(main())
