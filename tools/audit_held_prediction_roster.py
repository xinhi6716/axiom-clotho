#!/usr/bin/env python3
"""Reconcile exact held-row accounting across model arms before scoring.

The predeclared JSON plan is {"arms": [...], "rows": [...]}. Each planned row
has repeat, outer_fold, and source_row string IDs. The independently pinned
execution receipt is {"attempts": [...]}; each attempt adds arm, status
(PREDICTED or FAILED), and failure_code (null for PREDICTED, an ID otherwise).
Use one receipt entry per held row per arm, including failures. Repeated CV
must explicitly schedule each repeat. IDs are case sensitive and not normalized.

PASS certifies accounting only. Check score_coverage_status separately before
computing scores. For a shell guard ahead of scoring all held rows, use
--require-complete-score-coverage: exit 0 means complete reported coverage,
exit 1 means structurally accounted but incomplete reported coverage, and
exit 2 means HOLD (unreconciled or invalid inputs). Without this flag, exit
0 means attempt accounting passed regardless of score coverage. The JSON
accounting/coverage results are identical with and without the flag.
Neither file verifies what data went into a model fit, the truth of a reported
status, or the validity or presence of the prediction
value. Bind receipts to verified output at the producer boundary.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields

KEYS = ("repeat", "outer_fold", "source_row")
ID = re.compile(r"[A-Za-z0-9_.:-]{1,96}\Z")
SHA = re.compile(r"[a-f0-9]{64}\Z")
MAX_ARMS, MAX_ROWS, MAX_ATTEMPTS = 32, 20_000, 100_000
MAX_BYTES = 32_000_000
DIAGNOSTIC_LIMIT = 20


def _fields(obj, names):
    if type(obj) is not dict or obj.keys() != set(names):
        raise ValueError("unexpected receipt fields")


def _sequence(obj, low, high, label):
    if type(obj) is not list or not low <= len(obj) <= high:
        raise ValueError(f"invalid {label} count")
    return obj


def _id(value):
    if type(value) is not str or not ID.fullmatch(value):
        raise ValueError("expected an exact bounded string ID")
    return value


def _key(row):
    return tuple(_id(row[k]) for k in KEYS)


def reconcile(plan, receipt):
    """Check exact attempt identity and separate eligibility from score coverage."""
    _fields(plan, ("arms", "rows"))
    _fields(receipt, ("attempts",))
    arms = tuple(sorted(map(_id, _sequence(plan["arms"], 1, MAX_ARMS, "arm"))))
    if len(set(arms)) != len(arms):
        raise ValueError("duplicate expected arm")
    rows = _sequence(plan["rows"], 1, MAX_ROWS, "held row")
    if len(rows) * len(arms) > MAX_ATTEMPTS:
        raise ValueError("planned attempt count exceeds limit")
    expected = set()
    for row in rows:
        _fields(row, KEYS)
        key = _key(row)
        if key in expected:
            raise ValueError("duplicate expected held key")
        expected.add(key)
    # A row in one CV pass belongs to exactly one held fold, even if repeated
    # CV has a different fold assignment in another pass.
    if len({(repeat, source) for repeat, _, source in expected}) != len(expected):
        raise ValueError("expected source row held in multiple folds of one repeat")

    counts = Counter()
    predicted = set()
    for row in _sequence(receipt["attempts"], 0, MAX_ATTEMPTS, "actual attempt"):
        _fields(row, (*KEYS, "arm", "status", "failure_code"))
        arm, key = _id(row["arm"]), _key(row)
        status, reason = row["status"], row["failure_code"]
        if status == "PREDICTED" and reason is None:
            predicted.add((arm, key))
        elif status == "FAILED":
            _id(reason)
        else:
            raise ValueError("expected PREDICTED with null reason or FAILED with failure code")
        counts[(arm, key)] += 1

    scheduled = {(arm, key) for arm in arms for key in expected}
    missing = scheduled - counts.keys()
    extra = counts.keys() - scheduled
    duplicate = {key for key, count in counts.items() if count > 1}
    pass_check = not (missing or extra or duplicate)
    by_arm = {}
    joint = None
    for arm in arms:
        unambiguous = {key for key in expected if counts[arm, key] == 1}
        available = {key for key in unambiguous if (arm, key) in predicted}
        joint = available if joint is None else joint & available
        by_arm[arm] = {"expected": len(expected), "accounted_once": len(unambiguous),
                       "predicted_once": len(available), "failed_once": len(unambiguous - available)}

    def summary(items):
        return {"count": len(items), "sample": [
            {"arm": arm, **dict(zip(KEYS, key))}
            for arm, key in sorted(items)[:DIAGNOSTIC_LIMIT]
        ]}

    return {
        "scope": "HELD_ATTEMPT_ACCOUNTING_ONLY",
        "status": "PASS" if pass_check else "HOLD",
        "held_rows_per_arm": len(expected),
        "by_arm": by_arm,
        "missing": summary(missing),
        "unexpected": summary(extra),
        "duplicated": summary(duplicate),
        "joint_predicted_rows": len(joint) if pass_check else None,
        "score_coverage_status": ("NOT_EVALUATED" if not pass_check else
                                  "COMPLETE" if len(joint) == len(expected) else
                                  "PARTIAL" if joint else "NONE"),
    }


def _pinned(path, digest):
    if not SHA.fullmatch(digest):
        raise ValueError("expected an external lowercase SHA-256")
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != digest:
        raise ValueError("receipt size or external SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-receipt-sha256", required=True)
    parser.add_argument("--require-complete-score-coverage", action="store_true",
                        help="exit 1 on accounted but incomplete joint prediction coverage")
    args = parser.parse_args(argv)
    try:
        result = reconcile(_pinned(args.plan, args.expected_plan_sha256),
                           _pinned(args.receipt, args.expected_receipt_sha256))
        result.update(plan_sha256=args.expected_plan_sha256,
                      receipt_sha256=args.expected_receipt_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    if result["status"] != "PASS":
        return 2
    if args.require_complete_score_coverage and result["score_coverage_status"] != "COMPLETE":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
