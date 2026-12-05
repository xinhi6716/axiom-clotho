#!/usr/bin/env python3
"""Bound A-minus-B binary risks over an externally pinned assigned roster.

Every physical owner has both arms, but their assigned trial counts may
differ. Unknowns (including missing receipts) are allowed either binary
state; owners receive equal weight. Assigned-roster bounds are descriptive,
not sampling intervals, causal identification or randomization inference.
The optional per-arm allowance is an asserted absolute risk discrepancy,
not inferred from the receipt; absent bounds cannot support an adjusted sign.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .audit_benchmark_input_parity import IDENT, token
    from .predict_curve_from_saved_ridge import exact, fields, items, pinned, query_number
else:
    from audit_benchmark_input_parity import IDENT, token
    from predict_curve_from_saved_ridge import exact, fields, items, pinned, query_number

CAP = 10_000
ARMS = ("A", "B")
OUTCOMES = ("POSITIVE", "NEGATIVE", "UNRESOLVED")
TRIAL = {"attempt_id", "owner", "arm"}


def identity(row):
    attempt = token(row["attempt_id"], IDENT)
    owner = token(row["owner"], IDENT)
    arm = row["arm"]
    if arm not in ARMS:
        raise ValueError("unsupported arm")
    return attempt, (owner, arm)


def mean(xs):
    acc = Fraction(0)
    for x in xs:
        acc = exact(acc + x)
    return exact(acc / len(xs))


def pair(a, b):
    return exact(a[0] - b[1]), exact(a[1] - b[0])


def enlarge(interval, e):
    return max(0, exact(interval[0] - e)), min(1, exact(interval[1] + e))


def serial(interval):
    return None if interval is None else list(map(str, interval))


def audit(plan, receipt):
    fields(plan, {"attempts", "allowance"})
    fields(receipt, {"attempts"})
    allowance = plan["allowance"]
    if allowance is not None:
        fields(allowance, set(ARMS))
        allowance = {a: query_number(allowance[a]) for a in ARMS}
        if any(not 0 <= e <= 1 for e in allowance.values()):
            raise ValueError("allowance outside [0,1]")

    assigned = {}
    owner_arms = defaultdict(lambda: defaultdict(list))
    for row in items(plan["attempts"], 2, CAP):
        fields(row, TRIAL)
        attempt, (owner, arm) = identity(row)
        if attempt in assigned:
            raise ValueError("duplicate assigned attempt")
        assigned[attempt] = owner, arm
        owner_arms[owner][arm].append(attempt)
    if any(set(arms) != set(ARMS) for arms in owner_arms.values()):
        raise ValueError("each assigned owner must have both arms")

    observed = {}
    conflicts = []
    for row in items(receipt["attempts"], 0, CAP):
        fields(row, TRIAL | {"outcome"})
        attempt, group = identity(row)
        outcome = row["outcome"]
        if outcome not in OUTCOMES:
            raise ValueError("unsupported binary outcome")
        if attempt in observed:
            raise ValueError("duplicate observed attempt")
        observed[attempt] = group, outcome
        if attempt not in assigned:
            conflicts.append({"attempt_id": attempt, "reason": "UNPLANNED_ATTEMPT"})
        elif assigned[attempt] != group:
            conflicts.append({"attempt_id": attempt, "reason": "WRONG_OWNER_OR_ARM",
                              "planned": assigned[attempt], "observed": group})

    detail, bounds, adjusted, cc = [], [], [], []
    for owner, arms in sorted(owner_arms.items()):
        acc = {}
        for arm, attempts in arms.items():
            n, s, u, missing = len(attempts), 0, 0, []
            for attempt in attempts:
                row = observed.get(attempt)
                if row is None or row[0] != (owner, arm):
                    missing.append(attempt)
                    u += 1
                else:
                    s += row[1] == "POSITIVE"
                    u += row[1] == "UNRESOLVED"
            risk = Fraction(s, n), Fraction(s + u, n)
            known = None if n == u else Fraction(s, n-u)
            acc[arm] = risk, known
            detail.append({"owner": owner, "arm": arm, "assigned": n, "positive": s,
                           "negative": n-s-u, "unknown": u, "missing": sorted(missing),
                           "risk": serial(risk)})
        a, b = (acc[x] for x in ARMS)
        bounds.append(pair(a[0], b[0]))
        if allowance is not None:
            adjusted.append(pair(enlarge(a[0], allowance["A"]), enlarge(b[0], allowance["B"])))
        if a[1] is not None and b[1] is not None:
            cc.append(exact(a[1]-b[1]))

    def macro(rows):
        return tuple(mean(part) for part in zip(*rows))

    crude = macro(bounds)
    alt = None if allowance is None else macro(adjusted)
    if conflicts:
        status = "CONTRADICTED_RECEIPT"
        crude = alt = None
    elif alt is None:
        status = "HOLD_ALLOWANCE_UNSPECIFIED"
    elif alt[0] > 0:
        status = "A_HIGHER_UNDER_DECLARED_BOUNDS"
    elif alt[1] < 0:
        status = "B_HIGHER_UNDER_DECLARED_BOUNDS"
    else:
        status = "NO_STRICT_DIRECTION"

    return {"scope": "DESCRIPTIVE_EQUAL_OWNER_ASSIGNED_RISK_NOT_RANDOMIZATION_INFERENCE",
            "status": status,
            "owner_count": len(owner_arms),
            "assigned_risk_difference": serial(crude),
            "allowance_adjusted_risk_difference": serial(alt),
            "complete_case_diagnostic": (str(mean(cc)) if not conflicts and len(cc) == len(owner_arms) else None),
            "arms": sorted(detail, key=lambda x: (x["owner"], x["arm"])),
            "conflicts": sorted(conflicts, key=lambda x: x["attempt_id"])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "receipt"):
        p.add_argument(key, type=Path)
        p.add_argument("--expected-" + key + "-sha256", required=True)
    a = p.parse_args()
    try:
        result = audit(pinned(a.plan, a.expected_plan_sha256), pinned(a.receipt, a.expected_receipt_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        p.exit(2, f"assigned-risk audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] in {"CONTRADICTED_RECEIPT", "HOLD_ALLOWANCE_UNSPECIFIED"})


if __name__ == "__main__":
    raise SystemExit(main())
