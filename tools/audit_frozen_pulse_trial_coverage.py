#!/usr/bin/env python3
"""Reconcile a fixed pulse acquisition roster with declared capture receipts.

Slots are scoped to each attempt and identify the owner, phase, signed
terminal/trigger role and physical channel. The result is a coverage check,
not evidence of waveform contents, sensor independence, or device outcomes.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

if __package__:
    from .audit_benchmark_input_parity import IDENT, fields, pinned, token
else:
    from audit_benchmark_input_parity import IDENT, fields, pinned, token


IDENTITY = ("attempt_id", "slot_id", "owner", "phase", "role", "channel")
PHASES = ("PRE", "TRIGGER", "POST")
ROLES = ("TERMINAL_V_SIGNED", "TERMINAL_I_SIGNED", "TRIGGER_MARKER")
STATUSES = ("VALID", "FATAL", "UNRESOLVED", "NOT_CAPTURED")
MAX_SLOTS = 12000


def parse_slots(document, *, observed):
    fields(document, {"slots"})
    rows = document["slots"]
    if type(rows) is not list or len(rows) > MAX_SLOTS or (not observed and not rows):
        raise ValueError("invalid bounded pulse capture roster")
    for row in rows:
        fields(row, set(IDENTITY) | ({"status"} if observed else set()))
        att, slot, owner, phase, role, channel = (token(row[k], IDENT) for k in IDENTITY)
        if phase not in PHASES or role not in ROLES:
            raise ValueError("invalid pulse phase or capture role")
        if observed and row["status"] not in STATUSES:
            raise ValueError("invalid slot receipt status")
        yield (att, slot), (owner, phase, role, channel), row.get("status")


def audit(plan, receipt):
    expected, owners, channel_roles = {}, {}, {}
    for key, identity, _ in parse_slots(plan, observed=False):
        attempt = key[0]
        owner, phase, role, channel = identity
        if key in expected:
            raise ValueError("duplicate planned slot")
        if owners.setdefault(attempt, owner) != owner:
            raise ValueError("one attempt cannot have multiple physical owners")
        if channel_roles.setdefault((attempt, channel), role) != role:
            raise ValueError("planned physical channel aliases different capture roles")
        expected[key] = identity

    seen = defaultdict(list)
    for key, identity, status in parse_slots(receipt, observed=True):
        seen[key].append((identity, status))
    counts, strata, issues = Counter(), defaultdict(Counter), []

    def handle(key, disposition, **details):
        att, slot = key
        owner, phase, role, _ = expected[key]
        counts[disposition] += 1
        strata[(owner, phase, role)][disposition] += 1
        if disposition != "VALID":
            issues.append({"attempt_id": att, "slot_id": slot, "reason": disposition, **details})

    for key, identity in sorted(expected.items()):
        received = seen.get(key, [])
        if not received:
            handle(key, "MISSING_RECEIPT")
        elif len(received) != 1:
            handle(key, "DUPLICATE_RECEIPT", observed_count=len(received))
        else:
            observed, status = received[0]
            drift = {k: {"expected": a, "actual": b}
                     for k, a, b in zip(IDENTITY[2:], identity, observed) if a != b}
            if drift:
                handle(key, "IDENTITY_MISMATCH", mismatches=drift)
            else:
                handle(key, status)
    for att, slot in sorted(seen.keys() - expected.keys()):
        issues.append({"attempt_id": att, "slot_id": slot, "reason": "UNEXPECTED_SLOT",
                       "observed_count": len(seen[(att, slot)])})
    return {"scope": "DECLARED_FROZEN_PULSE_COVERAGE_NOT_WAVEFORM_OR_HARDWARE_ATTESTATION",
            "status": "HOLD" if issues else "COMPLETE", "planned_slots": len(expected),
            "planned_attempts": len(owners), "received_rows": sum(map(len, seen.values())),
            "dispositions": dict(sorted(counts.items())), "issues": issues,
            "strata": [{"owner": a, "phase": b, "role": c, "planned": sum(d.values()),
                        "dispositions": dict(sorted(d.items()))}
                       for (a, b, c), d in sorted(strata.items())]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt"):
        p.add_argument(name, type=Path)
        p.add_argument(f"--expected-{name}-sha256", required=True)
    a = p.parse_args(argv)
    try:
        out = audit(pinned(a.plan, a.expected_plan_sha256),
                    pinned(a.receipt, a.expected_receipt_sha256))
    except (OSError, ValueError, RecursionError) as exc:
        p.exit(2, f"pulse coverage audit unavailable: {exc}\n")
    print(json.dumps(out, sort_keys=True))
    return int(out["status"] != "COMPLETE")


if __name__ == "__main__":
    raise SystemExit(main())
