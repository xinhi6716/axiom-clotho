#!/usr/bin/env python3
"""Check a pinned transform dependency graph against declared artifact receipts.

A descendant cannot hide a missing, late, or mismatched transitive input.
Dependencies and availability are assertions on one declared clock; this
does not inspect artifact bytes or attest that any transform ran.
"""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path

if __package__:
    from .audit_benchmark_input_parity import HEX, IDENT, fields, pinned, token
    from .audit_feature_availability_at_origin import tick
else:
    from audit_benchmark_input_parity import HEX, IDENT, fields, pinned, token
    from audit_feature_availability_at_origin import tick


def array(value, cap):
    if type(value) is not list or len(value) > cap:
        raise ValueError("invalid bounded chain array")
    return value


def ids(value, cap):
    a = [token(v, IDENT) for v in array(value, cap)]
    if len(a) != len(set(a)):
        raise ValueError("duplicate chain key")
    return set(a)


def audit(plan, receipt):
    fields(plan, {"clock", "origin", "stages", "outputs"})
    fields(receipt, {"clock", "stages"})
    clock = token(plan["clock"], IDENT)
    if clock != token(receipt["clock"], IDENT):
        raise ValueError("no common declared timebase")
    origin = tick(plan["origin"])
    graph, linkage = {}, defaultdict(list)
    for row in array(plan["stages"], 4096):
        fields(row, {"id", "inputs"})
        k = token(row["id"], IDENT)
        if k in graph:
            raise ValueError("duplicate planned artifact")
        graph[k] = ids(row["inputs"], 16)
        for dep in graph[k]:
            linkage[dep].append(k)
    outputs = ids(plan["outputs"], 4096)
    if not outputs or not outputs <= graph.keys() or any(not a <= graph.keys() for a in graph.values()):
        raise ValueError("missing output or dependency in graph")
    remaining = {k: len(v) for k, v in graph.items()}
    queue = deque(sorted(k for k, n in remaining.items() if n == 0))
    order = []
    while queue:
        k = queue.popleft()
        order.append(k)
        for n in linkage[k]:
            remaining[n] -= 1
            if not remaining[n]:
                queue.append(n)
    if len(order) != len(graph):
        raise ValueError("cycle in transform dependency graph")

    observed = {}
    for row in array(receipt["stages"], 4096):
        fields(row, {"id", "sha256", "ready", "inputs"})
        k = token(row["id"], IDENT)
        digest = token(row["sha256"], HEX)
        ready = None if row["ready"] is None else tick(row["ready"])
        if k in observed:
            raise ValueError("duplicate actual artifact")
        inp = {}
        for src in array(row["inputs"], 16):
            fields(src, {"id", "sha256"})
            dep = token(src["id"], IDENT)
            if dep in inp:
                raise ValueError("duplicate actual dependency")
            inp[dep] = token(src["sha256"], HEX)
        observed[k] = digest, ready, inp

    flags = {}
    issues = []
    for k in sorted(observed.keys() - graph.keys()):
        issues.append({"id": k, "reason": "UNPLANNED_ARTIFACT"})
    extra = bool(issues)
    for k in order:
        own = 0
        if k not in observed:
            issues.append({"id": k, "reason": "MISSING_ARTIFACT"})
            own = 1
        else:
            _, ready, inp = observed[k]
            if ready is None:
                issues.append({"id": k, "reason": "UNKNOWN_READY_TIME"})
                own = 1
            elif ready > origin:
                issues.append({"id": k, "reason": "POST_ORIGIN_ARTIFACT", "ready": ready})
                own = 2
            for dep in sorted(graph[k] | inp.keys()):
                if dep not in graph[k]:
                    issues.append({"id": k, "input": dep, "reason": "UNPLANNED_INPUT"})
                    own = 2
                elif dep not in inp:
                    issues.append({"id": k, "input": dep, "reason": "MISSING_INPUT_RECEIPT"})
                    own = max(own, 1)
                elif dep in observed and inp[dep] != observed[dep][0]:
                    issues.append({"id": k, "input": dep, "reason": "INPUT_DIGEST_MISMATCH"})
                    own = 2
        flags[k] = max(own, max((flags[d] for d in graph[k]), default=0))

    names = ("PASS", "HOLD", "CONTRADICTED")
    overall = max(max(flags.values()), 2 * extra)
    return {"status": names[overall], "output_status": {k: names[flags[k]] for k in sorted(outputs)},
            "issues": sorted(issues, key=lambda x: (x["id"], x.get("input", ""), x["reason"])),
            "scope": "PINNED_DECLARED_CONTENT_LINKS_AND_AVAILABILITY_NOT_EXECUTION"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt"):
        p.add_argument(name, type=Path)
        p.add_argument(f"--expected-{name}-sha256", required=True)
    a = p.parse_args()
    try:
        out = audit(pinned(a.plan, a.expected_plan_sha256), pinned(a.receipt, a.expected_receipt_sha256))
    except (OSError, ValueError, RecursionError) as exc:
        p.exit(2, f"artifact chain unavailable: {exc}\n")
    print(json.dumps(out, sort_keys=True))
    return int(out["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
