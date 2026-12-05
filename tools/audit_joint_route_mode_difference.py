#!/usr/bin/env python3
"""Project B-minus-A correction support over declared joint timing modes.

Each mode fixes one shared epoch interval and two independently bounded
additive route residuals. Each route's total correction belongs to a union
of closed intervals. For each same-mode component pair the joint domain
is convex, so its linear projection is the closed interval between the
sharp extrema. Merge only overlapping/touching projections. The declared
worlds are not empirical calibration or evidence of physical independence.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .audit_benchmark_input_parity import IDENT, token
    from .audit_joint_route_difference import audit as connected_audit, interval
    from .predict_curve_from_saved_ridge import fields, items, pinned
else:
    from audit_benchmark_input_parity import IDENT, token
    from audit_joint_route_difference import audit as connected_audit, interval
    from predict_curve_from_saved_ridge import fields, items, pinned


def merge(rows):
    result = []
    for lo, hi, left, right in sorted(rows, key=lambda row: row[:2]):
        if not result or lo > result[-1][1]:
            result.append((lo, hi, left, right))
        elif hi > result[-1][1]:
            p, _, first, _ = result[-1]
            result[-1] = (p, hi, first, right)
    return [{"interval": [str(lo), str(hi)], "lo_witness": left, "hi_witness": right}
            for lo, hi, left, right in result]


def audit(plan):
    fields(plan, {"modes"})
    mode_support, all_components = {}, []
    for mode in items(plan["modes"], 1, 4):
        fields(mode, {"id", "epoch", "route_a", "route_b"})
        name = token(mode["id"], IDENT)
        if name in mode_support:
            raise ValueError("duplicate mode")
        interval(mode["epoch"])
        a, b = (mode[k] for k in ("route_a", "route_b"))
        for route in (a, b):
            fields(route, {"residual", "totals"})
            interval(route["residual"])
            for raw in items(route["totals"], 0, 8):
                interval(raw)
        components = []
        for i, aa in enumerate(a["totals"]):
            for j, bb in enumerate(b["totals"]):
                connected = connected_audit({
                    "epoch": mode["epoch"],
                    "route_a": {"residual": a["residual"], "total": aa},
                    "route_b": {"residual": b["residual"], "total": bb},
                })
                if connected["difference"] is None:
                    continue
                lo, hi = map(Fraction, connected["difference"])
                label = {"mode": name, "route_a_index": i, "route_b_index": j}
                components.append((lo, hi, {**label, **connected["min_witness"]},
                                   {**label, **connected["max_witness"]}))
        mode_support[name] = {"support": merge(components), "feasible_pairs": len(components)}
        all_components.extend(components)
    return {"scope": "DECLARED_TWO_ROUTE_UNION_OF_MODES_NOT_PHYSICAL_CALIBRATION",
            "status": "BOUNDED" if all_components else "HOLD_NO_FEASIBLE_MODE",
            "support": merge(all_components), "modes": mode_support}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    a = p.parse_args()
    try:
        result = audit(pinned(a.plan, a.expected_plan_sha256))
    except (ValueError, ArithmeticError, OSError, RecursionError) as exc:
        p.exit(2, f"joint route mode difference unavailable: {exc}\n")
    print(json.dumps({**result, "plan_sha256": a.expected_plan_sha256}, sort_keys=True))
    return int(result["status"] != "BOUNDED")


if __name__ == "__main__":
    raise SystemExit(main())
