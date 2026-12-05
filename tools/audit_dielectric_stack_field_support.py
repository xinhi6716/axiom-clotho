#!/usr/bin/env python3
"""Bound fields in a declared ideal planar series-dielectric stack.

This surrogate assumes isotropic linear dielectrics, uniform area, no free
interfacial charge, and that all declared terminal V drops across these
layers. It is not a filament, local field, breakdown, or safety estimate.
Inputs are independent hard boxes, not a probability model. Voltage shares
use the same layer in the numerator and denominator, not independent bounds.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .audit_benchmark_input_parity import IDENT, token
    from .audit_joint_route_difference import interval
    from .predict_curve_from_saved_ridge import exact, fields, items, pinned
else:
    from audit_benchmark_input_parity import IDENT, token
    from audit_joint_route_difference import interval
    from predict_curve_from_saved_ridge import exact, fields, items, pinned


def audit(plan):
    fields(plan, {"model", "terminal_v", "layers"})
    if plan["model"] != "IDEAL_LINEAR_PLANAR_SERIES_NO_FREE_INTERFACE_CHARGE":
        raise ValueError("explicit ideal series model required")
    v = None if plan["terminal_v"] is None else interval(plan["terminal_v"])
    layers = {}
    unresolved = []
    for row in items(plan["layers"],1,12):
        fields(row, {"id","thickness_nm","permittivity_r","thickness_basis"})
        k = token(row["id"], IDENT)
        if k in layers:
            raise ValueError("duplicate dielectric layer")
        basis = row["thickness_basis"]
        if basis not in ("DIRECT_MEASUREMENT_BOX","CALIBRATION_DERIVED_BOX","UNKNOWN"):
            raise ValueError("thickness cannot be a bare recipe time")
        d = None if row["thickness_nm"] is None else interval(row["thickness_nm"])
        if (d is None) != (basis == "UNKNOWN"):
            raise ValueError("thickness source and interval disagree")
        eps = None if row["permittivity_r"] is None else interval(row["permittivity_r"])
        if any(x is not None and x[0] < 0 for x in (d,eps)):
            raise ValueError("negative material parameter")
        for a, kind in ((d,"THICKNESS"),(eps,"PERMITTIVITY")):
            if a is None:
                unresolved.append({"id":k,"quantity":kind,"reason":"MISSING"})
            elif a[0] == 0:
                unresolved.append({"id":k,"quantity":kind,"reason":"NOT_STRICTLY_POSITIVE"})
        layers[k] = (d,eps,basis)
    result = {"scope":"DECLARED_IDEAL_STACK_BOX_NOT_PHYSICAL_OR_SAFE_FIELD",
              "unit":"V/nm","status":"HOLD","fields":None,
              "unresolved":sorted(unresolved,key=lambda x: (x["id"],x["quantity"])),
              "terminal_v_missing":v is None}
    if unresolved or v is None:
        return result
    out = {}
    for k,(d,e,basis) in sorted(layers.items()):
        # E_k = V/(d_k + sum_{j != k} d_j eps_k/eps_j).
        # eps_k, shared across terms, is monotonic in the same direction.
        other_lo = other_hi = 0
        for j,(dj,ej,_) in layers.items():
            if j != k:
                other_lo = exact(other_lo + exact(dj[0]*e[0]/ej[1]))
                other_hi = exact(other_hi + exact(dj[1]*e[1]/ej[0]))
        lo, hi = exact(d[0] + other_lo), exact(d[1] + other_hi)
        # V_k/V = d_k/(d_k + other), defined as a transfer coefficient
        # even at V=0. Match the same d_k on both sides of the ratio.
        share_lo = exact(d[0] / exact(d[0] + other_hi))
        share_hi = exact(d[1] / exact(d[1] + other_lo))
        drop = [exact(voltage*share) for voltage in v for share in (share_lo,share_hi)]
        extremes = [exact(voltage/denom) for voltage in v for denom in (lo,hi)]
        out[k] = {"field_support":[str(min(extremes)),str(max(extremes))],
                  "voltage_share_support":[str(share_lo),str(share_hi)],
                  "layer_voltage_v_support":[str(min(drop)),str(max(drop))],
                  "effective_thickness_nm":[str(lo),str(hi)],"thickness_basis":basis}
    return {**result, "status":"BOUNDED_IDEAL_SURROGATE", "fields":out,
            "cross_layer_bounds_are_marginal":True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("--expected-plan-sha256",required=True)
    a=p.parse_args()
    try:
        r=audit(pinned(a.plan,a.expected_plan_sha256))
    except (OSError,ValueError,ArithmeticError,RecursionError) as exc:
        p.exit(2, f"ideal field audit unavailable: {exc}\n")
    print(json.dumps(r,sort_keys=True))
    return int(r["fields"] is None)


if __name__=="__main__":
    raise SystemExit(main())
