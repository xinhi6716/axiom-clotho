#!/usr/bin/env python3
"""Replay onset by deterministic subsampling of the same acquired branch.

A pass compares recorded knots, not physical SET, RESET, or an unsampled
path. Different acquisition repeats are nested in their original device.
Each full raw trace supplies the same first and final sample to all strides.
Independently certified finite amperage enclosure and explicit null may be
supplied; a compliance flag is not a certificate. Exact measured slots are
descriptive, not a measurement-metrology guarantee.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .build_predictive_iv_folds import _canonical
    from .compose_iv_physics_residual import _num
    from .iv_onset_repeated_apertures import summarize_repeated_apertures
    from .predict_native_ridge_curve_grid import pinned
    from .prepare_branch_curve_grid import shape, unique_fields
    from .prepare_portable_ridge_queries import write_new_output
else:
    from build_predictive_iv_folds import _canonical
    from compose_iv_physics_residual import _num
    from iv_onset_repeated_apertures import summarize_repeated_apertures
    from predict_native_ridge_curve_grid import pinned
    from prepare_branch_curve_grid import shape, unique_fields
    from prepare_portable_ridge_queries import write_new_output

PLAN = "clotho.iv_onset_aperture_plan.v1"
REPORT = "clotho.iv_onset_aperture_replay.v1"
ACQUISITION = ("device_id", "group_id", "repeat_id", "voltage_v", "enclosures")


def read_branch_design(plan):
    """Validate and normalize a frozen roster, thresholds, and decimators."""
    shape(plan, ("schema_version","thresholds_a","strides","roster"))
    if plan["schema_version"] != PLAN:
        raise ValueError("unknown onset aperture plan schema")
    t,s,r = (plan[k] for k in ("thresholds_a","strides","roster"))
    if type(t) is not list or not 1 <= len(t) <= 16:
        raise ValueError("expected bounded positive threshold list")
    t = [_num(x) for x in t]
    if t[0] <= 0 or any(a >= b for a,b in zip(t,t[1:])):
        raise ValueError("thresholds must be positive and strictly increasing")
    if (type(s) is not list or not 1 <= len(s) <= 16 or
            any(type(x) is not int or not 2 <= x <= 4096 for x in s) or
            any(a >= b for a,b in zip(s,s[1:]))):
        raise ValueError("strides must be bounded strictly ascending integers of at least two")
    if type(r) is not list or not 1 <= len(r) <= 2048:
        raise ValueError("whole-device roster must be nonempty and bounded")
    seen = set()
    enrolled = {}
    for row in r:
        shape(row, ("device_id","group_id","repeat_ids"))
        d,g,rs = (row[k] for k in ("device_id","group_id","repeat_ids"))
        if (not _canonical(d) or d in seen or not _canonical(g) or
                type(rs) is not list or not 1 <= len(rs) <= 1024 or
                not all(_canonical(x) for x in rs) or len(rs) != len(set(rs))):
            raise ValueError("invalid or duplicated physical device and repeat enrollment")
        seen.add(d)
        enrolled.update({(d,i):g for i in rs})
        if len(enrolled) > 4096:
            raise ValueError("frozen repeat roster exceeds work budget")
    return dict(thresholds_a=t,strides=list(s),enrolled=enrolled,planned_devices=len(seen))


def compare_acquisition_aperture(plan, rows):
    """Reject unplanned drops/repeats before comparing nested sample grids."""
    d = read_branch_design(plan)
    expected = d["enrolled"]
    if type(rows) is not list or len(rows) != len(expected):
        raise ValueError("repeat input must contain exactly the whole enrollment")
    observed = {}
    knots = 0
    for r in rows:
        shape(r, ACQUISITION)
        dev,grp,rep = (r[k] for k in ("device_id","group_id","repeat_id"))
        key = dev,rep
        if (not _canonical(dev) or not _canonical(grp) or not _canonical(rep) or
                key not in expected or grp != expected[key] or key in observed):
            raise ValueError("duplicate, wrong-group or off-roster acquisition")
        if type(r["voltage_v"]) is not list or not 2 <= len(r["voltage_v"]) <= 4096:
            raise ValueError("bounded ordered acquired grid is required")
        knots += len(r["voltage_v"])
        observed[key] = r
    if observed.keys() != expected.keys():
        raise ValueError("acquisition roster mismatch")
    if knots*len(d["thresholds_a"])*len(d["strides"]) > 2_000_000:
        raise ValueError("aperture replay exceeds deterministic whole-roster budget")
    ordered = [observed[k] for k in sorted(observed)]
    return dict(schema_version=REPORT,planned_devices=d["planned_devices"],planned_repeats=len(ordered),
                panels=[dict(threshold_a=q,stride=s,report=summarize_repeated_apertures(ordered,q,s))
                        for q in d["thresholds_a"] for s in d["strides"]])


def _decode(raw):
    if type(raw) is not bytes or not 0 < len(raw) <= 12_000_000:
        raise ValueError("invalid bounded acquisition JSON size")
    def bad_constant(value):
        raise ValueError("invalid nonfinite acquisition JSON value")
    return json.loads(raw,object_pairs_hook=unique_fields,parse_constant=bad_constant)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("plan","acquisition"):
        p.add_argument("--"+k,type=Path,required=True)
        p.add_argument("--"+k+"-sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args(argv)
    try:
        b = {k:pinned(getattr(a,k),getattr(a,k+"_sha256")) for k in ("plan","acquisition")}
        report = compare_acquisition_aperture(_decode(b["plan"]),_decode(b["acquisition"]))
        report.update({k+"_sha256":sha256(v).hexdigest() for k,v in b.items()})
        raw = (json.dumps(report,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
        if len(raw) > 16_000_000:
            raise ValueError("aperture report exceeds budget")
        write_new_output(a.out,raw)
        print(sha256(raw).hexdigest())
    except (ValueError,OSError,ArithmeticError,RecursionError) as e:
        p.exit(2,f"onset aperture rejected: {e}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
