#!/usr/bin/env python3
"""Train and detach a preread first-sampled-current-attainment predictor.

One fixed acquisition-ordered branch and its amperage thresholds are frozen
before fitting. The model represents first sampled |I| attainment, not a
continuous voltage, latent SET/RESET, or confidence about an unseen process.
Convex anchor histograms preserve marginal CDF order across thresholds.
Standalone per-threshold hard decisions need not be jointly coherent; if
their bins reverse, the forecast exposes that fact, not a fabricated path.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path

if __package__:
    from .compose_iv_physics_residual import _num
    from .iv_onset_anchor_histogram import (_spec, fit_anchor_histograms,
                                            query_anchor_histograms, validate_anchor_histograms)
    from .iv_onset_distribution import summarize_onset
    from .iv_onset_labels import onset_bin
    from .predict_native_ridge_curve_grid import pinned
    from .prepare_branch_curve_grid import shape, unique_fields
    from .prepare_portable_ridge_queries import write_new_output
else:
    from compose_iv_physics_residual import _num
    from iv_onset_anchor_histogram import (_spec, fit_anchor_histograms,
                                           query_anchor_histograms, validate_anchor_histograms)
    from iv_onset_distribution import summarize_onset
    from iv_onset_labels import onset_bin
    from predict_native_ridge_curve_grid import pinned
    from prepare_branch_curve_grid import shape, unique_fields
    from prepare_portable_ridge_queries import write_new_output

SCHEMA = "clotho.iv_first_sampled_attainment.v1"
INPUT_FIELDS = ("voltage_grid", "thresholds", "anchors", "bandwidth")
MODEL_FIELDS = ("schema_version", *INPUT_FIELDS, "distribution")


def _design(voltage_grid, thresholds, anchors, bandwidth):
    if type(voltage_grid) is not list or not 2 <= len(voltage_grid) <= 1024:
        raise ValueError("expected a bounded frozen signed scan grid")
    v = [_num(x) for x in voltage_grid]
    if not (all(a < b for a,b in zip(v,v[1:])) or all(a > b for a,b in zip(v,v[1:]))):
        raise ValueError("signed grid is not strictly ordered in acquisition order")
    if type(thresholds) is not list or not 1 <= len(thresholds) <= 32:
        raise ValueError("expected a bounded frozen threshold list")
    q = [_num(x) for x in thresholds]
    if q[0] <= 0 or any(a >= b for a,b in zip(q,q[1:])):
        raise ValueError("current thresholds must be positive and strictly increasing")
    aa, h = _spec(anchors, bandwidth, len(v)+1)
    # Bound both fit and detached forecast payload before constructing it.
    if len(v) * len(q) * len(aa) > 300_000:
        raise ValueError("onset design exceeds deterministic artifact budget")
    return v,q,aa,h


def fit_onset_workflow(voltage_grid, thresholds, rows, anchors, bandwidth):
    """Fit only on the enrolled training roster; leave a lost group unissued."""
    v,q,aa,h = _design(voltage_grid, thresholds, anchors, bandwidth)
    if (type(rows) is not list or not 1 <= len(rows) <= 4096 or
            len(rows)*len(v)*len(q) > 2_000_000):
        raise ValueError("expected a bounded whole-device onset training roster")
    prepared = []
    for row in rows:
        shape(row, ("device_id", "group_id", "feature", "currents"))
        currents = row["currents"]
        if type(currents) is not list or len(currents) != len(v):
            raise ValueError("current path must align to every frozen scan knot")
        prepared.append(dict(device_id=row["device_id"], group_id=row["group_id"],
                             feature=row["feature"], labels=[onset_bin(currents,x) for x in q]))
    fitted = fit_anchor_histograms(prepared, aa, h, len(v)+1)
    return dict(schema_version=SCHEMA, voltage_grid=v, thresholds=q, anchors=aa, bandwidth=h,
                distribution=fitted)


def predict_onset_workflow(model, feature):
    """Read a fitted artifact and a single preread scalar, never observations."""
    shape(model, MODEL_FIELDS)
    if model["schema_version"] != SCHEMA:
        raise ValueError("unknown fitted first-attainment schema")
    v,q,aa,h = _design(*(model[k] for k in INPUT_FIELDS))
    x = _num(feature)
    m = model["distribution"]
    outside = x < aa[0] or x > aa[-1]
    if m is None:
        return dict(state="HOLD_NO_COMPLETE_GROUPS",
                    thresholds=[dict(threshold_a=a,state="UNISSUED",bin=None,bracket_v=None,
                                     state_probabilities=None,probabilities=None) for a in q],
                    feature_outside_anchor_span=outside, point_order_consistent=None)
    validate_anchor_histograms(m)
    if m["n_bins"] != len(v)+1 or m["anchors"] != aa or m["bandwidth"] != h or len(m["histograms"][0]) != len(q):
        raise ValueError("fitted first-attainment distributions do not match the public design")
    result = [dict(threshold_a=a, **summarize_onset(p,v))
              for a,p in zip(q,query_anchor_histograms(m,x),strict=True)]
    return dict(state="PREDICTED", thresholds=result, feature_outside_anchor_span=outside,
                point_order_consistent=all(a["bin"] <= b["bin"] for a,b in zip(result,result[1:])))


def _decode(raw):
    if type(raw) is not bytes or not 0 < len(raw) <= 8_000_000:
        raise ValueError("invalid bounded onset input size")
    def reject_constant(_):
        raise ValueError("nonfinite onset JSON value")
    return json.loads(raw,object_pairs_hook=unique_fields,parse_constant=reject_constant)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode",required=True)
    fields = {"fit":("plan","training"),"predict":("model","query")}
    for mode,names in fields.items():
        s = modes.add_parser(mode)
        for name in names:
            s.add_argument("--"+name,type=Path,required=True)
            s.add_argument("--"+name+"-sha256",required=True)
        s.add_argument("--out",type=Path,required=True)
    a = p.parse_args(argv)
    def read(n):
        return _decode(pinned(getattr(a,n),getattr(a,n+"_sha256")))
    try:
        if a.mode == "fit":
            d,t = read("plan"),read("training")
            shape(d,INPUT_FIELDS)
            shape(t,("rows",))
            out=fit_onset_workflow(d["voltage_grid"],d["thresholds"],t["rows"],d["anchors"],d["bandwidth"])
        else:
            fitted,q=read("model"),read("query")
            shape(q,("feature",))
            out=predict_onset_workflow(fitted,q["feature"])
        raw=(json.dumps(out,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
        if len(raw)>8_000_000:
            raise ValueError("onset output exceeds size budget")
        write_new_output(a.out,raw)
        print(sha256(raw).hexdigest())
    except (ValueError,OSError,ArithmeticError,RecursionError) as e:
        p.exit(2,f"onset workflow rejected: {e}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
