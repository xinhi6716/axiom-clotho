#!/usr/bin/env python3
"""Audit signed passive-load residuals after an externally pinned SI normalization.

A paired polarity check uses the same positive resistance in both observations.
Other declared voltage/current boxes vary independently. Results are exact for
that set; they establish neither synchronized apertures nor calibration truth.
By default PASS concerns the selected pairs only. The frozen plan can require
every record already in the normalized receipt to be assigned; this cannot
detect an acquisition omitted from the normalized plan itself.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .prepare_dual_channel_si_trace import tag_order_violations
    from .predict_curve_from_saved_ridge import IDENT, PIN, exact, fields, items, match, pinned, query_number, saved_number
else:
    from prepare_dual_channel_si_trace import tag_order_violations
    from predict_curve_from_saved_ridge import IDENT, PIN, exact, fields, items, match, pinned, query_number, saved_number

SCOPE = "FROZEN_IDS_AND_RECORDED_TAGS_NOT_PHYSICAL_SIMULTANEITY"
ROW_FIELDS = {"sample_id","event_id","trigger_id","mode","voltage","current",
              "status","current_minus_voltage_tag_s"}
FULL_ROSTER = "REQUIRE_ALL_NORMALIZED_SAMPLES"
PAIR_FIELDS = {"id","positive","negative","reference_ohm","voltage_radius_V","current_radius_A",
               "residual_tol_A","even_tol_A","odd_tol_A"}


def collection(rows, key, keys):
    result = {}
    for row in rows:
        fields(row, keys)
        ident = row[key]
        if not match(ident,IDENT) or ident in result:
            raise ValueError("invalid or repeated "+key)
        result[ident] = row
    return result


def validated_values(receipt):
    base = {"scope","status","expected_samples","matched_samples","channels","samples","plan_sha256"}
    extension = {"tag_order_status", "tag_order_violations"}
    strict_order = type(receipt) is dict and receipt.keys() == base | extension
    fields(receipt, base | extension if strict_order else base)
    if receipt["scope"] != SCOPE:
        raise ValueError("expected signed normalized-channel receipt")
    channels = receipt["channels"]
    fields(channels, {"voltage","current"})
    names = set()
    for key, label in (("voltage","V"),("current","A")):
        side=channels[key]
        fields(side, {"channel","orientation","sha256","unit_si"})
        if (side["unit_si"]!=label or type(side["orientation"]) is not int or side["orientation"] not in (-1,1)
            or not match(side["channel"],IDENT) or not match(side["sha256"],PIN)):
            raise ValueError("unverified SI orientation or source channel")
        names.add(side["channel"])
    if len(names)!=2:
        raise ValueError("SI channels must be distinct")
    rows = collection(items(receipt["samples"],1,4096), "sample_id", ROW_FIELDS)
    data = {}
    for ident,row in rows.items():
        if not all(match(row[key],IDENT) for key in ("event_id","trigger_id","mode")):
            raise ValueError("incomplete normalized record identity")
        vals=[]
        for key in ("voltage","current"):
            side=row[key]
            if side is None:
                vals.append(None)
                continue
            fields(side, {"tag_s","value_si","source_time_unit","source_value_unit"})
            vals.append((saved_number(side["tag_s"]),saved_number(side["value_si"])))
        v,i=vals
        status = ("MATCHED_IDS" if v is not None and i is not None else
                  "MISSING_BOTH" if v is None and i is None else
                  "MISSING_VOLTAGE" if v is None else "MISSING_CURRENT")
        if row["status"]!=status:
            raise ValueError("normalized record status does not match side presence")
        skew = row["current_minus_voltage_tag_s"]
        if status=="MATCHED_IDS":
            if saved_number(skew)!=i[0]-v[0]:
                raise ValueError("normalized tag difference inconsistent")
            data[ident]=(row["mode"], v[1],i[1])
        else:
            if skew is not None:
                raise ValueError("missing channel has numeric tag difference")
            data[ident]=None
    matched=sum(x is not None for x in data.values())
    for key,n in (("expected_samples",len(rows)),("matched_samples",matched)):
        if type(receipt[key]) is not int or receipt[key]!=n:
            raise ValueError("inconsistent normalized record counts")
    violations = tag_order_violations(rows.values()) if strict_order else []
    if strict_order:
        label = ("HOLD_NONINCREASING" if violations else "HOLD_MISSING_SAMPLES" if matched != len(rows)
                 else "MATCHED_RECORDED_ORDER")
        if receipt["tag_order_status"] != label or receipt["tag_order_violations"] != violations:
            raise ValueError("inconsistent normalized tag order diagnostics")
    if receipt["status"] != ("MATCHED" if matched==len(rows) and not violations else "HOLD"):
        raise ValueError("inconsistent normalized receipt status")
    if violations:
        raise ValueError("normalized tag-order HOLD cannot be used for polarity scoring")
    return data


def combo(a,b,s):
    return tuple(exact((x+y)/2) for x,y in zip(a,b if s==1 else (-b[1],-b[0]),strict=True))


def residual(i, v, r):
    candidates=[exact(x/y) for x in v for y in r]
    return exact(i[0]-max(candidates)),exact(i[1]-min(candidates))


def report_interval(bound, tolerance):
    lo,hi=bound
    status=("PASS" if lo>=-tolerance and hi<=tolerance else
            "DISJOINT" if hi<-tolerance or lo>tolerance else "OVERLAP_ONLY")
    return {"bounds_A":list(map(str,bound)),"tolerance_A":str(tolerance),"status":status}


def audit(plan, receipt):
    base = {"si_plan_sha256","pairs"}
    strict_roster = type(plan) is dict and plan.keys() == base | {"roster_policy"}
    fields(plan, base | {"roster_policy"} if strict_roster else base)
    if strict_roster and plan["roster_policy"] != FULL_ROSTER:
        raise ValueError("unsupported frozen polarity roster policy")
    if (type(receipt) is not dict or not match(plan["si_plan_sha256"],PIN)
        or plan["si_plan_sha256"]!=receipt.get("plan_sha256")):
        raise ValueError("pair plan must reference actual frozen SI plan")
    data=validated_values(receipt)
    pairs=collection(items(plan["pairs"],1,2048),"id",PAIR_FIELDS)
    seen=set()
    rows=[]
    for name,p in sorted(pairs.items()):
        ids=p["positive"],p["negative"]
        for key in ids:
            if not match(key,IDENT) or key not in data or key in seen:
                raise ValueError("pair has foreign or reused acquisition ID")
            seen.add(key)
        ohms=tuple(map(query_number,items(p["reference_ohm"],2,2)))
        vr,ir,tol,et,ot=(query_number(p[k]) for k in
                       ("voltage_radius_V","current_radius_A","residual_tol_A","even_tol_A","odd_tol_A"))
        if not 0<ohms[0]<=ohms[1] or min(vr,ir,tol,et,ot)<0:
            raise ValueError("invalid resistance, uncertainty or tolerance")
        plus,minus=(data[key] for key in ids)
        row={"id":name,"positive":ids[0],"negative":ids[1],"components":None}
        if plus is None or minus is None:
            rows.append({**row,"status":"HOLD_MISSING_CHANNEL"})
            continue
        if plus[0]!=minus[0]:
            rows.append({**row,"status":"HOLD_MODE_DISAGREEMENT"})
            continue
        vp,ip,vm,im=((exact(x-y),exact(x+y)) for x,y in
                     ((plus[1],vr),(plus[2],ir),(minus[1],vr),(minus[2],ir)))
        if vp[0]<=0 or vm[1]>=0:
            rows.append({**row,"status":"HOLD_UNSUPPORTED_POLARITY"})
            continue
        components={k:report_interval(residual(i,v,ohms), a) for k,i,v,a in (
            ("positive",ip,vp,tol),("negative",im,vm,tol),
            ("even",combo(ip,im,1),combo(vp,vm,1),et),
            ("odd",combo(ip,im,-1),combo(vp,vm,-1),ot))}
        ok=all(x["status"]=="PASS" for x in components.values())
        rows.append({**row,"components":components,"status":"PASS" if ok else "HOLD_RESIDUAL"})
    unused = sorted(data.keys() - seen)
    pairs_pass = all(row["status"] == "PASS" for row in rows)
    return {"scope":"CONDITIONAL_NORMALIZED_POLARITY_PAIR_SHARED_RESISTOR",
            "status":"PASS" if pairs_pass and not (strict_roster and unused) else "HOLD",
            "roster_policy":FULL_ROSTER if strict_roster else "SELECTED_PAIRS_ONLY",
            "roster_status":("HOLD_UNPAIRED_NORMALIZED_SAMPLES" if strict_roster and unused else
                             "FULL_NORMALIZED_ROSTER" if strict_roster else "NOT_REQUIRED"),
            "unused_normalized_samples":len(unused),"unused_normalized_sample_ids":unused,"pairs":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("plan","receipt"):
        p.add_argument(k,type=Path)
        p.add_argument(f"--expected-{k}-sha256",required=True)
    a=p.parse_args()
    try:
        v=audit(pinned(a.plan,a.expected_plan_sha256),pinned(a.receipt,a.expected_receipt_sha256))
    except (OSError,ValueError,ArithmeticError,RecursionError) as exc:
        p.exit(2,f"normalized polarity audit unavailable: {exc}\n")
    print(json.dumps({**v,"plan_sha256":a.expected_plan_sha256,"receipt_sha256":a.expected_receipt_sha256},
                     sort_keys=True))
    return int(v["status"]!="PASS")


if __name__=="__main__":
    raise SystemExit(main())
