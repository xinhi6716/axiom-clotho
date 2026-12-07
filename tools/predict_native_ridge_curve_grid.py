#!/usr/bin/env python3
"""Run a fitted native Ridge model on pre-read device features and frozen I–V grids.

Use a numeric, artifact-only Ridge model trained to predict signed current_a
with numeric voltage_v and distinct native branch_code features. Each device
receives the same declared grid in scan order. This is a forecast grid, not
measured support, and does not manufacture observed points or uncertainty.
"""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from .prepare_branch_curve_grid import ID, array, monotone, number, shape, unique_fields
    from .prepare_portable_ridge_queries import write_new_output
else:
    from prepare_branch_curve_grid import ID, array, monotone, number, shape, unique_fields
    from prepare_portable_ridge_queries import write_new_output

MAX_INPUT = 2_000_000
MAX_POINTS = 20_000
VOLTAGE = "voltage_v"
BRANCH = "branch_code"
TARGET = "current_a"


def _json(raw):
    return json.loads(raw, object_pairs_hook=unique_fields)


def _id(value):
    if type(value) is not str or not ID.fullmatch(value):
        raise ValueError("expected distinct canonical identifier")
    return value


def pinned(path, digest):
    if len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("expected lowercase SHA-256 pin")
    with path.open("rb") as f:
        raw=f.read(MAX_INPUT+1)
    if len(raw)>MAX_INPUT or sha256(raw).hexdigest()!=digest:
        raise ValueError("input exceeds cap or differs from its SHA-256")
    return raw


def compile_plan(plan, artifact):
    shape(plan,("schema_version","branches","devices"))
    if plan["schema_version"]!="clotho.ridge-current-grid.v1":
        raise ValueError("unknown curve-grid schema")
    if (type(artifact) is not dict or artifact.get("target")!=TARGET or
            artifact.get("schema_version")!="clotho.ridge_inference.v1"):
        raise ValueError("expected fitted native numeric Ridge with signed current_a target")
    if {"training_x","training_y","training_rows"} & artifact.keys():
        raise ValueError("model document contains training data fields")
    order=[_id(x) for x in array(artifact.get("features"),100,2)]
    if len(set(order))!=len(order) or not {VOLTAGE,BRANCH}<=set(order) or TARGET in order:
        raise ValueError("model needs distinct numeric features with voltage_v and branch_code")
    pre_read=set(order)-{VOLTAGE,BRANCH}
    branches=[]
    labels,codes=set(),set()
    for b in array(plan["branches"],16):
        shape(b,("branch","direction","branch_code","voltage_v"))
        label=_id(b["branch"])
        code=number(b["branch_code"])
        direction=b["direction"]
        if label in labels or code in codes or direction not in ("UP","DOWN"):
            raise ValueError("duplicate branch identity/code or invalid scan direction")
        labels.add(label)
        codes.add(code)
        grid=array(b["voltage_v"],MAX_POINTS)
        monotone([number(v) for v in grid],1 if direction=="UP" else -1)
        branches.append((label,direction,b["branch_code"],grid))
    devices=array(plan["devices"],2048)
    row_count=len(devices)*sum(len(grid) for _,_,_,grid in branches)
    # Bound RAM/work and keep native input within the fixed 20k row budget.
    if row_count>MAX_POINTS or row_count*len(order)>250_000:
        raise ValueError("curve-grid query exceeds row or cell budget")
    buf=io.StringIO(newline="")
    writer=csv.writer(buf,lineterminator="\n")
    writer.writerow(order)
    layout=[]
    seen=set()
    for d in devices:
        shape(d,("device_id","pre_read_features"))
        identity=_id(d["device_id"])
        if identity in seen:
            raise ValueError("duplicate physical query identity")
        seen.add(identity)
        covariates=d["pre_read_features"]
        shape(covariates,pre_read)
        for v in covariates.values():
            number(v)
        layout.append({"device_id":identity,"branches":[]})
        for label,direction,code,grid in branches:
            layout[-1]["branches"].append({"branch":label,"direction":direction,"voltage_v":grid})
            for v in grid:
                features={**covariates,VOLTAGE:v,BRANCH:code}
                writer.writerow(features[k] for k in order)
    return buf.getvalue().encode("utf-8"),layout


def assemble(layout, answer):
    # The native numeric export order is fixed and explicitly checked; a
    # result with a reordered, missing, extra or nonfinite row is not usable.
    rd=csv.reader(io.StringIO(answer.decode("utf-8"),newline=""),strict=True)
    if next(rd,None)!=["row_index","prediction"]:
        raise ValueError("unexpected native numeric prediction header")
    new=[]
    i=0
    for dev in layout:
        branches=[]
        for branch in dev["branches"]:
            currents=[]
            for _ in branch["voltage_v"]:
                row=next(rd,None)
                if row is None or len(row)!=2 or row[0]!=str(i) or len(row[1])>400:
                    raise ValueError("unexpected or missing native prediction ordinal")
                value=float(row[1])
                if not math.isfinite(value):
                    raise ValueError("nonfinite native predicted current")
                currents.append(row[1])
                i+=1
            branches.append({**branch,"predicted_current_a":currents})
        new.append({"device_id":dev["device_id"],"branches":branches})
    if next(rd,None) is not None:
        raise ValueError("extra native predictions")
    return new


def predict(native,plan_bytes,artifact_bytes):
    query,layout=compile_plan(_json(plan_bytes),_json(artifact_bytes))
    with tempfile.TemporaryDirectory(prefix="clotho-native-grid-") as tmp:
        wd=Path(tmp)
        (wd/"query.csv").write_bytes(query)
        (wd/"fitted.json").write_bytes(artifact_bytes)
        exe=str(native.absolute())
        r=subprocess.run([exe,"predict","--ridge-inference","true","--artifact",str(wd/"fitted.json"),
                          "--csv",str(wd/"query.csv"),"--out",str(wd/"result.csv")],
                         stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=120,check=False)
        if r.returncode:
            raise ValueError("native fitted Ridge prediction did not complete")
        with (wd/"result.csv").open("rb") as f:
            answer=f.read(MAX_INPUT*5+1)
        if len(answer)>MAX_INPUT*5:
            raise ValueError("native prediction exceeds output cap")
        devices=assemble(layout,answer)
    return {"schema_version":"clotho.ridge-current-grid-predictions.v1",
            "support":"PREDICTION_GRID_ONLY_NOT_OBSERVED",
            "plan_sha256":sha256(plan_bytes).hexdigest(),
            "model_sha256":sha256(artifact_bytes).hexdigest(),
            "native_query_sha256":sha256(query).hexdigest(),"devices":devices}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("native","plan","artifact","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--plan-sha256",required=True)
    parser.add_argument("--artifact-sha256",required=True)
    args=parser.parse_args(argv)
    try:
        out=predict(args.native,pinned(args.plan,args.plan_sha256),
                    pinned(args.artifact,args.artifact_sha256))
        raw=(json.dumps(out,ensure_ascii=True,separators=(",",":"))+"\n").encode("utf-8")
        if len(raw)>MAX_INPUT*5:
            raise ValueError("curve-grid report exceeds output cap")
        write_new_output(args.out,raw)
    except (ValueError,OSError,ArithmeticError,subprocess.SubprocessError,csv.Error,RecursionError) as e:
        parser.exit(2,f"curve-grid prediction rejected: {e}\n")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
