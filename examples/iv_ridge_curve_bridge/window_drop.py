"""Row-free synthetic native action: an exact drop can exceed a rounded upper bound."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from replay import digest, from_cf


def demo(exe, here, work):
    def get(path):
        return json.loads(path.read_bytes())

    def put(name, obj):
        (work / name).write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")

    def native(*args):
        run([exe, *args], cwd=work, check=True)

    native("fit-iv-complete-grid-ridge", "--input", here / "train.json", "--out", "model")
    query = here / "query.json"
    native("lift-iv-complete-grid-affine-plane", "--artifact", "model", "--input", query, "--out", "lift")
    plan = get(here / "plan-template.json")
    cert = get(here / "qualification.json")
    plan["radius"] = [1, 2]
    contract = dict(window=[0, 1], threshold=[1, 1], comparison="gt", registered_tick=0,
                    joint_residual_box_qualified=True)
    plan["window_drop_contract"] = contract
    cert["hard_residual_box"] = dict(model_sha256=digest(work / "model"), scales_a=plan["scales_a"],
                                     radius=plan["radius"], independently_qualified_hard_joint_box=True)
    put("cert", cert)
    for key, path in [("model", work / "model"), ("query", query), ("lift", work / "lift"),
                      ("qualification", work / "cert")]:
        plan[key + "_sha256"] = digest(path)
    put("plan", plan)
    put("action", dict(contract, schema="clotho.iv-window-drop-action.v1", plan_sha256=digest(work / "plan"),
                       owner=plan["owner"], fixture_id=plan["spec"]["fixture_id"]))
    args = ["--artifact", "model", "--query", query, "--lift", "lift", "--plan", "plan", "--qualification", "cert"]
    native("issue-iv-ridge-curve-plane", *args, "--out", "issue")
    native("predict-iv-ridge-window-drop", *args, "--issue", "issue", "--input", "action", "--out", "decision")

    i, v = get(work / "issue"), get(work / "decision")
    # Independent arithmetic: one support point (gain,zero)=(1,0), radius=1/2 and unit scales.
    # Either signed edge extremum uses the same center difference and +/-1 of residual difference.
    centers = [sum(from_cf(x) for x in row[:2]) for row in i["knots_cf"][:2]]
    delta = centers[0] - centers[1]
    lo, hi = map(from_cf, v["joint"]["bounds_cf"])
    assert 0 < delta < Fraction(1, 2**128) and (lo, hi) == (delta-1, delta+1)
    assert v["joint"]["decision"] == "abstain" and float(hi) == 1.0 < hi
    print(f"Strict drop > 1 A: {v['joint']['decision']}; upper = 1 + {delta} A; binary64 upper = {float(hi)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clotho", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        demo(args.clotho.resolve(), Path(__file__).resolve().parent, Path(tmp))
