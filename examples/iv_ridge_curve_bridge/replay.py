"""Reproduce a synthetic native fit/lift/issue/score and verify its exact arithmetic."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from fractions import Fraction as F
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def from_cf(packet):
    negative, terms = packet
    value = F(int(terms[-1], 2))
    for term in reversed(terms[:-1]):
        value = F(int(term, 2)) + 1 / value
    return -value if negative else value


def demonstrate(exe, here, work):
    for name in ("query", "train", "qualification"):
        shutil.copyfile(here / (name + ".json"), work / name)

    def read(k):
        return json.loads((work / k).read_bytes())

    def run(*args):
        subprocess.run([exe, *args], cwd=work, check=True)

    def save(k, obj):
        (work / k).write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")

    run("fit-iv-complete-grid-ridge", "--input", "train", "--out", "m")
    run("lift-iv-complete-grid-affine-plane", "--artifact", "m", "--input", "query", "--out", "l")
    p = json.loads((here / "plan-template.json").read_bytes())
    for key, name in (("model", "m"), ("query", "query"), ("lift", "l"), ("qualification", "qualification")):
        p[key + "_sha256"] = digest(work / name)
    save("p", p)
    bound = ["--artifact", "m", "--query", "query", "--lift", "l", "--plan", "p", "--qualification", "qualification"]
    run("issue-iv-ridge-curve-plane", *bound, "--out", "i")
    h = json.loads((here / "held-template.json").read_bytes())
    h["issue_sha256"] = digest(work / "i")
    save("h", h)
    run("score-iv-ridge-curve-plane", *bound, "--input", "h", "--issue", "i", "--out", "s")

    # Independent rational evaluation of the frozen binary64 model. This input
    # has just one continuously corrected reference, raw x=1; support is (1,0).
    m, i, s = read("m"), read("i"), read("s")
    sc = m["feature_scalers"][0]
    raw = F(read("query")["row"]["features"][0])
    expected, center = [], []
    for j, head in enumerate(m["heads"]):
        target, co = head["target_scaler"], F(head["coefficients"][0])
        den = F(sc["magnitude"]) * F(sc["deviation"])
        ss = F(target["magnitude"]) * F(target["deviation"])
        base = F(target["origin"]) + ss * (
            F(head["intercept"]) + co * (-F(sc["origin"]) / F(sc["magnitude"]) - F(sc["mean_delta"])) / F(sc["deviation"])
        )
        z = ss * co / den
        row = [base, z*raw, z]
        assert list(map(from_cf, i["knots_cf"][j])) == row
        v = base + z*raw
        assert list(map(from_cf, i["projection_cf"][j])) == [v, v]
        assert from_cf(s["witness_center_cf"][j]) == v
        expected.extend(row)
        center.append(v)
    width = max(x.denominator.bit_length() for x in expected)
    radius = max(map(abs, center))  # all four scales explicitly one ampere.
    assert width > 128 and from_cf(s["required_radius_cf"]) == radius > 0
    assert s["joint_compatible"] is False and s["separate_compatible"] is False
    print(f"{len(expected)} exact coefficients; largest reduced denominator: {width} bits; exact required radius: {radius}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clotho", type=Path, help="path to the native clotho executable")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        demonstrate(str(args.clotho.resolve()), Path(__file__).resolve().parent, Path(temp))
