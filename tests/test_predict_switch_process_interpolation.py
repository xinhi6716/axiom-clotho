from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.predict_switch_process_interpolation import audit

FILE = Path(__file__).resolve().parents[1]/"tools"/"predict_switch_process_interpolation.py"


def artifact(**kwargs):
    a = {"process_unit":"nm","training_roster_canonical_sha256":"a"*64,
         "horizons":[1,2], "anchors":[{"process_value":0,"pmf":[1,0,0]},
                                     {"process_value":2,"pmf":[0,1,0]},
                                     {"process_value":5,"pmf":[0,0,1]}],
         "max_anchor_gap":2, "fallback":"POOL","pooled_pmf":["1/4","1/4","1/2"]}
    a.update(kwargs)
    return a


def materialize(a, chips, unit="nm"):
    raw = [json.dumps(x).encode() for x in (a,{"process_unit":unit,"chips":chips})]
    return raw, dict(expected_artifact_sha256=sha256(raw[0]).hexdigest(),
                     expected_covariates_sha256=sha256(raw[1]).hexdigest())


def run(a,chips):
    raw,pins = materialize(a,chips)
    return audit(*raw,**pins)


class InterpolationTests(unittest.TestCase):
    def test_exact_direct_interpolated_and_explicit_fallback(self):
        r = run(artifact(),{"inside":"1/2","last":5,"outside":6,"gap":3,"missing":None})
        self.assertEqual(r["coverage"],{"exact_anchor":1,"interpolated":1,"pooled_fallback":3,"abstained":0})
        self.assertEqual(r["chips"]["inside"]["pmf"],["3/4","1/4","0"])
        self.assertEqual(r["chips"]["inside"]["anchor_pair"],["0","2"])
        self.assertEqual(r["chips"]["last"]["pmf"],["0","0","1"])
        for chip,reason in (("gap","ANCHOR_GAP_TOO_WIDE"),("outside","OUTSIDE_ANCHOR_RANGE"),
                            ("missing","MISSING_PROCESS_VALUE")):
            self.assertEqual(r["chips"][chip]["pmf"],["1/4","1/4","1/2"])
            self.assertEqual(r["chips"][chip]["reason"],reason)

    def test_abstained_and_single_anchor(self):
        a = artifact(anchors=[{"process_value":-3,"pmf":[1,0,0]}],max_anchor_gap=None,
                     fallback="ABSTAIN")
        r = run(a,{"before":-4,"match":-3,"after":-2})
        self.assertEqual(r["coverage"]["abstained"],2)
        self.assertIsNone(r["chips"]["before"]["pmf"])
        self.assertEqual(r["chips"]["match"]["route"],"exact_anchor")
        scored = run(a,{"before":-4,"match":-3})
        self.assertEqual(scored["pooled_pmf"],["1/4","1/4","1/2"])
        self.assertIsNone(scored["chips"]["before"]["pmf"])
        with self.assertRaisesRegex(ValueError,"one probability"):
            run({**a,"pooled_pmf":None},{"before":-4})

    def test_pmf_arithmetic_with_oracle(self):
        rng = random.Random(411)
        for _ in range(650):
            knots = sorted(rng.sample(range(-30,31),5))
            cells = [[rng.randint(1,9) for _ in range(3)] for _ in knots]
            ps = [[F(j,sum(row)) for j in row] for row in cells]
            a = artifact(anchors=[{"process_value":x,"pmf":list(map(str,p))} for x,p in zip(knots,ps)],
                         max_anchor_gap=None)
            q = F(rng.randrange(knots[0]*3,knots[-1]*3+1),3)
            answer = run(a,{"u":str(q)})["chips"]["u"]
            if q in knots:
                expected = ps[knots.index(q)]
            else:
                k = next(j for j in range(len(knots)-1) if knots[j] < q < knots[j+1])
                expected = [(a0*(knots[k+1]-q)+a1*(q-knots[k]))/(knots[k+1]-knots[k])
                            for a0,a1 in zip(ps[k],ps[k+1])]
            self.assertEqual(list(map(F,answer["pmf"])),expected)
            self.assertEqual(sum(map(F,answer["pmf"])),1)

    def test_invalid_order_pmf_clock_and_outcomes_rejected(self):
        a = artifact()
        a["anchors"].reverse()
        with self.assertRaisesRegex(ValueError,"increasing"):
            run(a,{"x":1})
        a = artifact()
        a["anchors"][0]["pmf"] = [1,1,0]
        with self.assertRaisesRegex(ValueError,"exact sum"):
            run(a,{"x":1})
        with self.assertRaisesRegex(ValueError,"increasing"):
            run(artifact(horizons=[2,2]),{"x":1})
        with self.assertRaisesRegex(ValueError,"exact number"):
            run(artifact(),{"x":{"process_value":1,"event":0}})

    def test_gap_cannot_bridge_sparse_anchor_and_units_are_bound(self):
        a = artifact(max_anchor_gap=None)
        a["anchors"][1]["pmf"] = None
        r = run(a,{"left":1,"sparse":2,"right":3,"ok":5})
        self.assertEqual(r["chips"]["sparse"]["reason"],"UNSUPPORTED_EXACT_ANCHOR")
        for chip in ("left","right"):
            self.assertEqual(r["chips"][chip]["reason"],"UNSUPPORTED_ADJACENT_ANCHOR")
        self.assertEqual(r["chips"]["ok"]["route"],"exact_anchor")
        self.assertEqual(r["training_roster_canonical_sha256"],"a"*64)
        raw,pins = materialize(a,{"not_nm":1},unit="V")
        with self.assertRaisesRegex(ValueError,"same|share"):
            audit(*raw,**pins)

    def test_portable_pmf_tokens_can_exceed_generic_input_length(self):
        den = 10**27
        p = [str(F(den//2-1,den)),str(F(den//2+1,den)),"0"]
        self.assertGreater(len(p[0]),48)
        a = artifact(anchors=[{"process_value":0,"pmf":p}])
        self.assertEqual(run(a,{"x":0})["chips"]["x"]["pmf"],p)

    def test_cli_two_digests(self):
        raw,pins = materialize(artifact(),{"x":1})
        with TemporaryDirectory() as d:
            paths = [Path(d)/f"{i}.json" for i in range(2)]
            for p,b in zip(paths,raw):
                p.write_bytes(b)
            argv = [sys.executable,str(FILE),*map(str,paths)]
            for k,v in pins.items():
                argv += ["--"+k.replace("_","-"),v]
            result = subprocess.run(argv,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout)["chips"]["x"]["pmf"],["1/2","1/2","0"])
            paths[1].write_bytes(raw[1]+b" ")
            bad = subprocess.run(argv,capture_output=True,text=True)
            self.assertEqual(bad.returncode,2)
            self.assertIn("SHA-256 mismatch",bad.stderr)


if __name__ == "__main__":
    unittest.main()
