from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_bracket_clock_missing import BASIS, audit

FILE = Path(__file__).resolve().parents[1]/"tools"/"audit_switch_bracket_clock_missing.py"


def raw(data):
    return json.dumps(data).encode()


def pin(data):
    return sha256(data).hexdigest()


def inputs(reads, grid=None):
    return (raw({"time_basis": BASIS, "horizons": grid or [1,2,4],
                 "chips": {key:list(value) for key,value in reads.items()}}),
            raw({"chips": reads}))


def apply(reads, grid=None):
    p,o = inputs(reads, grid)
    return audit(p,o,expected_policy_sha256=pin(p),expected_outcomes_sha256=pin(o))


def obs(state, aperture=None):
    return {"state": state, "aperture": aperture}


class TestSwitchClockBrackets(unittest.TestCase):
    def test_closed_positive_and_open_negative_boundary(self):
        out = apply({"x":{"read1":obs("NEGATIVE",[1,2]),
                          "read2":obs("POSITIVE",[1,2])}})
        r=out["chips"]["x"]
        self.assertEqual((r["earliest_index"],r["latest_index"]),(1,1))
        self.assertEqual((r["lower_witness_slot"],r["upper_witness_slot"]),("read1","read2"))

    def test_unknown_elapsed_is_not_unswitched(self):
        out=apply({"x":{"s1":obs("UNASSESSED")},
                   "y":{"s1":obs("NEGATIVE",[4,5])},
                   "z":{"s1":obs("POSITIVE")}})
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["planned_slots"],3)
        self.assertEqual(out["assessed_slots"],2)
        self.assertEqual((out["chips"]["x"]["earliest_index"],out["chips"]["x"]["latest_index"]),(0,3))
        self.assertEqual((out["chips"]["y"]["earliest_index"],out["chips"]["y"]["latest_index"]),(3,3))
        self.assertIsNone(out["chips"]["z"]["earliest_index"])

    def test_contradiction_and_negative_clock(self):
        self.assertEqual(apply({"x":{"n":obs("NEGATIVE",[2,2]),
                                     "p":obs("POSITIVE",[1,2])}})["chips"]["x"]["status"],
                         "HOLD_CONTRADICTORY_TIMED_STATES")
        with self.assertRaises(ValueError):
            apply({"x":{"n":obs("NEGATIVE",[-1,0])}})

    def test_cli_raw_pins_and_exact_roster(self):
        p,o=inputs({"x":{"s":obs("POSITIVE",[1,1])}})
        with TemporaryDirectory() as name:
            q=Path(name)
            pp=q/"policy.json"
            oo=q/"outcomes.json"
            pp.write_bytes(p)
            oo.write_bytes(o)
            cmd=[sys.executable,str(FILE),str(pp),str(oo),
                 "--expected-policy-sha256",pin(p),"--expected-outcomes-sha256",pin(o)]
            a=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(a.returncode,0,a.stderr)
            self.assertEqual(json.loads(a.stdout)["chips"]["x"]["latest_index"],0)
            oo.write_bytes(o+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)
        bad=raw({"chips":{"x":{}}})
        with self.assertRaises(ValueError):
            audit(p,bad,expected_policy_sha256=pin(p),expected_outcomes_sha256=pin(bad))

    def test_half_grid_enumeration_oracle(self):
        rng=random.Random(4912)
        for _ in range(650):
            reads={}
            for s in range(rng.randrange(1,7)):
                left=rng.randrange(0,7)
                right=rng.randrange(left,8)
                reads[str(s)]=obs(rng.choice(("NEGATIVE","POSITIVE","UNASSESSED")),[left,right])
            feasible=[]
            for u in range(1,18):
                t=Fraction(u,2)
                if all(state=="UNASSESSED" or
                       any((int(v>=t)==int(state=="POSITIVE"))
                           for v in map(lambda x:Fraction(x,2),range(2*l,2*r+1)))
                       for state,(l,r) in ((r["state"],r["aperture"]) for r in reads.values())):
                    feasible.append(sum(t>h for h in (1,2,4)))
            got=apply({"x":reads})["chips"]["x"]
            if feasible:
                self.assertEqual((got["earliest_index"],got["latest_index"]),(min(feasible),max(feasible)))
            else:
                self.assertEqual(got["status"],"HOLD_CONTRADICTORY_TIMED_STATES")


if __name__ == "__main__":
    unittest.main()
