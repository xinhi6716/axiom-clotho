import hashlib
import itertools
import json
from fractions import Fraction as F
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_paired_binary_assigned_risk import audit


def fixture(assignments, allowance=None):
    p, r = [], []
    for i, (owner, arm, outcome) in enumerate(assignments):
        row = {"attempt_id": str(i), "owner": owner, "arm": arm}
        p.append(row)
        if outcome != "MISSING":
            r.append({**row, "outcome": outcome})
    return {"attempts": p, "allowance": allowance}, {"attempts": r}


class AssignedRiskTests(unittest.TestCase):
    def test_equal_dropout_complete_cases_mislead(self):
        x = fixture([("d", "A", q) for q in ["POSITIVE"]*2 + ["MISSING"]*2]
                    + [("d", "B", q) for q in ["NEGATIVE"]*2 + ["UNRESOLVED"]*2],
                    {"A": 0, "B": 0})
        r = audit(*x)
        self.assertEqual(r["complete_case_diagnostic"], "1")
        self.assertEqual(r["assigned_risk_difference"], ["0", "1"])
        self.assertEqual(r["allowance_adjusted_risk_difference"], ["0", "1"])
        self.assertEqual(r["status"], "NO_STRICT_DIRECTION")

    def test_exact_two_owner_bounds_against_enumeration(self):
        roster = [("d", "A"), ("d", "A"), ("d", "B"),
                  ("e", "A"), ("e", "B"), ("e", "B")]
        levels = ("POSITIVE", "NEGATIVE", "MISSING", "UNRESOLVED")
        for seq in itertools.product(levels, repeat=6):
            p, r = fixture([(owner, arm, o) for (owner, arm), o in zip(roster, seq)])
            out = audit(p, r)
            vals = []
            choices = [(1,) if o=="POSITIVE" else (0,) if o=="NEGATIVE" else (0,1) for o in seq]
            for w,x,y,z,u,v in itertools.product(*choices):
                vals.append((F(w+x,2)-y+z-F(u+v,2))/2)
            self.assertEqual(out["assigned_risk_difference"], list(map(str, (min(vals), max(vals)))))
            self.assertEqual(out["status"], "HOLD_ALLOWANCE_UNSPECIFIED")

    def test_allowance_clipped_and_tie_not_high(self):
        assignments = [("d","A","POSITIVE"),("d","B","NEGATIVE")]
        out = audit(*fixture(assignments, {"A":"1/4", "B":"3/4"}))
        self.assertEqual(out["allowance_adjusted_risk_difference"], ["0","1"])
        self.assertEqual(out["status"], "NO_STRICT_DIRECTION")
        out = audit(*fixture(assignments, {"A":"1/4", "B":"1/2"}))
        self.assertEqual(out["allowance_adjusted_risk_difference"], ["1/4","1"])
        self.assertEqual(out["status"], "A_HIGHER_UNDER_DECLARED_BOUNDS")

    def test_wrong_owner_does_not_reassign(self):
        p,r = fixture([("d","A","POSITIVE"),("d","B","NEGATIVE")])
        r["attempts"][0]["owner"] = "impostor"
        out = audit(p,r)
        self.assertEqual(out["status"], "CONTRADICTED_RECEIPT")
        self.assertIsNone(out["assigned_risk_difference"])
        self.assertEqual(out["arms"][0]["missing"], ["0"])

    def test_invalid_duplicate_and_unpaired(self):
        p,r = fixture([("d","A","POSITIVE"),("d","B","NEGATIVE")])
        r["attempts"].append(r["attempts"][0])
        with self.assertRaises(ValueError):
            audit(p,r)
        p["attempts"][1]["owner"] = "other"
        with self.assertRaises(ValueError):
            audit(p,{"attempts":[]})

    def test_pinned_cli(self):
        p,r = fixture([("d","A","POSITIVE"),("d","B","NEGATIVE")], {"A":0,"B":0})
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d, k) for k in ("p","r")]
            raw = [json.dumps(x).encode() for x in (p,r)]
            for path, data in zip(paths,raw):
                path.write_bytes(data)
            cmd = [sys.executable, "-m", "tools.audit_paired_binary_assigned_risk",
                   *map(str,paths),"--expected-plan-sha256",hashlib.sha256(raw[0]).hexdigest(),
                   "--expected-receipt-sha256",hashlib.sha256(raw[1]).hexdigest()]
            self.assertEqual(json.loads(subprocess.run(cmd,capture_output=True,check=True).stdout)["status"],
                             "A_HIGHER_UNDER_DECLARED_BOUNDS")
            paths[1].write_bytes(raw[1]+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)
