from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_detector_look_multiplicity import audit


class LookMultiplicity(unittest.TestCase):
    def test_equal_marginal_example(self):
        p = dict(false_alert_by_look=[["0.02", "0.02"]]*5, prefix_looks=1)
        r = audit(p)
        self.assertEqual(r["independent"]["prefix_false_flag"], ["1/50"]*2)
        self.assertEqual(list(map(F, r["independent"]["full_false_flag"])),
                         [1 - F(49,50)**5]*2)
        self.assertEqual(list(map(F, r["independent"]["additional_false_flag"])),
                         [F(49,50) - F(49,50)**5]*2)
        self.assertEqual(r["arbitrary_dependence"]["full_false_flag"], ["1/50","1/10"])
        self.assertEqual(r["arbitrary_dependence"]["additional_false_flag"], ["0","2/25"])

    def test_independent_corners_exact(self):
        boxes = [[F(1,9), F(2,7)], [F(2,5), F(3,4)], [F(4,9), F(1)]]
        got = audit(dict(false_alert_by_look=[list(map(str, b)) for b in boxes],
                         prefix_looks=2))["independent"]
        vals = [[], [], []]
        for probabilities in product(*boxes):
            totals = [F(0)]*3
            for bits in product((0,1), repeat=3):
                mass = F(1)
                for bit, p in zip(bits, probabilities):
                    mass *= p if bit else 1-p
                for val, flag in enumerate((any(bits[:2]), any(bits), not any(bits[:2]) and bits[2])):
                    if flag:
                        totals[val] += mass
            for i, n in enumerate(totals):
                vals[i].append(n)
        for key, v in zip(got, vals):
            self.assertEqual(list(map(F, got[key])), [min(v), max(v)])

    def test_arbitrary_dependence_sharp_discrete_oracle(self):
        # Every joint allocation of events on four atoms; with quartile
        # endpoints the asserted bounds are attainable on this space.
        n = 4
        def union(xs):
            result = 0
            for x in xs:
                result |= x
            return result
        candidates = [(lo,hi) for lo in range(n+1) for hi in range(lo,n+1)]
        atoms = lambda lo,hi: [w for w in range(1<<n) if lo <= w.bit_count() <= hi]
        for bounds in product(candidates, repeat=3):
            spec = [list(map(str, (F(lo,n), F(hi,n)))) for lo,hi in bounds]
            for split in (1,2):
                got = audit(dict(false_alert_by_look=spec,prefix_looks=split))["arbitrary_dependence"]
                possible = [[],[],[]]
                for v in product(*(atoms(*b) for b in bounds)):
                    pre, all_ = union(v[:split]), union(v)
                    for idx, x in enumerate((pre,all_,all_ & ~pre)):
                        possible[idx].append(x.bit_count())
                for k, vs in zip(got, possible):
                    self.assertEqual(list(map(F,got[k])), [F(min(vs),n),F(max(vs),n)])

    def test_rejects_invalid(self):
        for data, n in [([[0,0],[1,0]],1),([[0,1],[0,1]],True),
                        ([[0,1],[0,1]],2),([[0,1]]*33,1),
                        ([[0,1],[0.0,1]],1),([[0,1],[0,2]],1)]:
            with self.subTest(data=data, n=n), self.assertRaises(ValueError):
                audit(dict(false_alert_by_look=data,prefix_looks=n))

    def test_cli_pinned_bytes(self):
        cli = Path(__file__).resolve().parents[1] / "tools/audit_detector_look_multiplicity.py"
        with TemporaryDirectory() as d:
            p = Path(d)/"design"
            raw = b'{"false_alert_by_look":[[0,0],["1/2",1]],"prefix_looks":1}'
            p.write_bytes(raw)
            cmd = [sys.executable, str(cli), str(p), "--expected-spec-sha256"]
            pin = sha256(raw).hexdigest()
            good = subprocess.run(cmd+[pin], capture_output=True, text=True)
            self.assertEqual(good.returncode,0,good.stderr)
            self.assertEqual(json.loads(good.stdout)["spec_sha256"],pin)
            self.assertEqual(subprocess.run(cmd+["0"*64],capture_output=True).returncode,2)
            bad = b'{"prefix_looks":1,"prefix_looks":1}'
            p.write_bytes(bad)
            dup = subprocess.run(cmd+[sha256(bad).hexdigest()],capture_output=True,text=True)
            self.assertEqual(dup.returncode,2)
            self.assertIn("duplicate",dup.stderr.lower())
