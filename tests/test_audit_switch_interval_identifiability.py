from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_interval_identifiability import audit


def pinned(intervals, pmf):
    raw = json.dumps(dict(observed_intervals=intervals, reference_pmf=pmf)).encode()
    return raw, sha256(raw).hexdigest()


class SwitchIntervalIdentifiability(unittest.TestCase):
    def test_reproduces_coarse_observation_equivalence(self):
        a = audit(*pinned([[0,1],[2,3]], ["1/10","2/5","2/5","1/10"]))
        b = audit(*pinned([[0,1],[2,3]], ["2/5","1/10","1/10","2/5"]))
        self.assertEqual(a["reference_interval_masses"], ["1/2","1/2"])
        self.assertEqual(a["cdf_lower"], ["0","1/2","1/2","1"])
        self.assertEqual(a["cdf_upper"], ["1/2","1/2","1","1"])
        self.assertTrue(a["nonunique_within_declared_fiber"])
        for k in set(a)-{"receipt_sha256"}:
            self.assertEqual(a[k], b[k])

    def test_noncontiguous_incidence_class_and_zero_mass(self):
        r = audit(*pinned([[1,1]], ["1/10","2/5","1/2"]))
        self.assertEqual([g["bins"] for g in r["groups"]], [[0,2],[1]])
        self.assertEqual([c["group"] for c in r["contiguous_incidence_cells"]], [0,1,0])
        self.assertEqual(r["cdf_lower"],["0","2/5","1"])
        self.assertEqual(r["cdf_upper"],["3/5","1","1"])
        r = audit(*pinned([[1,1]], [0,1,0]))
        self.assertFalse(r["nonunique_within_declared_fiber"])
        self.assertEqual(r["cdf_lower"],r["cdf_upper"])

    def test_exact_independent_vertices_and_event_mass_checks(self):
        g = random.Random(490945)
        for _ in range(425):
            n = g.randint(1,8)
            intervals = g.sample([(a,b) for b in range(n) for a in range(b+1)], g.randint(1,n))
            units = [g.randint(0,5) for _ in range(n)]
            if not any(units):
                units[0] = 1
            ref = [F(x,sum(units)) for x in units]
            result = audit(*pinned(intervals,list(map(str,ref))))
            # Compute columns of an explicit incidence matrix, then enumerate
            # the product of all group-simplex vertices independently.
            mat = [[int(a<=j<=b) for j in range(n)] for a,b in intervals]
            choices = {}
            for j,column in enumerate(zip(*mat)):
                choices.setdefault(column,[]).append(j)
            grouped = list(choices.values())
            grid = list(product(*grouped))
            dists = []
            for vertices in grid:
                hist = [F()] * n
                for ix,group in zip(vertices,grouped):
                    hist[ix] = sum(ref[x] for x in group)
                self.assertEqual([sum(x*y for x,y in zip(row,hist)) for row in mat],
                                 list(map(F,result["reference_interval_masses"])))
                dists.append(hist)
            lo,hi=[list(map(F,result[k])) for k in ("cdf_lower","cdf_upper")]
            for j in range(n):
                possible = [sum(w[:j+1]) for w in dists]
                self.assertEqual((lo[j],hi[j]), (min(possible),max(possible)))
            self.assertIn(list(map(F,result["simultaneously_attaining_pmf_lower"])),dists)
            self.assertIn(list(map(F,result["simultaneously_attaining_pmf_upper"])),dists)

    def test_malformed_and_real_cli(self):
        raw,pin = pinned([[0,1],[1,2]], ["1/4","1/4","1/2"])
        tool = Path(__file__).resolve().parents[1]/"tools"/"audit_switch_interval_identifiability.py"
        with TemporaryDirectory() as d:
            path = Path(d)/"record.json"
            path.write_bytes(raw)
            cmd = [sys.executable,str(tool),str(path),"--expected-sha256",pin]
            r = subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(json.loads(r.stdout),audit(raw,pin))
            path.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)
        for intervals,pmf in [([[0,3]],[0,1]),([[0,1],[0,1]],[0,1]),
                              ([[False,1]],[0,1]),([[0,1]],["2/3",0]),([], [1])]:
            with self.assertRaises(ValueError):
                audit(*pinned(intervals,pmf))


if __name__ == "__main__":
    unittest.main()
