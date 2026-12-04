from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from tools.audit_switch_interval_kkt import audit

FILE=Path(__file__).resolve().parents[1]/"tools"/"audit_switch_interval_kkt.py"


def receipt(q, rows, tol=0):
    r=[{"earliest_index":a,"latest_index":b,"weight":w} for a,b,w in rows]
    raw=json.dumps(dict(candidate_pmf=q,intervals=r,tolerance=tol)).encode()
    return raw,sha256(raw).hexdigest()


class TestKKT(unittest.TestCase):
    def test_hand_nonunique_max_and_bad_midpoint(self):
        ab=[(0,2,1),(1,3,1)]
        for q in ([0,1,0,0],[0,0,1,0],[0,"1/3","2/3",0]):
            r=audit(*receipt(q,ab))
            self.assertEqual(r["status"],"EXACT_MAXIMUM")
            self.assertEqual(r["observed_event_masses"],["1","1"])
        r=audit(*receipt(["1/2",0,0,"1/2"],ab))
        self.assertEqual(r["gradient_max_excess"],"2")
        self.assertEqual(r["direction_witness_bin"],1)
        self.assertEqual(r["status"],"GAP_ABOVE_TOLERANCE")

    def test_scale_tolerance_and_zero_observed_event(self):
        r=audit(*receipt(["3/5","2/5"],[(0,0,2),(1,1,1)],"1/3"))
        self.assertEqual(r["status"],"CERTIFIED_WITHIN_TOLERANCE")
        self.assertEqual(r["gradient_max_excess"],"1/3")
        r=audit(*receipt([0,1],[(0,0,2),(1,1,1)]))
        self.assertEqual(r["status"],"HOLD_ZERO_OBSERVED_MASS")
        self.assertEqual(r["zero_mass_interval_indices"],[0])

    def test_direct_direction_oracle(self):
        rnd=random.Random(49049)
        for _ in range(700):
            n=rnd.randint(2,10)
            a=[rnd.randint(1,9) for __ in range(n)]
            q=[F(x,sum(a)) for x in a]
            rows=[]
            for __ in range(rnd.randint(1,12)):
                l=rnd.randrange(n); h=rnd.randrange(l,n)
                rows.append((l,h,str(F(rnd.randint(1,8),rnd.randint(1,4)))))
            want=[sum(F(w)*((1 if l<=j<=h else 0)/sum(q[l:h+1])-1)
                      for l,h,w in rows) for j in range(n)]
            r=audit(*receipt(list(map(str,q)),rows))
            self.assertEqual(r["gradient_max_excess"],str(max(want)))
            self.assertEqual(r["direction_witness_bin"],want.index(max(want)) if max(want) else None)

    def test_cli_and_pin(self):
        raw,pin=receipt([1,0],[(0,0,1)])
        with TemporaryDirectory() as d:
            f=Path(d)/"fit.json"
            f.write_bytes(raw)
            cmd=[sys.executable,str(FILE),str(f),"--expected-sha256",pin]
            p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual(json.loads(p.stdout)["status"],"EXACT_MAXIMUM")
            f.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)

if __name__=="__main__":
    unittest.main()
