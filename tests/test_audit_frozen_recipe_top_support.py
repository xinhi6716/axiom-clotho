from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_frozen_recipe_top_support import audit


def make(a,rows):
    receipt={"offset":list(map(str,a)),
             "recipes":{k:{"constant":str(c),"loading":str(m),"residual":[str(l),str(h)]}
                        for k,(c,m,l,h) in rows.items()}}
    raw=json.dumps(receipt).encode()
    return raw,sha256(raw).hexdigest()


class TopRecipeTest(unittest.TestCase):
    def test_pairwise_chances_do_not_give_joint_top(self):
        rows={"flat":(0,0,0,0),"rising":(1,1,0,0),"falling":(1,-1,0,0)}
        r=audit(*make([-2,2],rows))["recipes"]
        self.assertIsNone(r["flat"]["possible_top"])
        self.assertEqual(r["rising"]["possible_top"]["lower"],"0")
        self.assertFalse(r["rising"]["possible_unique_top"]["lower_closed"])
        self.assertTrue(r["rising"]["possible_unique_top"]["upper_closed"])
        self.assertFalse(r["rising"]["always_top"])

    def test_exact_tied_singleton_and_always(self):
        rows={"a":(0,1,0,0),"b":(0,-1,0,0)}
        r=audit(*make([0,0],rows))["recipes"]["a"]
        self.assertTrue(r["always_top"])
        self.assertFalse(r["always_unique_top"])
        self.assertIsNone(r["possible_unique_top"])
        self.assertEqual(r["possible_top"]["witness_offset"],"0")

    def test_crossing_event_corners(self):
        rng=random.Random(43)
        for _ in range(600):
            x0,x1=sorted(rng.choices(range(-5,6),k=2))
            rows={k:(rng.randint(-4,4),rng.randint(-4,4),*sorted(rng.choices(range(-2,3),k=2)))
                  for k in "abcde"}
            got=audit(*make([x0,x1],rows))["recipes"]
            events={Fraction(x0),Fraction(x1)}
            for (c,m,l,h),(d,n,j,k) in product(rows.values(),repeat=2):
                if m!=n:
                    for y,z in product((l,h),(j,k)):
                        t=Fraction(d+z-c-y,m-n)
                        if x0<=t<=x1: events.add(t)
            pts=sorted(events)
            probes=pts+[(a+b)/2 for a,b in zip(pts,pts[1:])]
            for name,row in got.items():
                a,s,l,h=rows[name]
                for key,strict in [("possible_top",False),("possible_unique_top",True)]:
                    expires=[]
                    for t in probes:
                        m=min(a+s*t+h-(b+n*t+j) for k,(b,n,j,v) in rows.items() if k!=name)
                        expires.append(m>0 if strict else m>=0)
                    self.assertEqual(row[key] is not None,any(expires))
                    if row[key]:
                        w={k:Fraction(v) for k,v in row[key]["witness_scores"].items()}
                        margin=min(w[name]-v for k,v in w.items() if k!=name)
                        self.assertTrue(margin>0 if strict else margin>=0)
                exact=min(a+s*t+l-(b+n*t+u) for t in (x0,x1)
                          for k,(b,n,j,u) in rows.items() if k!=name)
                self.assertEqual(row["always_top"],exact>=0)
                self.assertEqual(row["always_unique_top"],exact>0)

    def test_real_cli_pin(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"r"
            raw,pin=make([0,1],{"a":(2,0,0,0),"b":(0,0,0,0)})
            p.write_bytes(raw)
            cmd=[sys.executable,str(root/"tools/audit_frozen_recipe_top_support.py"),str(p),"--expected-sha256"]
            q=subprocess.run(cmd+[pin],capture_output=True)
            self.assertEqual(q.returncode,0,q.stderr)
            self.assertTrue(json.loads(q.stdout)["recipes"]["a"]["always_unique_top"])
            self.assertEqual(subprocess.run(cmd+["0"*64],capture_output=True).returncode,2)
            p.write_bytes(raw.replace(b'"offset"',b'"not-offset"'))
            wrong=sha256(p.read_bytes()).hexdigest()
            self.assertEqual(subprocess.run(cmd+[wrong],capture_output=True).returncode,2)


if __name__=="__main__":
    unittest.main()
