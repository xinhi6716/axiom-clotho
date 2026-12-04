from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_censored_switch_brier import audit


def chip(a,b,l,r):
    return dict(cdf_a=a,cdf_b=b,earliest_index=l,latest_index=r)


def fixture():
    return dict(horizons=[1,2,3],weights=[1,1,1],
                chips={"d1":chip(["0.1","0.5","0.5"],["0.3","0.3","0.7"],0,3)})


def pin(data):
    raw=json.dumps(data).encode()
    return raw,sha256(raw).hexdigest()


def exact(data):
    return audit(*pin(data))


class CensoredBrier(unittest.TestCase):
    def test_coherent_path_not_independent_labels(self):
        item=fixture()
        out=exact(item)
        self.assertEqual(out["margin_bounds"], ["-2/25","4/75"])
        self.assertEqual(out["chips"]["d1"]["attaining_indices"],[0,1])

    def test_beyond_horizon_and_equal_chip(self):
        d=dict(horizons=[1,3],weights=[1,3],
               chips={"d1":chip([0,1],[0,0],2,2),"d2":chip([0,1],[0,0],1,1)})
        out=exact(d)
        self.assertEqual(out["chips"]["d1"]["margin_bounds"],["-3/4"]*2)
        self.assertEqual(out["chips"]["d2"]["margin_bounds"],["3/4"]*2)
        self.assertEqual(out["margin_bounds"],["0","0"])
        self.assertEqual(out["decision"],"NO_CERTIFIED_STRICT_ORDER")

    def test_reject_incoherence_and_malformed_receipt(self):
        d=dict(horizons=[1,3],weights=[1,1],chips={"d":chip([1,0],[0,0],0,2)})
        with self.assertRaisesRegex(ValueError,"CDF"):
            exact(d)
        d["chips"]["d"]=chip([0,1],[0,0],2,1)
        with self.assertRaisesRegex(ValueError,"switch-index"):
            exact(d)
        d["chips"]={}
        with self.assertRaisesRegex(ValueError,"roster"):
            exact(d)

    def test_cli_seal(self):
        d=dict(horizons=[1],weights=[1],chips={"d":chip([1],[0],0,0)})
        data,seal=pin(d)
        f=Path(__file__).resolve().parents[1]/"tools"/"audit_censored_switch_brier.py"
        with TemporaryDirectory() as td:
            p=Path(td)/"receipt.json"
            p.write_bytes(data)
            args=[sys.executable,str(f),str(p),"--expected-sha256",seal]
            result=subprocess.run(args,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout)["decision"],"A_STRICTLY_LOWER_ALL_COMPLETIONS")
            p.write_bytes(data+b" ")
            self.assertEqual(subprocess.run(args,capture_output=True).returncode,2)

    def test_direct_loss_replay(self):
        rng=random.Random(4812)
        for _ in range(750):
            n=rng.randint(1,7)
            w=[rng.randint(1,7) for j in range(n)]
            chips,wants={},{}
            for k in range(rng.randint(1,6)):
                a,b=[sorted(Q(rng.randint(0,10),10) for j in range(n)) for s in range(2)]
                lo,hi=sorted((rng.randint(0,n),rng.randint(0,n)))
                values={p:sum(v*((q-int(j>=p))**2-(x-int(j>=p))**2)
                              for j,(v,x,q) in enumerate(zip(w,a,b)))/sum(w)
                        for p in range(lo,hi+1)}
                wants[str(k)]=(values,min(values.values()),max(values.values()))
                chips[str(k)]=chip(list(map(str,a)),list(map(str,b)),lo,hi)
            out=exact(dict(horizons=list(range(n)),weights=w,chips=chips))
            self.assertEqual(tuple(map(Q,out["margin_bounds"])),
                             tuple(sum(row[i] for row in wants.values())/len(chips) for i in (1,2)))
            for k,(vals,low,high) in wants.items():
                row=out["chips"][k]
                self.assertEqual(tuple(vals[p] for p in row["attaining_indices"]),(low,high))
