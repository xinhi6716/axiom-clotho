from fractions import Fraction
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_audit_paired_attempt_mcnemar import make
from tools.audit_cluster_sign_label_error import audit, policy_sha256


def go(st, groups,k):
    r, pin = make(list(zip(st[::2],st[1::2])))
    mp = dict(zip(r["initiated_attempt_ids"],groups,strict=True))
    return audit(r, expected_initiated_ids_sha256=pin, cluster_by_attempt=mp,
                 alpha="0.05",max_label_flips=k,expected_policy_sha256=policy_sha256(mp,"0.05",k))


class SignStatusFlipTest(unittest.TestCase):
    def test_two_known_flips_required_to_erase_repeated_wins(self):
        status = ("failed","success")*10
        g = "AABBCCDDEE"
        self.assertEqual(go(status,g,0)["worst_p_value_after_label_errors"],"1/32")
        self.assertIsNone(go(status,g,1)["minimum_flips_for_possible_nonrejection_within_budget"])
        got = go(status,g,2)
        self.assertEqual(got["minimum_flips_for_possible_nonrejection_within_budget"],2)
        self.assertEqual(got["worst_p_value_after_label_errors"],"1/16")
        self.assertEqual(len(got["worst_case_witness"]["hypothetical_status_flips"]),2)
        self.assertFalse(got["rejects_for_all_allowed_errors_and_unknown_completions"])

    def test_brute_unknowns_and_bidirectional_flips(self):
        v = {"failed":(0,), "success":(1,), "unknown":(0,1)}
        for st in product(v,repeat=6):
            for gp in ("ABB","ABC"):
                recorded = [j for j,t in enumerate(st) if t!="unknown"]
                choices=[]
                for y in product(*(v[x] for x in st)):
                    for count in range(3):
                        for subset in combinations(recorded,count):
                            z=[1-b if j in subset else b for j,b in enumerate(y)]
                            diff=[sum(z[2*i+1]-z[2*i] for i,x in enumerate(gp) if x==g) for g in set(gp)]
                            a,b=sum(x>0 for x in diff),sum(x<0 for x in diff)
                            choices.append(Fraction(sum(comb(a+b,i) for i in range(a,a+b+1)),2**(a+b)))
                got = go(st,gp,2)
                self.assertEqual(got["worst_p_value_after_label_errors"],str(max(choices)))
                w = got["worst_case_witness"]
                y = [int(x=="success" or (x=="unknown" and j%2==0)) for j,x in enumerate(st)]
                for change in w["hypothetical_status_flips"]:
                    j = 2*int(change["attempt_id"][1:])+int(change["arm"]=="candidate")
                    self.assertNotEqual(st[j],"unknown")
                    self.assertEqual(change["hypothetical_success"],1-y[j])
                    y[j]=change["hypothetical_success"]
                diff=[sum(y[2*i+1]-y[2*i] for i,x in enumerate(gp) if x==g) for g in set(gp)]
                self.assertEqual((sum(x>0 for x in diff),sum(x<0 for x in diff)),
                                 (w["positive_clusters"],w["negative_clusters"]))

    def test_cli_budget_pin_and_invalid_budget(self):
        rec,ids = make([("failed","success")]);m={"p0":"G"}
        for bad in (True,-1,17):
            with self.assertRaises(ValueError):
                policy_sha256(m,"0.05",bad)
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            r,c=[Path(tmp)/x for x in ("r","c")]
            r.write_text(json.dumps(rec));c.write_text(json.dumps(m))
            cmd=[sys.executable,str(root/"tools/audit_cluster_sign_label_error.py"),str(r),
                 "--cluster-map",str(c),"--alpha","0.05","--expected-initiated-ids-sha256",ids,
                 "--expected-policy-sha256",policy_sha256(m,"0.05",1),"--max-label-flips"]
            a=subprocess.run(cmd+["1"],capture_output=True)
            self.assertEqual(a.returncode,0,a.stderr)
            self.assertEqual(json.loads(a.stdout)["worst_p_value_after_label_errors"],"1")
            self.assertEqual(subprocess.run(cmd+["0"],capture_output=True).returncode,2)


if __name__ == "__main__":
    unittest.main()
