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
from tools.audit_cluster_sign_exclusion import audit, policy_sha256


def go(rows, groups, k):
    r, pin = make(rows)
    m = dict(zip(r["initiated_attempt_ids"], groups, strict=True))
    return audit(r, expected_initiated_ids_sha256=pin, cluster_by_attempt=m, alpha="0.05",
                 max_excluded_clusters=k, expected_policy_sha256=policy_sha256(m, "0.05", k))


class ClusterExclusionTest(unittest.TestCase):
    def test_one_of_five_independent_wins_is_tipping_point(self):
        rows = [("timeout", "success")] * 5
        got = go(rows, "ABCDE", 1)
        self.assertEqual(got["p_value_bounds_complete_roster"], ["1/32", "1/32"])
        self.assertEqual(got["p_value_bounds_after_exclusion"], ["1/32", "1/16"])
        self.assertEqual(got["first_nonrejection_cluster_ids"], ["A"])
        self.assertEqual(got["decision"], "SENSITIVE")
        self.assertIsNone(go(rows, "ABCDE", 0)["minimum_exclusions_for_possible_nonrejection_within_budget"])

    def test_explicit_completion_times_subsets(self):
        values = {"failed": (0,), "success": (1,), "unknown": (0, 1)}
        for statuses in product(values, repeat=6):
            rows = list(zip(statuses[::2], statuses[1::2]))
            for groups in ("ABC", "AAB"):
                ids = sorted(set(groups))
                for k in range(len(ids)):
                    exact = []
                    for z in product(*(values[s] for s in statuses)):
                        diffs = {g: sum(z[2*i+1]-z[2*i] for i,s in enumerate(groups) if s==g) for g in ids}
                        for n in range(k+1):
                            for excluded in combinations(ids, n):
                                kept = [v for g,v in diffs.items() if g not in excluded]
                                a,b = sum(v>0 for v in kept),sum(v<0 for v in kept)
                                p = Fraction(sum(comb(a+b,j) for j in range(a,a+b+1)),2**(a+b))
                                exact.append((p,n))
                    actual = go(rows, groups, k)
                    self.assertEqual(actual["p_value_bounds_after_exclusion"],
                                     [str(min(p for p,n in exact)), str(max(p for p,n in exact))])
                    self.assertEqual(actual["minimum_exclusions_for_possible_nonrejection_within_budget"],
                                     min((n for p,n in exact if p>Fraction(1,20)), default=None))

    def test_cli_and_pin(self):
        rec, ids = make([("success", "failed"), ("unknown", "success")])
        m = dict(p0="a",p1="b")
        for bad in (-1,2,False):
            with self.assertRaises(ValueError):
                policy_sha256(m, "0.05", bad)
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            data, maps = [Path(d) / z for z in ("data.json", "map.json")]
            data.write_text(json.dumps(rec))
            maps.write_text(json.dumps(m))
            cmd = [sys.executable, str(root / "tools/audit_cluster_sign_exclusion.py"), str(data),
                   "--cluster-map", str(maps), "--alpha", "0.05", "--expected-initiated-ids-sha256", ids,
                   "--expected-policy-sha256", policy_sha256(m, "0.05", 1), "--max-excluded-clusters"]
            run = subprocess.run(cmd+["1"], capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["p_value_bounds_after_exclusion"], ["1/2","1"])
            self.assertEqual(subprocess.run(cmd+["0"], capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
