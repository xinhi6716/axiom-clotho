from fractions import Fraction
from itertools import product
import json
from math import comb
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_audit_paired_attempt_mcnemar import make
from tools.audit_clustered_attempt_sign import audit, policy_sha256


def go(rows, labels):
    r, pin = make(rows)
    m = dict(zip(r["initiated_attempt_ids"], labels, strict=True))
    return audit(r, expected_initiated_ids_sha256=pin, cluster_by_attempt=m,
                 alpha="0.05", expected_policy_sha256=policy_sha256(m, "0.05"))


class ClusteredAttemptSignTest(unittest.TestCase):
    def test_pooled_attempt_wins_do_not_dominate_groups(self):
        rows = [("failed", "success")] * 20 + [("success", "failed")] * 3
        got = go(rows, ["one"] * 20 + ["two", "three", "four"])
        self.assertEqual(got["initiated_attempt_pairs"], 23)
        self.assertEqual(got["declared_clusters"], 4)
        self.assertEqual(got["p_value_bounds"], ["15/16", "15/16"])
        self.assertEqual(got["candidate_favorable"]["positive_clusters"], 1)
        self.assertEqual(go([("failed", "success"), ("success", "failed")], ["A", "A"])[
            "p_value_bounds"], ["1", "1"])

    def test_exhaustive_direct_completions(self):
        outcomes = {"success": (1,), "failed": (0,), "unknown": (0, 1)}
        partitions = [("A", "B", "C"), ("A", "A", "B"), ("A", "B", "A"), ("A", "A", "A")]
        for bits in product(outcomes, repeat=6):
            for labels in partitions:
                cases = []
                for x in product(*(outcomes[i] for i in bits)):
                    delta = {g: sum(x[2*k+1] - x[2*k] for k, l in enumerate(labels) if l == g)
                             for g in set(labels)}
                    pos = sum(v > 0 for v in delta.values())
                    n = sum(v != 0 for v in delta.values())
                    cases.append(Fraction(sum(comb(n, i) for i in range(pos, n+1)), 2**n))
                got = go(list(zip(bits[::2], bits[1::2])), labels)
                self.assertEqual(got["p_value_bounds"], list(map(str, [min(cases), max(cases)])))

    def test_cli_and_policy(self):
        r, pin = make([("success", "failed"), ("unknown", "success")])
        m = {"p0": "A", "p1": "Z"}
        policy = policy_sha256(m, "0.05")
        self.assertEqual(policy, policy_sha256(dict(reversed(list(m.items()))), "0.050"))
        root = Path(__file__).resolve().parents[1]
        for bad in ({}, {"p0": False}, {"p0": "X/Y"}):
            with self.assertRaises(ValueError):
                policy_sha256(bad, "0.05")
        with tempfile.TemporaryDirectory() as d:
            rec, maps = [Path(d) / x for x in ("rec", "maps")]
            rec.write_text(json.dumps(r))
            maps.write_text(json.dumps(m))
            cmd = [sys.executable, str(root / "tools/audit_clustered_attempt_sign.py"), str(rec),
                   "--cluster-map", str(maps), "--alpha", "0.05", "--expected-initiated-ids-sha256", pin,
                   "--expected-policy-sha256"]
            got = subprocess.run(cmd + [policy], capture_output=True)
            self.assertEqual(got.returncode, 0, got.stderr)
            self.assertEqual(json.loads(got.stdout)["p_value_bounds"], ["3/4", "1"])
            short = {"p0": "A"}
            maps.write_text(json.dumps(short))
            self.assertEqual(subprocess.run(cmd + [policy], capture_output=True).returncode, 2)
            self.assertEqual(subprocess.run(cmd + [policy_sha256(short, "0.05")],
                                            capture_output=True).returncode, 2)
            maps.write_text('{"p0":"A","p0":"Z","p1":"Z"}')
            self.assertEqual(subprocess.run(cmd + [policy], capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
