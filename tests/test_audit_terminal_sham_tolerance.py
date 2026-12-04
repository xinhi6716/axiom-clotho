"""Exact prospective release and complete-roster regression checks."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_terminal_sham_tolerance import audit

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/audit_terminal_sham_tolerance.py"


def design(n=9, alpha="1/10", budget="1/100"):
    ids = [f"s-{i}" for i in range(n)]
    return {"alpha": alpha, "hard_budget_v": budget, "fixture_signature_sha256": "e"*64,
            "planned_cluster_ids": ids,
            "evidence":[{"cluster_id": c, "status":"QUALIFIED", "upper_residual_v":"1/100"}
                        for c in ids]}


class ShamToleranceTest(unittest.TestCase):
    def test_rank_at_exact_budget_and_insufficient_n(self):
        out = audit(design())
        self.assertEqual((out["status"], out["rank"], out["threshold_v"]),
                         ("PASS", 9, "1/100"))
        out = audit(design(8))
        self.assertEqual(out["reason"], "INSUFFICIENT_PLANNED_CLUSTERS_FOR_FINITE_RANK")
        self.assertEqual(out["rank"], 9)
        self.assertIsNone(out["threshold_v"])

    def test_absence_retains_denominator(self):
        data = design(19)
        data["evidence"][0].update(status="MISSING", upper_residual_v=None)
        out = audit(data)
        self.assertEqual((out["status"], out["n_clusters"], out["rank"]), ("PASS",19,18))
        self.assertEqual(out["cluster_counts"]["MISSING"], 1)
        data["evidence"][1].update(status="UNQUALIFIED", upper_residual_v=None)
        out = audit(data)
        self.assertEqual((out["status"], out["rank"]), ("HOLD",18))
        self.assertEqual(out["reason"], "UNKNOWN_EVIDENCE_AT_REQUIRED_RANK")
        self.assertIsNone(out["threshold_v"])
        data["evidence"].pop()
        with self.assertRaises(ValueError):
            audit(data)

    def test_does_not_raise_or_clip_budget(self):
        data = design()
        data["evidence"][4]["upper_residual_v"] = "11/1000"
        out = audit(data)
        self.assertEqual(out["reason"], "ABOVE_HARD_BUDGET")
        self.assertEqual(out["candidate_threshold_v"], "11/1000")
        self.assertEqual(out["hard_budget_v"], "1/100")
        self.assertIsNone(out["threshold_v"])

    def test_marginal_not_conditional_and_censoring_oracle(self):
        # All 3^5 latent ties/separations, rotate held cluster once each.
        # Two deterministic one-sided obscuration patterns, not MC sampling.
        n = 4
        for truths in product((0, 1, 2), repeat=n+1):
            for dropout in (0, 1):
                failures = 0
                for held in range(n+1):
                    data = design(n, alpha="2/5", budget="2")
                    values = [truths[i] for i in range(n+1) if i != held]
                    bounds = [v+int(j%3 == 0) for j,v in enumerate(values)]
                    if dropout:
                        bounds[0] = float("inf")
                    for j, value in enumerate(bounds):
                        if value == float("inf"):
                            data["evidence"][j].update(status="MISSING", upper_residual_v=None)
                        else:
                            data["evidence"][j]["upper_residual_v"] = value
                    out = audit(data)
                    self.assertEqual(out["rank"], 3)
                    self.assertEqual(Fraction(out["candidate_threshold_v"]), sorted(bounds)[2])
                    if out["status"] == "PASS" and truths[held] > Fraction(out["threshold_v"]):
                        failures += 1
                self.assertLessEqual(failures, 2)

    def test_rejects_confounded_or_malformed_roster(self):
        data = design()
        for mutate in [
            lambda x: x["evidence"][1].update(cluster_id="s-0"),
            lambda x: x["evidence"][1].update(cluster_id="injected"),
            lambda x: x["evidence"][1].update(condition="HISTORY_B"),
            lambda x: x["evidence"][1].update(upper_residual_v="-1"),
            lambda x: x["evidence"][1].update(status="MISSING"),
            lambda x: x["evidence"][1].update(status="UNQUALIFIED",upper_residual_v=0),
            lambda x: x["planned_cluster_ids"].append("s-0"),
            lambda x: x.update(alpha=0.10),
        ]:
            changed = deepcopy(data)
            mutate(changed)
            with self.assertRaises(ValueError):
                audit(changed)

    def test_cli_frozen_plan_and_evidence_are_separately_pinned(self):
        plan = design()
        receipt = {"fixture_signature_sha256":plan["fixture_signature_sha256"],
                   "evidence":plan.pop("evidence")}
        with TemporaryDirectory() as folder:
            a,b = Path(folder)/"plan.json",Path(folder)/"receipt.json"
            raw_a,raw_b = [json.dumps(x).encode() for x in (plan,receipt)]
            a.write_bytes(raw_a)
            b.write_bytes(raw_b)
            def call(ra=raw_a, rb=raw_b):
                return subprocess.run([sys.executable,str(TOOL),str(a),str(b),
                    "--expected-plan-sha256",sha256(ra).hexdigest(),
                    "--expected-receipt-sha256",sha256(rb).hexdigest()],
                    capture_output=True,check=False,text=True)
            passed = call()
            self.assertEqual(passed.returncode,0,passed.stdout+passed.stderr)
            self.assertEqual(json.loads(passed.stdout)["threshold_v"],"1/100")
            a.write_bytes(raw_a+b" ")
            self.assertEqual(call().returncode,2)
            a.write_bytes(raw_a)
            b.write_bytes(raw_b+b" ")
            self.assertEqual(call().returncode,2)
            receipt["fixture_signature_sha256"]="a"*64
            changed=json.dumps(receipt).encode()
            b.write_bytes(changed)
            self.assertEqual(call(rb=changed).returncode,2)


if __name__ == "__main__":
    unittest.main()
