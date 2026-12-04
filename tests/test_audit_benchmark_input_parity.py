import copy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_benchmark_input_parity import audit

TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_benchmark_input_parity.py"


def fixture():
    first = {"fit_id": "r0.f0", "observation_sha256": "1" * 64,
             "feature_contract_sha256": "2" * 64, "target_contract_sha256": "3" * 64,
             "budget": {"training_rows": 40, "held_rows": 6}}
    second = {**first, "fit_id": "r0.f1", "observation_sha256": "4" * 64,
              "budget": {"training_rows": 36, "held_rows": 10}}
    plan = {"arms": ["ridge", "tabpfn"], "fits": [first, second]}
    receipt = {"fits": [{**copy.deepcopy(f), "arm": arm, "implementation_sha256": s * 64}
                        for arm, s in [("ridge", "a"), ("tabpfn", "b")] for f in plan["fits"]]}
    return plan, receipt


class InputParity(unittest.TestCase):
    def test_distinct_implementations_same_input(self):
        plan, receipt = fixture()
        res = audit(plan, receipt)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual({x["implementation_sha256"] for x in res["implementation_digests"]},
                         {"a" * 64, "b" * 64})
        self.assertEqual(res, audit(plan, {"fits": receipt["fits"][::-1]}))

    def test_equal_budget_does_not_hide_new_features_or_mask(self):
        plan, receipt = fixture()
        receipt["fits"][2]["feature_contract_sha256"] = "5" * 64
        receipt["fits"][2]["target_contract_sha256"] = "6" * 64
        r = audit(plan, receipt)
        self.assertEqual(r["status"], "HOLD")
        self.assertEqual(r["mismatches"], [{"arm": "tabpfn", "fit_id": "r0.f0",
                                             "fields": ["feature_contract_sha256", "target_contract_sha256"]}])

    def test_smaller_context_equal_data_digest_cannot_pass(self):
        plan, receipt = fixture()
        receipt["fits"][0]["budget"]["training_rows"] -= 1
        self.assertEqual(audit(plan, receipt)["mismatches"][0]["fields"], ["training_rows"])

    def test_missing_fit_and_extra_fit_do_not_cancel(self):
        plan, receipt = fixture()
        receipt["fits"][0]["fit_id"] = "r0.f2"
        r = audit(plan, receipt)
        self.assertEqual(r["status"], "HOLD")
        self.assertEqual(r["planned_arm_fits"], r["actual_arm_fits"])
        self.assertEqual(r["missing"], [{"arm": "ridge", "fit_id": "r0.f0"}])
        self.assertEqual(r["extra"], [{"arm": "ridge", "fit_id": "r0.f2"}])

    def test_both_arms_drifting_does_not_pass(self):
        plan, receipt = fixture()
        for i in [0, 2]:
            receipt["fits"][i]["observation_sha256"] = "f" * 64
        self.assertEqual(len(audit(plan, receipt)["mismatches"]), 2)

    def test_reject_duplicate_and_boolean_count(self):
        plan, receipt = fixture()
        self.assertEqual(len(audit(plan, {"fits": []})["missing"]), 4)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(plan, {"fits": receipt["fits"] + receipt["fits"][:1]})
        receipt["fits"][0]["budget"]["held_rows"] = True
        with self.assertRaisesRegex(ValueError, "budget"):
            audit(plan, receipt)

    def test_cli_binds_both_inputs(self):
        plan, receipt = fixture()
        with TemporaryDirectory() as tmp:
            files = [Path(tmp, "plan.json"), Path(tmp, "receipt.json")]
            for p, data in zip(files, (plan, receipt), strict=True):
                p.write_text(json.dumps(data), encoding="utf-8")
            pins = [sha256(p.read_bytes()).hexdigest() for p in files]
            cmd = [sys.executable, str(TOOL), *map(str, files),
                   "--expected-plan-sha256", pins[0], "--expected-receipt-sha256", pins[1]]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["receipt_sha256"], pins[1])
            files[1].write_bytes(files[1].read_bytes() + b" ")
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("mismatch", json.loads(run.stdout)["reason"])
