from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools.audit_held_prediction_roster import reconcile

TOOL = Path(__file__).resolve().parents[1] / "tools/audit_held_prediction_roster.py"


def fixture():
    rows = [{"repeat": repeat, "outer_fold": fold, "source_row": source}
            for repeat, fold, source in [("r0", "f0", "s0"), ("r0", "f1", "s1"),
                                          ("r1", "f1", "s0"), ("r1", "f0", "s1")]]
    arms = ["candidate", "baseline"]
    return {"arms": arms, "rows": rows}, {"attempts": [
        {**row, "arm": arm, "status": "PREDICTED", "failure_code": None}
        for arm, row in product(arms, rows)
    ]}


class HeldRoster(TestCase):
    def test_repeats_are_distinct_and_order_independent(self):
        plan, receipt = fixture()
        result = reconcile(plan, receipt)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["score_coverage_status"], "COMPLETE")
        self.assertEqual(result["joint_predicted_rows"], 4)
        self.assertEqual(reconcile(plan, {"attempts": receipt["attempts"][::-1]}), result)

    def test_duplicate_preserves_global_attempt_count_but_hides_missing_row(self):
        plan, receipt = fixture()
        receipt["attempts"][0] = receipt["attempts"][1]
        result = reconcile(plan, receipt)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["missing"]["count"], 1)
        self.assertEqual(result["duplicated"]["count"], 1)
        self.assertEqual(result["unexpected"]["count"], 0)
        self.assertIsNone(result["joint_predicted_rows"])

    def test_wrong_fold_wrong_arm_and_empty_are_not_complete(self):
        for field, value in (("outer_fold", "f1"), ("repeat", "r9"), ("arm", "unplanned")):
            with self.subTest(field=field):
                plan, receipt = fixture()
                receipt["attempts"][0][field] = value
                result = reconcile(plan, receipt)
                self.assertEqual(result["missing"]["count"], 1)
                self.assertEqual(result["unexpected"]["count"], 1)
                self.assertEqual(result["score_coverage_status"], "NOT_EVALUATED")
        self.assertEqual(reconcile(plan, {"attempts": []})["missing"]["count"], 8)

    def test_joint_scope_decreases_when_failures_differ_across_arms(self):
        plan, receipt = fixture()
        for index in (0, 5):
            receipt["attempts"][index].update(status="FAILED", failure_code="OOM")
        result = reconcile(plan, receipt)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["score_coverage_status"], "PARTIAL")
        self.assertEqual(result["joint_predicted_rows"], 2)
        for arm in plan["arms"]:
            self.assertEqual(result["by_arm"][arm],
                             {"expected": 4, "accounted_once": 4, "predicted_once": 3, "failed_once": 1})
        for row in receipt["attempts"]:
            row.update(status="FAILED", failure_code="SKIPPED")
        self.assertEqual(reconcile(plan, receipt)["score_coverage_status"], "NONE")

    def test_malformed_plan_or_receipt_rejected(self):
        plan, receipt = fixture()
        for row in (dict(plan["rows"][0]), {**plan["rows"][0], "outer_fold": "f9"}):
            with self.assertRaises(ValueError):
                reconcile({**plan, "rows": [*plan["rows"], row]}, receipt)
        with self.assertRaises(ValueError):
            reconcile({**plan, "arms": ["same", "same"]}, receipt)
        for updates in ({"failure_code": "dirty"}, {"status": "FAILED"}, {"status": "SKIPPED"},
                        {"metric": 1}, {"source_row": " a"}, {"outer_fold": 0}):
            altered = deepcopy(receipt)
            altered["attempts"][0].update(updates)
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                reconcile(plan, altered)

    def test_exhaustive_small_accounting_and_joint_prediction(self):
        plan = {"arms": ["a", "b"], "rows": [
            {"repeat": "r", "outer_fold": fold, "source_row": source}
            for fold, source in [("f0", "x"), ("f1", "y")]
        ]}
        schedule = list(product(plan["arms"], plan["rows"]))
        for flags in product(range(4), repeat=len(schedule)):
            # 0 missing; 1 exactly one prediction; 2 exactly one failure;
            # 3 duplicate with contradictory statuses.
            attempts = []
            for (arm, row), flag in zip(schedule, flags):
                if flag in (1, 3):
                    attempts.append({**row, "arm": arm, "status": "PREDICTED", "failure_code": None})
                if flag in (2, 3):
                    attempts.append({**row, "arm": arm, "status": "FAILED", "failure_code": "OOM"})
            result = reconcile(plan, {"attempts": attempts})
            self.assertEqual(result["missing"]["count"], flags.count(0))
            self.assertEqual(result["duplicated"]["count"], flags.count(3))
            can_account = all(f in (1, 2) for f in flags)
            self.assertEqual(result["status"], "PASS" if can_account else "HOLD")
            oracle_joint = sum(flags[i] == flags[i + 2] == 1 for i in (0, 1))
            self.assertEqual(result["joint_predicted_rows"], oracle_joint if can_account else None)

    def test_cli_pins_both_files_and_rejects_duplicate_json_fields(self):
        plan, receipt = fixture()
        with TemporaryDirectory() as temp:
            expected, actual = (Path(temp) / name for name in ("expected.json", "attempts.json"))
            raw_plan, raw_receipt = (json.dumps(x).encode() for x in (plan, receipt))
            expected.write_bytes(raw_plan)
            actual.write_bytes(raw_receipt)
            get_cmd = lambda a, b: [sys.executable, str(TOOL), str(expected), str(actual),
                                    "--expected-plan-sha256", sha256(a).hexdigest(),
                                    "--expected-receipt-sha256", sha256(b).hexdigest()]
            result = subprocess.run(get_cmd(raw_plan, raw_receipt), capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)["score_coverage_status"], "COMPLETE")
            for a, b in ((b"wrong", raw_receipt), (raw_plan, b"wrong")):
                result = subprocess.run(get_cmd(a, b), capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn("SHA-256", json.loads(result.stdout)["reason"])
            malformed = b'{"attempts":[],"attempts":[]}'
            actual.write_bytes(malformed)
            result = subprocess.run(get_cmd(raw_plan, malformed), capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(json.loads(result.stdout)["status"], "HOLD")


    def test_strict_cli_distinguishes_scoring_coverage_from_accounting(self):
        plan, complete = fixture()
        partial, none = deepcopy(complete), deepcopy(complete)
        partial["attempts"][0].update(status="FAILED", failure_code="OOM")
        for row in none["attempts"]:
            row.update(status="FAILED", failure_code="OOM")
        structural_hold = {"attempts": complete["attempts"][1:]}
        with TemporaryDirectory() as temp:
            expected, actual = (Path(temp) / name for name in ("plan.json", "receipt.json"))
            raw_plan = json.dumps(plan).encode()
            expected.write_bytes(raw_plan)
            for receipt, accounting, coverage, default_exit, gate_exit in (
                (complete, "PASS", "COMPLETE", 0, 0),
                (partial, "PASS", "PARTIAL", 0, 1),
                (none, "PASS", "NONE", 0, 1),
                (structural_hold, "HOLD", "NOT_EVALUATED", 2, 2),
            ):
                with self.subTest(coverage=coverage):
                    raw_receipt = json.dumps(receipt).encode()
                    actual.write_bytes(raw_receipt)
                    cmd = [sys.executable, str(TOOL), str(expected), str(actual),
                           "--expected-plan-sha256", sha256(raw_plan).hexdigest(),
                           "--expected-receipt-sha256", sha256(raw_receipt).hexdigest()]
                    default = subprocess.run(cmd, capture_output=True)
                    guarded = subprocess.run([*cmd, "--require-complete-score-coverage"],
                                             capture_output=True)
                    self.assertEqual(default.returncode, default_exit, default.stderr)
                    self.assertEqual(guarded.returncode, gate_exit, guarded.stderr)
                    self.assertEqual(guarded.stdout, default.stdout)
                    result = json.loads(guarded.stdout)
                    self.assertEqual(result["status"], accounting)
                    self.assertEqual(result["score_coverage_status"], coverage)
                    self.assertEqual(result["held_rows_per_arm"], 4)
            actual.write_bytes(b"tampered")
            invalid = subprocess.run([*cmd, "--require-complete-score-coverage"],
                                     capture_output=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("SHA-256", json.loads(invalid.stdout)["reason"])
