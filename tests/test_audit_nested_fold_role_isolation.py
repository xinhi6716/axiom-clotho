from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_nested_fold_role_isolation import audit

TOOL = Path(__file__).resolve().parents[1] / "tools/audit_nested_fold_role_isolation.py"


def fit(repeat, outer, inner, train, held):
    return dict(repeat=repeat, outer_fold=outer, inner_fold=inner,
                train=list(train), held=list(held))


def loo(n=3, repeats=1):
    entities = [f"device-{i}" for i in range(n)]
    fits = []
    for repeat in range(repeats):
        for i, entity in enumerate(entities):
            train = entities[:i] + entities[i + 1:]
            fits.append(fit(str(repeat), str(i), None, train, [entity]))
            for j, valid in enumerate(train):
                fits.append(fit(str(repeat), str(i), str(j), train[:j] + train[j + 1:], [valid]))
    return {"fits": fits}


def codes(result):
    return {r["code"] for r in result["findings"]}


class NestedMembershipTests(unittest.TestCase):
    def test_clean_repeated_group_cv_and_order_insensitive(self):
        for n in range(3, 9):
            with self.subTest(n=n):
                plan = loo(n, 2)
                executed = deepcopy(plan)
                executed["fits"].reverse()
                for role in executed["fits"]:
                    role["train"].reverse()
                    role["held"].reverse()
                self.assertEqual(audit(plan, executed)["status"], "PASS")

    def test_inner_overlap_and_outer_held_contamination(self):
        plan = loo(4)
        actual = deepcopy(plan)
        actual["fits"][1]["train"].extend(["device-0", "device-1"])
        self.assertEqual(codes(audit(plan, actual)), {
            "CROSS_ROLE_ENTITY", "INNER_NOT_EXACT_OUTER_TRAIN_PARTITION",
            "EXECUTED_ROLE_MEMBERSHIP_DIFFERS",
        })

    def test_inner_shrinking_does_not_pass_simple_subset_check(self):
        plan = loo(4)
        actual = deepcopy(plan)
        actual["fits"][1]["train"].pop()
        self.assertEqual(codes(audit(plan, actual)), {
            "INNER_NOT_EXACT_OUTER_TRAIN_PARTITION", "EXECUTED_ROLE_MEMBERSHIP_DIFFERS",
        })

    def test_wrong_exact_role_even_when_cv_remains_valid(self):
        plan = loo(4, 2)
        actual = deepcopy(plan)
        actual["fits"][1]["inner_fold"], actual["fits"][2]["inner_fold"] = "1", "0"
        self.assertEqual(codes(audit(plan, actual)), {"EXECUTED_ROLE_MEMBERSHIP_DIFFERS"})

    def test_orphan_must_not_use_same_fold_name_from_other_repeat(self):
        plan = loo(4, 2)
        actual = deepcopy(plan)
        actual["fits"].pop(0)
        self.assertTrue({"MISSING_PARENT_OUTER_FIT", "MISSING_EXECUTED_FIT"}
                        <= codes(audit(plan, actual)))

    def test_nonoverlap_not_enough_if_outer_fold_is_omitted(self):
        plan = loo(3)
        actual = {"fits": plan["fits"][3:]}
        finding = audit(plan, actual)
        self.assertEqual(finding["status"], "HOLD")
        self.assertTrue({"INCOMPLETE_OUTER_HELD_PARTITION", "MISSING_EXECUTED_FIT"} <= codes(finding))

    def test_malformed_or_invalid_plan_fails_even_if_identical_execution(self):
        malformed = loo()
        malformed["fits"][0]["train"].append("device-1")
        with self.assertRaisesRegex(ValueError, "duplicate canonical"):
            audit(malformed, malformed)
        malformed = loo()
        malformed["fits"].append(deepcopy(malformed["fits"][1]))
        with self.assertRaisesRegex(ValueError, "duplicate fit"):
            audit(malformed, malformed)
        invalid = loo()
        invalid["fits"][1]["train"].append("device-0")
        result = audit(invalid, invalid)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual({x["source"] for x in result["findings"]}, {"plan", "executed"})

    def test_duplicate_validation_in_partition_not_pooled_across_outer_folds(self):
        plan = loo()
        actual = deepcopy(plan)
        actual["fits"][2]["train"] = actual["fits"][1]["train"].copy()
        actual["fits"][2]["held"] = actual["fits"][1]["held"].copy()
        self.assertTrue({"REPEATED_INNER_VALIDATION_ENTITY", "INCOMPLETE_INNER_VALIDATION_PARTITION"}
                        <= codes(audit(plan, actual)))

    def test_executed_extra_fit_and_repeat_mismatch(self):
        plan = loo(4, 2)
        actual = deepcopy(plan)
        actual["fits"].append(fit("2", "0", None, ["fresh-1"], ["fresh-0"]))
        self.assertTrue({"UNEXPECTED_EXECUTED_FIT", "REPEAT_UNIVERSE_MISMATCH"} <= codes(audit(plan, actual)))

    def test_cli_independent_byte_pins_and_duplicate_json_keys(self):
        with TemporaryDirectory() as directory:
            plan, observed = Path(directory) / "p.json", Path(directory) / "r.json"
            plan.write_text(json.dumps(loo()))
            observed.write_text(json.dumps(loo(), indent=2))
            plan_hash = sha256(plan.read_bytes()).hexdigest()
            command = [sys.executable, str(TOOL), str(plan), str(observed),
                       "--expected-plan-sha256", plan_hash, "--expected-executed-sha256"]

            def run(digest):
                process = subprocess.run(command + [digest], capture_output=True, check=False)
                return process.returncode, json.loads(process.stdout)

            observed_hash = sha256(observed.read_bytes()).hexdigest()
            self.assertEqual(run(observed_hash)[0], 0)
            self.assertEqual(run(observed_hash)[1]["executed_sha256"], observed_hash)
            self.assertEqual(run(plan_hash)[0], 2)
            observed.write_text('{"fits":[],"fits":[]}')
            rejects_duplicate = run(sha256(observed.read_bytes()).hexdigest())
            self.assertEqual(rejects_duplicate[0], 2)
            self.assertIn("duplicate", rejects_duplicate[1]["reason"].lower())


if __name__ == "__main__":
    unittest.main()
