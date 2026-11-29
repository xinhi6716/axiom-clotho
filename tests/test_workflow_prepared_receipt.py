"""A run can pin its own fully validated preparation, even before ML import."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import shutil
import unittest
from unittest.mock import patch

import test_workflow_fit_budget as helper

from mlworkflow import cli, contracts as c, regression as flow


class PreparedReceiptTests(unittest.TestCase):
    setUp = helper.WorkflowFitBudgetTests.setUp
    prepare = helper.WorkflowFitBudgetTests.prepare

    def invoke(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_cli_full_plan_digest_pins_real_run_for_both_adapters(self):
        for workflow in ("rram", "fet"):
            with self.subTest(workflow=workflow):
                prepared = self.prepare(workflow)
                output = prepared.with_name("run")
                code, stdout, stderr = self.invoke(["plan", "--prepared", str(prepared)])
                self.assertEqual((code, stderr), (0, ""))
                plan = flow.parse_json(stdout.encode())
                receipt = hashlib.sha256((prepared / "COMPLETE.json").read_bytes()).hexdigest()
                self.assertEqual(plan["prepared_receipt_sha256"], receipt)
                self.assertEqual(self.invoke(["run", "--prepared", str(prepared), "--output-dir", str(output),
                                              "--expected-prepared-receipt-sha256", receipt.upper()]),
                                 (0, "Completed run. Keep the complete bundle together; checksums are not scientific validation.\n", ""))
                result = c.parse_json((output / "run.json").read_bytes())
                self.assertEqual(result["prepared_receipt_sha256"], receipt)
                self.assertEqual(result["plan"], plan)

    def test_valid_replacement_at_same_path_rejected_before_planning_or_output(self):
        for workflow in ("rram", "fet"):
            with self.subTest(workflow=workflow):
                prepared = self.prepare(workflow)
                plan = flow.plan(prepared)
                replacement = self.prepare(workflow, seed=123)
                saved = prepared.with_name("previous")
                prepared.rename(saved)
                shutil.copytree(replacement, prepared)
                self.assertNotEqual(flow.plan(prepared)["prepared_receipt_sha256"],
                                    plan["prepared_receipt_sha256"])
                original = helper.snapshot(prepared)
                output = prepared.with_name("output")
                with patch("builtins.__import__", wraps=__import__) as imported, \
                        patch("groupbench.plan_benchmark", side_effect=AssertionError("planning ran")), \
                        patch("groupbench.benchmark", side_effect=AssertionError("fitting ran")), \
                        patch("groupbench.fit_predict", side_effect=AssertionError("fitting ran")):
                    imported.reset_mock()
                    code, stdout, stderr = self.invoke(["run", "--prepared", str(prepared), "--output-dir", str(output),
                                                        "--expected-prepared-receipt-sha256",
                                                        plan["prepared_receipt_sha256"]])
                    imports = [call.args[0] for call in imported.call_args_list]
                self.assertEqual((code, stdout), (2, ""))
                self.assertIn("differs from the expected plan; no fitting was performed", stderr)
                self.assertNotIn(str(prepared), stderr)
                self.assertNotIn(plan["prepared_receipt_sha256"], stderr)
                self.assertFalse({"groupbench", "pandas"} & set(imports))
                self.assertFalse(output.exists())
                self.assertEqual(helper.snapshot(prepared), original)
                # Backward-compatible unpinned run would accept the replacement.
                unpinned = self.invoke(["run", "--prepared", str(prepared), "--output-dir", str(output)])
                self.assertEqual((unpinned[0], unpinned[2]), (0, ""))
                report = c.parse_json((output / "run.json").read_bytes())
                self.assertNotEqual(report["prepared_receipt_sha256"], plan["prepared_receipt_sha256"])

    def test_matching_receipt_does_not_waive_member_integrity(self):
        for workflow in ("rram", "fet"):
            with self.subTest(workflow=workflow):
                prepared = self.prepare(workflow)
                receipt = hashlib.sha256((prepared / "COMPLETE.json").read_bytes()).hexdigest()
                (prepared / "training.csv").write_bytes(b"modified payload")
                output = prepared.with_name("run")
                code, stdout, stderr = self.invoke(["run", "--prepared", str(prepared), "--output-dir", str(output),
                                                    "--expected-prepared-receipt-sha256", receipt])
                self.assertEqual((code, stdout), (2, ""))
                self.assertIn("saved bundle bytes changed", stderr)
                self.assertFalse(output.exists())

    def test_malformed_digest_declines_before_prepared_loading(self):
        output = self.root / "fresh"
        private = "PRIVATE_VALUE\n\x1b[33m"
        with patch.object(flow, "_prepared", side_effect=AssertionError("bundle opened")):
            code, stdout, stderr = self.invoke(["run", "--prepared", "PRIVATE_BUNDLE", "--output-dir",
                                                str(output), "--expected-prepared-receipt-sha256", private])
        self.assertEqual((code, stdout), (2, ""))
        self.assertIn("exactly 64 hexadecimal characters", stderr)
        self.assertNotIn("PRIVATE", stderr)
        self.assertNotIn("\x1b", stderr)
        self.assertFalse(output.exists())
