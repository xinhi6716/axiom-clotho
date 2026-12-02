import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/audit_tracer_recall_plan.py"


class TracerRecallTests(unittest.TestCase):
    def call(self, record, *, code=0):
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / "receipt.json"
            receipt.write_text(record if isinstance(record, str) else json.dumps(record), encoding="utf-8")
            result = subprocess.run([sys.executable, str(TOOL), str(receipt)],
                                    capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, code, result.stderr or result.stdout)
        return json.loads(result.stdout) if code < 2 else result.stderr

    def fixture(self, *, dual=False, var2="0.1"):
        return {
            "source": {"var1_start": "-0.1", "var1_stop": "0.2", "dual_polarity": dual,
                       "var1_hold_s": "0.1", "effective_var2_hold_s": var2},
            "recalled": {"mode": "multi_channel_iv_sweep", "var1_start": "-0.10",
                         "var1_stop": "0.20", "hold_s": "0.100"},
        }

    def test_signs_seen_but_second_leg_lost_and_hold_shortened(self):
        out = self.call(self.fixture(dual=True, var2="0.5"), code=1)
        self.assertEqual(out["reasons"], ["mirrored_var1_leg_not_converted", "first_step_hold_changed"])
        self.assertEqual(out["source_var1_mirrored_leg"], {"start": "1/10", "stop": "-1/5"})
        self.assertEqual(out["observed_minus_source_first_step_hold_s"], "-2/5")

    def test_mirrored_leg_order_not_inferred_from_voltage_set(self):
        record = self.fixture(dual=True)
        record["source"]["var1_stop"] = record["recalled"]["var1_stop"] = "0.1"
        self.assertEqual(self.call(record, code=1)["reasons"], ["mirrored_var1_leg_not_converted"])

    def test_numerically_equal_and_inapplicable_secondary_hold(self):
        for value in [None, "0", "0.1000"]:
            with self.subTest(value=value):
                out = self.call(self.fixture(var2=value))
                self.assertFalse(out["full_protocol_equivalence_assessed"])
                self.assertEqual(out["status"], "CHECKED_SUBSET_PRESERVED")

    def test_preferred_hold_is_exact_and_distinguishes_unexpected_recall(self):
        record = self.fixture(var2="0.10000000000000000000000000000001")
        out = self.call(record, code=1)
        self.assertEqual(out["reasons"], ["first_step_hold_changed"])
        record["recalled"]["hold_s"] = record["source"]["effective_var2_hold_s"]
        out = self.call(record, code=1)
        self.assertEqual(out["reasons"], ["recalled_hold_differs_from_expected_var1"])
        self.assertEqual(out["observed_minus_source_first_step_hold_s"], "0")

    def test_wrong_mode_and_reversed_first_leg(self):
        record = self.fixture()
        record["recalled"].update(mode="tracer", var1_start="0.2", var1_stop="-0.1")
        self.assertEqual(self.call(record, code=1)["reasons"],
                         ["unexpected_recalled_mode", "recalled_var1_endpoints_differ_from_expected"])

    def test_reject_duplicate_keys_and_wrong_hold_type(self):
        self.assertIn("duplicate JSON key", self.call('{"source":0,"source":1}', code=2))
        for hold in [None, "-0.1", True, "NaN", "1e-10", 0.1]:
            record = self.fixture()
            record["recalled"]["hold_s"] = hold
            self.assertIn("invalid Tracer recall receipt", self.call(record, code=2))

    def test_reject_blank_unknown_or_missing_evidence(self):
        self.assertIn("too large", self.call(" " * 16_385, code=2))
        record = self.fixture()
        record["source"].pop("effective_var2_hold_s")
        self.assertIn("expected object", self.call(record, code=2))
