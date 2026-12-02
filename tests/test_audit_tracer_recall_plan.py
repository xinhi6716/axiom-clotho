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

    def test_secondary_schedule_normalizes_exact_values_but_keeps_no_of_steps(self):
        record = self.fixture()
        src = {"channel_id": "SMU2", "unit": "V", "start": "-0.200", "stop": "0.20", "steps": 5}
        recalled = dict(src, start="-.2", stop="+0.2000")
        record["secondary_sweep"] = {"source": src, "recalled": recalled}
        out = self.call(record)
        self.assertEqual(out["var2_schedule_comparison"]["differing_fields"], [])
        self.assertEqual(out["var2_schedule_comparison"]["source"]["start"], "-1/5")
        self.assertFalse(out["full_protocol_equivalence_assessed"])
        recalled["steps"] = 3  # Same endpoints and hold; interior bias settings not preserved.
        out = self.call(record, code=1)
        self.assertEqual(out["reasons"], ["recalled_var2_schedule_differs_from_source"])
        self.assertEqual(out["var2_schedule_comparison"]["differing_fields"], ["steps"])

    def test_secondary_schedule_detects_order_unit_channel_and_missing_sweep(self):
        record = self.fixture()
        src = {"channel_id": "SMU2", "unit": "A", "start": "0.01", "stop": "-0.01", "steps": 3}
        recalled = dict(src, channel_id="SMU3", unit="V", start=src["stop"], stop=src["start"])
        record["secondary_sweep"] = {"source": src, "recalled": recalled}
        out = self.call(record, code=1)
        self.assertEqual(out["var2_schedule_comparison"]["differing_fields"],
                         ["channel_id", "unit", "start", "stop"])
        for pair in [(src, None), (None, recalled)]:
            with self.subTest(pair=pair):
                record["secondary_sweep"] = dict(zip(("source", "recalled"), pair))
                self.assertEqual(self.call(record, code=1)["var2_schedule_comparison"]["differing_fields"],
                                 ["active"])
        record["secondary_sweep"] = {"source": None, "recalled": None}
        self.assertEqual(self.call(record)["var2_schedule_comparison"]["differing_fields"], [])
        del record["secondary_sweep"]
        self.assertNotIn("var2_schedule_comparison", self.call(record))

    def test_secondary_schedule_rejects_invalid_declared_steps_or_partial_capture(self):
        record = self.fixture()
        src = {"channel_id": "SMU2", "unit": "V", "start": "0", "stop": "1", "steps": 1}
        record["secondary_sweep"] = {"source": src, "recalled": dict(src)}
        self.assertEqual(self.call(record)["var2_schedule_comparison"]["source"]["steps"], 1)
        record["secondary_sweep"]["recalled"]["steps"] = 102
        self.assertEqual(self.call(record, code=1)["var2_schedule_comparison"]["differing_fields"], ["steps"])
        for steps in (False, 0, "1", 102):
            src["steps"] = steps
            self.assertIn("invalid VAR2 No. of Steps", self.call(record, code=2))
        del record["secondary_sweep"]["recalled"]
        self.assertIn("expected object", self.call(record, code=2))

    def primary(self, record):
        source = {"channel_id": "SMU1", "unit": "V", "sweep_mode": "LIN-DBL",
                  "steps": 101, "interlacing": 1}
        recalled = {"channel_id": "SMU1", "unit": "V", "direction": "double",
                    "spacing": "LINEAR", "steps": 101}
        record["primary_grid"] = {"source": source, "recalled": recalled}
        return source, recalled

    def test_primary_grid_catches_same_endpoints_but_dropped_return_and_step_change(self):
        record = self.fixture()
        _, recalled = self.primary(record)
        control = self.call(record)
        self.assertFalse(control["full_protocol_equivalence_assessed"])
        self.assertTrue(control["var1_grid_comparison"]["step_count_compared"])
        recalled.update(direction="single", steps=51)
        out = self.call(record, code=1)
        self.assertEqual(out["status"], "NOT_PRESERVED")
        self.assertEqual(out["var1_grid_comparison"]["differing_fields"], ["direction", "steps"])
        self.assertEqual(out["reasons"], ["recalled_var1_grid_differs_from_source"])

    def test_primary_grid_catches_channel_unit_and_spacing_family(self):
        record = self.fixture()
        _, recalled = self.primary(record)
        recalled.update(channel_id="SMU2", unit="A", spacing="LOG25")
        out = self.call(record, code=1)
        self.assertEqual(out["var1_grid_comparison"]["differing_fields"],
                         ["channel_id", "unit", "spacing_family"])
        self.assertFalse(out["var1_grid_comparison"]["step_count_compared"])

    def test_primary_grid_refuses_to_certify_log_or_interlaced_grid(self):
        for mode, spacing, interlacing, why in [
            ("LOG-DBL", "LOG50", 1, "nonlinear_point_grid_not_compared"),
            ("LIN-DBL", "LINEAR", 3, "interlaced_point_grid_not_compared"),
        ]:
            with self.subTest(mode=mode, interlacing=interlacing):
                record = self.fixture()
                source, recalled = self.primary(record)
                source.update(sweep_mode=mode, interlacing=interlacing)
                recalled["spacing"] = spacing
                out = self.call(record, code=1)
                self.assertEqual(out["status"], "CHECKED_SUBSET_UNVERIFIED")
                self.assertEqual(out["var1_grid_comparison"]["unverified"], [why])
                self.assertEqual(out["reasons"], [])

    def test_primary_grid_rejects_partial_and_invalid_settings(self):
        record = self.fixture()
        source, _ = self.primary(record)
        for value in (0, True, 101):
            with self.subTest(value=value):
                source["interlacing"] = value
                self.assertIn("invalid VAR1 No. of Steps", self.call(record, code=2))
        source["interlacing"] = 1
        del record["primary_grid"]["recalled"]
        self.assertIn("expected object", self.call(record, code=2))
