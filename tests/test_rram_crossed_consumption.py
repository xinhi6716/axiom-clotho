import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_rram_crossed_consumption import STAGES, audit_consumption
from tools.plan_rram_crossed_holdout import plan_split


class ConsumptionTests(unittest.TestCase):
    def setUp(self):
        self.roster = [{"row_id": r, "device_id": d, "calibration_epoch": e}
                       for r, d, e in (("fit", "a", "x"), ("other", "a", "x"),
                                       ("device-only", "b", "x"), ("epoch-only", "a", "y"),
                                       ("target", "b", "y"))]
        self.manifest = plan_split(self.roster, held_devices=["b"], held_epochs=["y"])
        self.arms = {name: {stage: [] for stage in STAGES} for name in ("lookup", "zero")}
        for stages in self.arms.values():
            stages["fit"] = ["fit"]
            stages["predict"] = ["target"]

    def test_each_phase_rejects_both_cross_edges_and_unknown_rows(self):
        self.assertTrue(audit_consumption(self.manifest, self.arms)["ok"])
        for stage in ("fit", "tune", "calibrate", "preprocess_fit"):
            for contaminant in ("device-only", "epoch-only", "target", "not-in-roster"):
                self.arms["lookup"][stage].append(contaminant)
                report = audit_consumption(self.manifest, self.arms)
                self.assertFalse(report["ok"])
                self.assertEqual(report["differences"]["lookup"][f"outside_fit_pool_{stage}"],
                                 [contaminant])
                self.arms["lookup"][stage].pop()

    def test_rejects_different_eligible_training_rows_and_wrong_query(self):
        self.arms["zero"]["fit"] = ["other"]
        self.arms["zero"]["predict"] = ["epoch-only"]
        report = audit_consumption(self.manifest, self.arms)
        self.assertEqual(report["differences"]["zero"],
                         {"missing_predictions": ["target"], "unexpected_predictions": ["epoch-only"],
                          "fit_row_difference": ["fit", "other"]})

    def test_clis_distinguish_clean_leakage_and_invalid_duplicate_keys(self):
        tool = Path(__file__).resolve().parents[1] / "tools/audit_rram_crossed_consumption.py"
        with tempfile.TemporaryDirectory() as temp:
            roster, evidence = Path(temp) / "roster.csv", Path(temp) / "arms.json"
            roster.write_text("row_id,device_id,calibration_epoch\n" +
                              "\n".join(",".join(r.values()) for r in self.roster), encoding="utf-8")
            cmd = [sys.executable, str(tool), str(roster), str(evidence),
                   "--held-device", "b", "--held-epoch", "y"]
            evidence.write_text(json.dumps(self.arms), encoding="utf-8")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.arms["lookup"]["calibrate"] = ["epoch-only"]
            evidence.write_text(json.dumps(self.arms), encoding="utf-8")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)
            evidence.write_text('{"same":{},"same":{}}', encoding="utf-8")
            invalid = subprocess.run(cmd, capture_output=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertIn(b"duplicate JSON key", invalid.stderr)


if __name__ == "__main__":
    unittest.main()
