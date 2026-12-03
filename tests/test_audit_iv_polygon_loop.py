import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from audit_iv_polygon_loop import audit


class TestRecordedPolygon(unittest.TestCase):
    def test_reverse_translation_exact(self):
        rect = [["0", "0"], ["0", "0.003"], ["0.2", "0.003"], ["0.2", "0"], ["0", "0"]]
        shifted = [["5", "-1"], ["5", "-0.997"], ["5.2", "-0.997"], ["5.2", "-1"], ["5", "-1"]]
        a, b, c = (audit({"ordered_vi_samples": x}) for x in (rect, rect[::-1], shifted))
        self.assertEqual(a, c)
        self.assertEqual(a["signed_integral_i_dv_v_a"], "3/5000")
        self.assertEqual(b["signed_integral_i_dv_v_a"], "-3/5000")
        self.assertEqual(a["net_orientation"], "CLOCKWISE")
        self.assertEqual(b["net_orientation"], "COUNTERCLOCKWISE")

    def test_two_signed_lobes_can_cancel(self):
        a = [["0", "0"], ["0", "1"], ["1", "1"], ["1", "0"], ["0", "0"]]
        b = [["0", "0"], ["-1", "0"], ["-1", "-1"], ["0", "-1"], ["0", "0"]]
        result = audit({"ordered_vi_samples": a + b[1:]})
        self.assertEqual(result["absolute_net_integral_v_a"], "0")
        self.assertEqual(result["ordered_segment_count"], 8)
        self.assertEqual(result["net_orientation"], "ZERO")

    def test_open_or_missing_value_does_not_infer_closure(self):
        for bad in (["0", "0.0001"], ["0.0001", "0"], ["0", None], [0, "0"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit({"ordered_vi_samples": [["0", "0"], ["1", "0"], ["0", "1"], bad]})

    def test_cli_status_and_no_output_for_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            cmd = [sys.executable, str(ROOT / "tools" / "audit_iv_polygon_loop.py"), str(path)]
            path.write_text('{"ordered_vi_samples":[["0","0"],["1","0"],["0","1"],["0","0"]]}')
            good = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["signed_integral_i_dv_v_a"], "-1/2")
            path.write_text('{"ordered_vi_samples":[],"ordered_vi_samples":[]}')
            bad = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, "")
            self.assertIn("duplicate JSON key", bad.stderr)
