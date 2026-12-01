"""Test actual CLI calibration reference support and strict decisions."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools/paired_affine_offset_mae.py"
HEADER = b"reference,offset_lower,offset_upper\n"
REFERENCES = HEADER + b"wide,-2,2\nnegative,-2,-1.5\npositive,1.5,2\n"


class AffineReferenceSupportCLI(unittest.TestCase):
    def test_paired_decision_replays_on_the_union_but_not_its_hull(self):
        with TemporaryDirectory() as folder:
            roster, readings, references = [Path(folder) / name for name in ("r", "y", "refs")]
            roster.write_text("device,slot,prediction_a,prediction_b,offset_loading\n"
                              "A,0,-2,0,1\nB,0,2,0,1\nC,0,0,2,0\n")
            readings.write_text("device,slot,reading\nA,0,0\nB,0,0\nC,0,0\n")
            references.write_bytes(REFERENCES)
            basic = [sys.executable, str(SCRIPT), str(roster), str(readings),
                     "--roster-sha256", hashlib.sha256(roster.read_bytes()).hexdigest(),
                     "--offset-low", "-2", "--offset-high", "2", "--margin", "0.25"]
            pinned = ["--references", str(references), "--references-sha256",
                      hashlib.sha256(REFERENCES).hexdigest(), "--max-invalid", "1"]
            result = subprocess.run(basic+pinned, capture_output=True, check=True, text=True)
            result = json.loads(result.stdout)
            self.assertEqual(result["offset_support_components_exact"], [["-2", "-3/2"], ["3/2", "2"]])
            self.assertEqual(result["witness_offsets_exact"], ["-2", "-3/2"])
            self.assertEqual(result["common_offset_bounds_exact"], ["-2/3", "-1/3"])
            self.assertEqual(result["common_offset_decision"], "A_BETTER")
            self.assertEqual(result["references_sha256"], pinned[3])
            self.assertEqual(result["max_invalid"], 1)
            legacy = json.loads(subprocess.run(basic, capture_output=True, check=True, text=True).stdout)
            self.assertEqual(result["offset_hull_bounds_exact"], legacy["common_offset_bounds_exact"])
            self.assertEqual(result["offset_hull_decision"], legacy["common_offset_decision"])
            self.assertEqual(legacy["common_offset_bounds_exact"], ["-2/3", "2/3"])
            self.assertEqual(result["offset_hull_decision"], "NO_CERTIFIED_ADVANTAGE")
            self.assertNotIn("references_sha256", legacy)
            self.assertNotIn("offset_support_components_exact", legacy)

            for flags, diagnostic in [
                (pinned[:-2], b"together"),
                (pinned[:-1]+["0"], b"no feasible common offset"),
                (pinned[:3]+["0"*64]+pinned[4:], b"SHA-256 mismatch"),
                (pinned+["--epochs", str(references)], b"require a scalar offset"),
            ]:
                with self.subTest(flags=flags):
                    fail = subprocess.run(basic+flags, capture_output=True)
                    self.assertEqual(fail.returncode, 2)
                    self.assertFalse(fail.stdout)
                    self.assertIn(diagnostic, fail.stderr)
