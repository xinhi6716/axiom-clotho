import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/audit_calibration_reference_support.py"


class MandatoryAnchorTests(unittest.TestCase):
    def invoke(self, body, *options, grouped=False, budget=1, code=0):
        header = "reference,failure_unit" if grouped else "reference"
        raw = (header + ",offset_lower,offset_upper\n" + body).encode()
        with tempfile.TemporaryDirectory() as tmp:
            refs = Path(tmp) / "refs.csv"
            refs.write_bytes(raw)
            argv = [sys.executable, str(TOOL), "--references", str(refs),
                    "--references-sha256", hashlib.sha256(raw).hexdigest(),
                    "--offset-low", "-3", "--offset-high", "3", "--max-invalid", str(budget)]
            if grouped:
                argv.append("--grouped-fault-units")
            completed = subprocess.run(argv + list(options), check=False,
                                       capture_output=True, text=True, timeout=12)
        self.assertEqual(completed.returncode, code, completed.stderr)
        if code:
            self.assertEqual(completed.stdout, "")
            return completed.stderr
        return json.loads(completed.stdout)

    def test_budget_cannot_drop_anchor_but_can_drop_another_unit(self):
        rows = "anchor,-2,2\nleft,-3,-1\nright,1,3\n"
        unrestricted = self.invoke(rows, "--probe-offset", "-3", budget=2)
        self.assertTrue(unrestricted["probe"]["admissible"])
        self.assertNotIn("required_valid_ids", unrestricted)
        self.assertNotIn("failed_required_ids", unrestricted["probe"])
        self.assertEqual(self.invoke(rows, "--require-valid", "anchor", budget=1)
                         ["offset_support_exact"], [["-2", "-1"], ["1", "2"]])
        restricted = self.invoke(rows, "--require-valid", "anchor", "--probe-offset", "-3", budget=2)
        self.assertEqual(restricted["offset_support_exact"], [["-2", "2"]])
        self.assertEqual(restricted["probe"]["failure_count"], 2)
        self.assertEqual(restricted["probe"]["failed_required_ids"], ["anchor"])
        self.assertFalse(restricted["probe"]["admissible"])

    def test_grouped_required_anchor_is_conjunction(self):
        rows = "a,g,-1,0.5\nb,g,0.25,2\nc,broken,-2,-1\nd,broken,2,3\n"
        accepted = self.invoke(rows, "--require-valid", "g", "--probe-offset", "0.25",
                               "--perturbation-radius", "0.125", grouped=True, budget=2)
        self.assertEqual(accepted["offset_support_exact"], [["1/4", "1/2"]])
        self.assertTrue(accepted["probe"]["admissible"])
        self.assertEqual(accepted["probe"]["failed_ids"], ["broken"])
        self.assertEqual(accepted["perturbation_neighborhood"]["center_support_exact"], [["3/8", "3/8"]])
        rejected = self.invoke(rows, "--require-valid", "broken", grouped=True, budget=2)
        self.assertEqual(rejected["status"], "EMPTY_REFERENCE_SUPPORT")
        self.assertEqual(rejected["offset_support_exact"], [])
        self.assertIn("unknown", self.invoke(rows, "--require-valid", "a", grouped=True, code=2))

    def test_anchor_intersection_can_be_singleton(self):
        rows = "a,0,1\nb,1,2\n"
        accepted = self.invoke(rows, "--require-valid", "b", "--require-valid", "a")
        self.assertEqual(accepted["required_valid_ids"], ["a", "b"])
        self.assertEqual(accepted["offset_support_exact"], [["1", "1"]])
        self.assertIn("duplicate", self.invoke(rows, "--require-valid", "a",
                                               "--require-valid", "a", code=2))
