import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/audit_calibration_reference_support.py"


class ReferencePerturbationTests(unittest.TestCase):
    def invoke(self, rows, *options, bounds=("-3", "3"), budget="1", grouped=False, code=0):
        header = "reference,failure_unit,offset_lower,offset_upper" if grouped else "reference,offset_lower,offset_upper"
        raw = (header + "\n" + rows).encode()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "refs.csv"
            path.write_bytes(raw)
            args = [sys.executable, str(TOOL), "--references", str(path), "--references-sha256",
                    hashlib.sha256(raw).hexdigest(), "--offset-low", bounds[0],
                    "--offset-high", bounds[1], "--max-invalid", budget]
            if grouped:
                args.append("--grouped-fault-units")
            result = subprocess.run(args + list(options), check=False, capture_output=True,
                                    text=True, timeout=12)
        self.assertEqual(result.returncode, code, result.stderr)
        if code:
            self.assertEqual(result.stdout, "")
            return result.stderr
        return json.loads(result.stdout)

    def test_disconnected_support_enforces_entire_neighborhood(self):
        rows = "a,-3,-1\nb,1,3\n"
        base = self.invoke(rows)
        self.assertNotIn("perturbation_neighborhood", base)
        self.assertEqual(base["offset_support_exact"], [["-3", "-1"], ["1", "3"]])
        result = self.invoke(rows, "--perturbation-radius", "1", "--probe-offset", "-2")
        self.assertEqual(result["perturbation_neighborhood"], {
            "radius_exact": "1", "center_support_exact": [["-2", "-2"], ["2", "2"]],
            "probe_neighborhood_admissible": True,
        })
        result = self.invoke(rows, "--perturbation-radius", "1", "--probe-offset", "-1.5")
        self.assertTrue(result["probe"]["admissible"])
        self.assertFalse(result["perturbation_neighborhood"]["probe_neighborhood_admissible"])
        result = self.invoke(rows, "--perturbation-radius", "1.000000000000000000001")
        self.assertEqual(result["status"], "FEASIBLE")
        self.assertEqual(result["offset_support_exact"], base["offset_support_exact"])
        self.assertEqual(result["perturbation_neighborhood"]["center_support_exact"], [])

    def test_grouped_exact_clipping_and_zero_radius(self):
        rows = "a,g,-2,0.5\nb,g,0,3\nc,broken,-3,-1\nd,broken,1,3\n"
        opts = dict(bounds=("0.1", "3"), grouped=True)
        for radius, centers in (("0", [["1/10", "1/2"]]), ("0.2", [["3/10", "3/10"]])):
            result = self.invoke(rows, "--perturbation-radius", radius, **opts)
            self.assertEqual(result["perturbation_neighborhood"]["center_support_exact"], centers)
        empty = self.invoke(rows, "--perturbation-radius", "0", budget="0", **opts)
        self.assertEqual(empty["perturbation_neighborhood"]["center_support_exact"], [])
        self.assertEqual(empty["status"], "EMPTY_REFERENCE_SUPPORT")
        self.assertIn("nonnegative", self.invoke(rows, "--perturbation-radius", "-1", code=2, **opts))

    def test_touching_certificate_intervals_have_no_false_gap(self):
        result = self.invoke("a,-2,0\nb,0,2\n", "--perturbation-radius", "2")
        self.assertEqual(result["perturbation_neighborhood"]["center_support_exact"], [["0", "0"]])
