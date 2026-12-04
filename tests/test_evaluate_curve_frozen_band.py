import copy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.evaluate_curve_frozen_band import evaluate


def example(devices=("a", "b", "c", "d")):
    support = [["forward", "-1/2"], ["reverse", "1.5"]]
    return {
        "devices": list(devices), "support": support,
        "rows": [[d, b, v, "-1/3", "2/3"] for d, (b, v) in product(devices, support)],
    }


class FrozenBandTest(unittest.TestCase):
    def test_partial_miss_keeps_denominator_and_cannot_cover(self):
        result = evaluate(example(), {"rows": [
            ["a", "forward", "-0.5", "-1/3"], ["a", "reverse", "3/2", "2/3"],
            ["b", "forward", "-1/2", "7/10"], ["b", "reverse", "3/2", 0],
            ["c", "forward", "-1/2", "-1/2"], ["c", "reverse", "1.5", None],
            ["d", "forward", "-1/2", 0],
        ]})
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["complete_case_coverage"], "1/2")
        self.assertEqual(result["all_enrolled_coverage_bounds"], {"lower": "1/4", "upper": "1/2"})
        self.assertEqual(list(result["counts"].values()), [1, 1, 1, 1])
        self.assertEqual(result["devices"][2]["outside_points"], 1)
        self.assertEqual(result["devices"][2]["missing_points"], 1)

    def test_all_missing_and_all_observed(self):
        frozen = example(("a",))
        result = evaluate(frozen, {"rows": [["a", "forward", "-1/2", None]]})
        self.assertIsNone(result["complete_case_coverage"])
        self.assertEqual(result["all_enrolled_coverage_bounds"], {"lower": "0", "upper": "1"})
        full = {"rows": [["a", b, v, 0] for b, v in frozen["support"]]}
        self.assertEqual(evaluate(frozen, full)["status"], "PASS")
        # PASS means measurements were complete, not that the band achieved nominal coverage.
        full["rows"][0][-1] = 1
        result = evaluate(frozen, full)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["all_enrolled_coverage_bounds"], {"lower": "0", "upper": "0"})

    def test_reject_unfrozen_duplicate_and_malformed_measurements(self):
        frozen = example(("a",))
        for rows in (
            [["other", "forward", "-1/2", 0]],
            [["a", "forward", "-1/3", 0]],
            [["a", "forward", "-1/2", None], ["a", "forward", "-0.5", 0]],
            [["a", "forward", "-1/2", 0.0]],
            [["a", "forward", "-1/2", False]],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate(frozen, {"rows": rows})

    def test_reject_incomplete_or_ambiguous_freeze(self):
        for change in (
            lambda x: x["devices"].append("a"),
            lambda x: x["support"].append(["forward", "-0.5"]),
            lambda x: x["rows"].pop(),
            lambda x: x["rows"][0].__setitem__(3, "3/4"),
            lambda x: x["rows"][1].__setitem__(1, "forward"),
        ):
            frozen = copy.deepcopy(example(("a",)))
            change(frozen)
            with self.assertRaises(ValueError):
                evaluate(frozen, {"rows": []})

    def test_cli_rejects_changed_bytes_under_same_freeze_digest(self):
        cli = Path(__file__).resolve().parents[1] / "tools" / "evaluate_curve_frozen_band.py"
        with tempfile.TemporaryDirectory() as temp:
            frozen = Path(temp) / "frozen.json"
            measured = Path(temp) / "measured.json"
            frozen.write_text(json.dumps(example(("a",))))
            measured.write_text('{"rows":[["a","forward","-1/2",0],["a","reverse","3/2",0]]}')
            cmd = [sys.executable, str(cli), str(frozen), str(measured),
                   "--expected-frozen-sha256", sha256(frozen.read_bytes()).hexdigest(),
                   "--expected-measured-sha256", sha256(measured.read_bytes()).hexdigest()]
            valid = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(valid.stdout)["status"], "PASS")
            frozen.write_text(frozen.read_text() + "\n")
            changed = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(changed.returncode, 2)
            self.assertIn("SHA-256 mismatch", json.loads(changed.stdout)["reason"])


if __name__ == "__main__":
    unittest.main()
