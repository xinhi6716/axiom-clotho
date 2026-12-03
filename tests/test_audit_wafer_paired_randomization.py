from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_wafer_paired_randomization import ASSIGNMENT, audit


SCRIPT = Path(__file__).resolve().parents[1] / "tools/audit_wafer_paired_randomization.py"


def fixture(deltas, chips=1):
    design = {"assignment": ASSIGNMENT, "alpha": "0.05", "pairs": {}}
    outcomes = {}
    for i, delta in enumerate(deltas):
        these = design["pairs"][f"P{i}"] = {}
        for side, score in (("candidate", delta), ("baseline", 0)):
            wafer = f"W{i}.{side}"
            roster = {f"{wafer}.C{k}": [f"{wafer}.C{k}.R0"] for k in range(chips)}
            these[side] = {"wafer_id": wafer, "chips": roster}
            outcomes.update({r[0]: score for r in roster.values()})
    return design, outcomes


def run(design, outcomes):
    raw = json.dumps(design).encode()
    return audit(raw, json.dumps(outcomes).encode(), expected_design_sha256=sha256(raw).hexdigest())


class RandomizedWaferPairs(unittest.TestCase):
    def test_cluster_counterexample(self):
        result = run(*fixture([1]*4, chips=4))
        self.assertEqual(Fraction(1, 65536), Fraction(1, 2**16))  # naive independent chip signs
        self.assertEqual(result["p_value"], "1/16")
        self.assertEqual(result["minimum_p_given_absolute_differences"], "1/16")
        self.assertEqual(result["decision"], "DO_NOT_REJECT_SHARP_NULL")

    def test_single_wafer_equal_chip_not_equal_repeat(self):
        design, outcomes = fixture([0], chips=2)
        chosen = design["pairs"]["P0"]["candidate"]["chips"]
        keys = sorted(chosen)
        chosen[keys[0]] += ["extra1", "extra2", "extra3"]
        outcomes.update(dict.fromkeys(chosen[keys[0]], 8))
        result = run(design, outcomes)
        self.assertEqual(result["observed_sum"], "4")
        self.assertNotEqual(result["observed_sum"], "32/5")

    def test_inclusive_ties_and_zero_pairs(self):
        result = run(*fixture([2, -1, 0]))
        self.assertEqual(result["assignment_count"], 8)
        self.assertEqual(result["tail_assignment_count_including_ties"], 4)
        self.assertEqual(result["p_value"], "1/2")
        self.assertEqual(result["minimum_p_given_absolute_differences"], "1/4")
        self.assertEqual(run(*fixture([0, 0]))["p_value"], "1")

    def test_independent_signed_enum(self):
        rng = random.Random(46)
        for _ in range(550):
            deltas = [rng.randrange(-4, 5) for _ in range(rng.randrange(1, 10))]
            observed = sum(deltas)
            tail = sum(sum(d for d, on in zip(deltas, assignment) if on)
                       >= Fraction(observed, 1)
                       for assignment in product((0, 1), repeat=len(deltas)))
            # T = 2*selected_sum − observed. T>=observed iff selected>=observed.
            result = run(*fixture(deltas))
            self.assertEqual(Fraction(result["p_value"]), Fraction(tail, 2**len(deltas)))

    def test_assumptions_missing_roster_or_reuse_rejected(self):
        design, outcomes = fixture([1, 1])
        design["pairs"]["P1"]["candidate"]["wafer_id"] = design["pairs"]["P0"]["baseline"]["wafer_id"]
        with self.assertRaisesRegex(ValueError, "repeated physical wafer"):
            run(design, outcomes)
        design, outcomes = fixture([1])
        design["assignment"] = "OBSERVATIONAL"
        with self.assertRaisesRegex(ValueError, "verified externally"):
            run(design, outcomes)
        design, outcomes = fixture([1])
        outcomes.popitem()
        with self.assertRaisesRegex(ValueError, "planned repeat roster"):
            run(design, outcomes)

    def test_actual_cli_design_pin_and_outcomes(self):
        design, outcomes = fixture([1]*5)
        with tempfile.TemporaryDirectory() as directory:
            d, o = Path(directory)/"design.json", Path(directory)/"outcomes.json"
            raw = json.dumps(design).encode()
            d.write_bytes(raw)
            o.write_text(json.dumps(outcomes))
            args = [sys.executable, SCRIPT, d, o, "--expected-design-sha256"]
            done = subprocess.run([*args, sha256(raw).hexdigest()], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads(done.stdout)["decision"], "REJECT_SHARP_NULL")
            bad = subprocess.run([*args, "0"*64], capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("SHA-256", bad.stderr)


if __name__ == "__main__":
    unittest.main()
