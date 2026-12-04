from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools.evaluate_curve_population_contrast import evaluate
from tools.evaluate_masked_curve_integral import evaluate as curve_score

TOOL = Path(__file__).resolve().parents[1] / "tools" / "evaluate_curve_population_contrast.py"


def report(a, b, mask=False):
    return curve_score({"min_common_fraction": 1, "branches": {"up": {
        "direction": "INCREASING", "max_gap_v": 1, "observed": [[0, 0], [1, 0]],
        "candidate": [[0, a], [1, None if mask else a]], "baseline": [[0, b], [1, b]]}}})


def fixture():
    plan = {"primary": "EQUAL_DEVICE", "min_common_fraction": 1, "branches": ["up"],
            "devices": {**{f"A{i}": "A" for i in range(10)}, "B1": "B"}}
    receipt = {"devices": {**{f"A{i}": report(1, 2) for i in range(10)}, "B1": report(4, 1)}}
    return plan, receipt


class Population(TestCase):
    def test_real_score_contract_reverses_by_weighting(self):
        p, r = fixture()
        z = evaluate(p, r)
        key = "candidate_minus_baseline_mae_a"
        self.assertEqual(z["primary_contrast"][key], "-7/11")
        self.assertEqual(z["contrasts"]["EQUAL_WAFER"][key], "1")
        self.assertTrue(z["opposite_sign"])
        self.assertEqual(z["wafers"]["A"]["planned_devices"], 10)
        self.assertEqual(z["paired_device_count"], 11)
        p["primary"] = "EQUAL_WAFER"
        self.assertEqual(evaluate(p, r)["primary_contrast"][key], "1")

    def test_missing_extra_or_explicit_hold_never_scores_partial_cohort(self):
        for kind in ("missing", "extra", "held"):
            p, r = fixture()
            if kind == "missing":
                r["devices"].pop("B1")
            elif kind == "extra":
                r["devices"]["C"] = report(1, 1)
            else:
                r["devices"]["B1"] = report(1, 1, mask=True)
            z = evaluate(p, r)
            self.assertEqual(z["status"], "HOLD")
            self.assertIsNone(z["contrasts"])
            self.assertTrue(all(w["contrast"] is None for w in z["wafers"].values()))

    def test_frozen_coverage_branch_roster_and_score_arithmetic(self):
        p, r = fixture()
        for kind in ("floor", "branch", "integral", "macro", "fraction", "domain"):
            bad = deepcopy(r)
            dev = bad["devices"]["B1"]
            b = dev["branches"]["up"]
            if kind == "floor":
                dev["min_common_fraction"] = "1/2"
            elif kind == "branch":
                dev["branches"]["down"] = b
            elif kind == "integral":
                b["candidate_integral_a_v"] = "13"
            elif kind == "macro":
                dev["macro_candidate_minus_baseline_mae_a"] = "-3"
            elif kind == "fraction":
                b["common_fraction"] = "2"
            else:
                b["candidate_domain_v"] = "1/2"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                evaluate(p, bad)

    def test_exact_weighting_oracle_with_unequal_population(self):
        p = {"primary": "EQUAL_WAFER", "min_common_fraction": 1, "branches": ["up"],
             "devices": {"d1": "w1", "d2": "w1", "d3": "w2"}}
        for i, j, k in product(range(-2, 3), repeat=3):
            r = {"devices": {d: report(2 + v, 2) for d, v in zip(p["devices"], (i, j, k))}}
            out = evaluate(p, r)["contrasts"]
            self.assertEqual(out["EQUAL_DEVICE"]["candidate_minus_baseline_mae_a"], str(Fraction(i+j+k, 3)))
            self.assertEqual(out["EQUAL_WAFER"]["candidate_minus_baseline_mae_a"], str(Fraction(i+j+2*k, 4)))

    def test_unknown_ancestry_does_not_become_singleton_wafer(self):
        p, r = fixture()
        p["devices"]["B1"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "canonical"):
            evaluate(p, r)

    def test_cli_pins_both_receipts(self):
        p, r = fixture()
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp, name) for name in ("plan", "receipt")]
            for path, data in zip(paths, (p, r), strict=True):
                path.write_text(json.dumps(data))
            digests = [sha256(path.read_bytes()).hexdigest() for path in paths]
            cmd = [sys.executable, str(TOOL), *map(str, paths), "--expected-plan-sha256", digests[0],
                   "--expected-receipt-sha256", digests[1]]
            out = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(out.stdout)["status"], "PASS")
            paths[1].write_bytes(paths[1].read_bytes() + b" ")
            out = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(out.returncode, 2)
            self.assertIn("SHA-256", json.loads(out.stdout)["reason"])
