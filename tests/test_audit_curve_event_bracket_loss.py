from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_curve_event_bracket_loss import audit

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_curve_event_bracket_loss.py"


def rows(fixture):
    d, e = {}, {}
    for i, (a, b, bands) in enumerate(fixture):
        key = str(i)
        d[key] = {"prediction_a_v": str(a), "prediction_b_v": str(b)}
        e[key] = {"status": bands if isinstance(bands, str) else "BOUNDED",
                  "bands_v": [] if isinstance(bands, str) else
                  [[str(x), str(y)] for x, y in bands]}
    return d, e


def seal(chips):
    raw = json.dumps({"chips": chips}).encode()
    return raw, sha256(raw).hexdigest()


def run(d, e):
    x, a = seal(d)
    y, b = seal(e)
    return audit(x, y, expected_design_sha256=a, expected_evidence_sha256=b)


class EventBracketLoss(unittest.TestCase):
    def test_common_truth_rules_out_independent_loss_subtraction(self):
        out = run(*rows([(0, 1, [(2, 3)]), (0, 2, [(3, 4)])]))
        self.assertEqual(out["b_minus_a_equal_chip_margin_extrema_v"], ["-3/2", "-3/2"])
        self.assertEqual(out["robust_ordering"], "B_STRICTLY_LOWER_ERROR")

    def test_disconnected_margin_and_attained_witness(self):
        out = run(*rows([(0, 2, [(-4, 0), (2, 4)])]))
        r = out["chips"][0]
        self.assertEqual(r["b_minus_a_attained_margin_bands_v"], [["-2", "-2"], ["2", "2"]])
        self.assertEqual((r["minimum_witness_true_v"], r["maximum_witness_true_v"]),
                         ("2", "-4"))
        self.assertEqual(out["robust_ordering"], "NO_STRICT_UNIFORM_ORDER")

    def test_missing_unbounded_and_frozen_roster(self):
        d, e = rows([(0, 1, [(2, 3)]), (1, 2, "MISSING"), (3, 4, "UNBOUNDED")])
        out = run(d, e)
        self.assertEqual(out["withheld_chips"], ["1", "2"])
        self.assertIsNone(out["b_minus_a_equal_chip_margin_extrema_v"])
        del e["1"]
        with self.assertRaises(ValueError):
            run(d, e)

    def test_exact_cartesian_and_per_chip_oracle(self):
        rng = random.Random(481)
        for _ in range(500):
            fixture = []
            point_sets = []
            for _chip in range(3):
                a, b = rng.choices(range(-4, 8), k=2)
                u, v = sorted(rng.choices(range(-4, 0), k=2))
                r, s = sorted(rng.choices(range(1, 8), k=2))
                fixture.append((a, b, [(u, v), (r, s)]))
                # Integer knots and segment slopes in {-2, 0, 2} ensure
                # every attainable integer margin has a half-grid preimage.
                point_sets.append({abs(b-Q(t, 2))-abs(a-Q(t, 2))
                                   for l, h in [(u, v), (r, s)]
                                   for t in range(2*l, 2*h+1)})
            result = run(*rows(fixture))
            for row, (a, b, bounds), seen in zip(result["chips"], fixture, point_sets):
                bands = [tuple(map(Q, interval))
                         for interval in row["b_minus_a_attained_margin_bands_v"]]
                self.assertEqual({t for t in range(-15, 16)
                                  if any(x <= t <= y for x, y in bands)}, seen)
                for label, expected in (("minimum", min(seen)), ("maximum", max(seen))):
                    w = Q(row[label+"_witness_true_v"])
                    self.assertTrue(any(lo <= w <= hi for lo, hi in bounds))
                    self.assertEqual(abs(b-w)-abs(a-w), expected)
            combinations = [Q(sum(choices), 3) for choices in product(*point_sets)]
            self.assertEqual(tuple(map(Q, result["b_minus_a_equal_chip_margin_extrema_v"])),
                             (min(combinations), max(combinations)))

    def test_cli_pins_release_and_hold(self):
        with TemporaryDirectory() as path:
            d, e = rows([("0.01", "0.5", "MISSING")])
            a, pa = seal(d)
            b, pb = seal(e)
            x, y = Path(path)/"design", Path(path)/"evidence"
            x.write_bytes(a)
            y.write_bytes(b)
            args = [sys.executable, str(FILE), str(x), str(y),
                    "--expected-design-sha256", pa, "--expected-evidence-sha256", pb]
            p = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertEqual(json.loads(p.stdout)["status"], "HOLD")
            e["0"] = {"status": "BOUNDED", "bands_v": [["0.2", "0.25"]]}
            b, pb = seal(e)
            y.write_bytes(b)
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)
            p = subprocess.run([*args[:-1], pb], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(p.stdout)["b_minus_a_equal_chip_margin_extrema_v"],
                             ["1/100", "11/100"])


if __name__ == "__main__":
    unittest.main()
