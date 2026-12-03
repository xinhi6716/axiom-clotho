from fractions import Fraction as F
from itertools import combinations, product
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from tools.audit_joint_response_rank import audit, solve_boxes


def receipt(rows):
    ids = [f"response_{i}" for i in range(len(rows))]
    axes = []
    for axis in range(2):
        features = {}
        for key, row in zip(ids, rows):
            lo, hi = map(F, row[axis])
            middle, radius = (lo + hi) / 2, (hi - lo) / 2
            features[key] = dict(plus=str(middle), minus=str(-middle),
                                 error_plus=str(radius), error_minus=str(radius),
                                 third_derivative_bound="0")
        axes.append([dict(h="1", features=features)])
    return dict(feature_ids=ids, axes=axes)


def oracle(rows):
    corners = [list(product(x, y)) for x, y in rows]
    if all(x[0] <= 0 <= x[1] for x, _ in rows):
        return True
    cuts = sorted({F(0)} | {y / x for row in corners for x, y in row if x})
    candidates = cuts + [cuts[0] - 1, cuts[-1] + 1]
    candidates.extend((a + b) / 2 for a, b in zip(cuts, cuts[1:]))
    return any(all(min(vals := [y - k*x for x, y in row]) <= 0 <= max(vals)
                   for row in corners) for k in candidates)


class JointRankTests(unittest.TestCase):
    def test_pairwise_unresolved_joint_excluded(self):
        out = audit(receipt([((2, 2), (-1, 1)), ((-1, 4), (1, 1)), ((-2, -2), (0, 2))]))
        self.assertEqual(out["minor_screen_decision"],
                         "UNRESOLVED_ALL_MINORS_ADMIT_ZERO_INDIVIDUALLY")
        self.assertEqual(out["decision"], "EXCLUDED_RANK_AT_MOST_ONE_IN_DECLARED_BOX")
        self.assertIsNone(out["witness"])

    def test_axis_zero_and_negative_witnesses(self):
        for row, kind, slope in [
            (((0, 0), (1, 3)), "vertical", None),
            (((1, 2), (0, 0)), "finite_slope", "0"),
            (((-1, 1), (-1, 2)), "zero_matrix", None),
            (((1, 1), (-2, -2)), "finite_slope", "-2"),
        ]:
            with self.subTest(row=row):
                out = audit(receipt([row]*3))
                self.assertEqual(out["witness"]["kind"], kind)
                self.assertEqual(out["witness"]["slope"], slope)

    def test_inconsistent_ladder_withholds(self):
        raw = receipt([((1, 1), (0, 0))]*3)
        features = dict(raw["axes"][0][0]["features"])
        features["response_0"] = dict(features["response_0"], plus="4", minus="-4")
        raw["axes"][0].append(dict(h="2", features=features))
        out = audit(raw)
        self.assertEqual(out["decision"], "HOLD_INCONSISTENT_ENTRY_BOUNDS")
        self.assertIsNone(out["direction_branches"])
        self.assertIsNone(out["witness"])

    def test_seeded_boxes_against_projective_cells(self):
        rng = random.Random(7281)
        for _ in range(800):
            rows = [tuple(tuple(sorted(F(rng.randint(-9, 9), 3)
                                        for _ in range(2))) for _ in range(2))
                    for _ in range(rng.randint(3, 9))]
            _, witness = solve_boxes(rows)
            self.assertEqual(witness is not None, oracle(rows))
            if witness is not None:
                pts = witness[2]
                for ((a, b), (c, d)), (x, y) in zip(rows, pts):
                    self.assertTrue(a <= x <= b and c <= y <= d)
                self.assertTrue(all(x*v == y*u for (x, y), (u, v) in combinations(pts, 2)))

    def test_cli_compatibility_and_malformed(self):
        script = Path(__file__).resolve().parents[1] / "tools" / "audit_joint_response_rank.py"
        for data, code in [(json.dumps(receipt([((0, 0), (1, 2))]*3)), 0),
                           ('{"axes":[],"axes":[]}', 2)]:
            out = subprocess.run([sys.executable, str(script)], input=data, text=True,
                                 capture_output=True, check=False)
            self.assertEqual(out.returncode, code, out.stderr)
            if code == 0:
                self.assertEqual(json.loads(out.stdout)["witness"]["kind"], "vertical")


if __name__ == "__main__":
    unittest.main()
