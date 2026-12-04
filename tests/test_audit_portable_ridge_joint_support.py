import copy
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_portable_ridge_joint_support import audit, convex_hull, separator
from tools.predict_curve_from_saved_ridge import export
from test_audit_portable_ridge_query_support import data, encode, pin


def inside_simplex(points, q):
    if q in points:
        return True
    for a, b in combinations(points, 2):
        axis = 0 if a[0] != b[0] else 1
        t = Fraction(q[axis] - a[axis], b[axis] - a[axis])
        if 0 <= t <= 1 and all(v + t * (w - v) == x for v, w, x in zip(a, b, q)):
            return True
    for a, b, c in combinations(points, 3):
        x1, y1 = b[0] - a[0], b[1] - a[1]
        x2, y2 = c[0] - a[0], c[1] - a[1]
        det = x1 * y2 - x2 * y1
        if det:
            x, y = q[0] - a[0], q[1] - a[1]
            t, s = Fraction(x*y2-y*x2, det), Fraction(x1*y-y1*x, det)
            if t >= 0 and s >= 0 and t+s <= 1:
                return True
    return False


class JointRidgeTests(unittest.TestCase):
    def run_audit(self, docs, pair=("power", "temperature")):
        return audit(*docs, train_sha256=pin(docs[2]), pair=pair)

    def test_per_coordinate_mask_and_one_point_of_different_status(self):
        artifact, report, train, queries = data()
        queries["rows"] = [
            {"device_id": "half", "x": ["1/2", "1/2"]},
            {"device_id": "sneaky", "x": [0, 2]},
        ]
        r = self.run_audit((artifact, report, train, queries))
        self.assertEqual([x["dimension"] for x in r["coordinates"]], [1, 1, None])
        self.assertEqual([x["observed_devices"] for x in r["coordinates"]], [2, 2, 1])
        self.assertEqual(r["coordinates"][0]["vertices"], [["0", "0"], ["2", "2"]])
        self.assertEqual(r["coordinates"][1]["vertices"], [["2", "2"], ["4", "4"]])
        half, sneaky = r["queries"]
        self.assertEqual(half["coordinates"][0]["status"], "INSIDE_PROJECTED_HULL")
        self.assertFalse(half["coordinates"][1]["inside_projected_marginal_box"])
        self.assertEqual(half["coordinates"][2]["status"], "NO_FITTED_MODEL")
        self.assertTrue(sneaky["coordinates"][0]["inside_projected_marginal_box"])
        self.assertEqual(sneaky["coordinates"][0]["witness"], {
            "normal": ["-2", "2"], "training_max": "0", "query_value": "4", "strict_gap": "4",
        })
        reversed_result = self.run_audit((artifact, report, train, queries), ("temperature", "power"))
        self.assertEqual(reversed_result["queries"][1]["coordinates"][0]["witness"]["normal"], ["2", "-2"])

    def test_all_no_fitted_is_hold(self):
        _, report, train, queries = data()
        report["min_devices"] = 3
        for row in report["models"]:
            row.update(intercept=None, coefficients=None)
        result = self.run_audit((export(report), report, train, queries))
        self.assertTrue(all(row["status"] == "HOLD_NO_FITTED_MODEL" for row in result["queries"]))

    def test_simplex_oracle_exhaustive_small_sets(self):
        universe = tuple(product(range(3), repeat=2))
        for n in range(1, 5):
            for points in combinations(universe, n):
                hull = convex_hull([*points, points[0]])
                for q in product(range(-1, 4), repeat=2):
                    w = separator(hull, q)
                    self.assertEqual(w is None, inside_simplex(points, q), (points, q))
                    if w:
                        (a, b), c = w
                        self.assertEqual(c, max(a*x + b*y for x, y in points))
                        self.assertGreater(a*q[0] + b*q[1], c)

    def test_reuses_frozen_roster_and_pin_checks(self):
        artifact, report, train, queries = data()
        for pair in (("temperature", "Temperature"), ("power", "power"), ("power",)):
            with self.assertRaisesRegex(ValueError, "feature names"):
                self.run_audit((artifact, report, train, queries), pair)
        with self.assertRaisesRegex(ValueError, "bytes"):
            audit(artifact, report, train, queries, pair=("power", "temperature"), train_sha256="0" * 64)
        changed = copy.deepcopy(report)
        changed["models"][0]["observed_devices"] = 3
        with self.assertRaisesRegex(ValueError, "mask"):
            self.run_audit((artifact, changed, train, queries))

    def test_cli_enforces_exact_pins(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            paths, flags = [], []
            for name, obj in zip(("artifact", "report", "train", "queries"), data(), strict=True):
                p = Path(tmp) / name
                p.write_bytes(encode(obj))
                paths.append(str(p))
                flags.extend(["--expected-" + name + "-sha256", pin(obj)])
            cmd = [sys.executable, str(repo / "tools/audit_portable_ridge_joint_support.py"),
                   *paths, *flags, "--features", "power", "temperature"]
            first = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(first.stdout)["queries_sha256"], flags[-1])
            with Path(paths[-1]).open("ab") as f:
                f.write(b"\n")
            second = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(second.returncode, 2)
            self.assertEqual(second.stdout, "")
            self.assertIn("SHA-256 mismatch", second.stderr)


if __name__ == "__main__":
    unittest.main()
