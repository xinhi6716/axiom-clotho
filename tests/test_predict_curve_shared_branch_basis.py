from fractions import Fraction
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.evaluate_masked_curve_integral import evaluate
from tools.predict_curve_shared_branch_basis import fit, predict, project

TOOL = Path(__file__).resolve().parents[1] / "tools/predict_curve_shared_branch_basis.py"


def plan(voltages=(0, 1, 2, 3), scale=1):
    return {"features": [{"name": "process", "scale": scale}],
            "grid": [{"branch": "up", "voltage": v} for v in voltages]}


def train(*spec):
    return {"rows": [{"device_id": name, "x": [x], "y": y} for name, x, y in spec]}


def query(x=1, name="Q"):
    return {"rows": [{"device_id": name, "x": [x]}]}


class SharedBasis(unittest.TestCase):
    def test_sparse_bilinear_and_held_reversal(self):
        p = plan()
        t = train(("A", 0, [0, 1, None, 3]), ("B", 2, [2, None, 8, 11]))
        out = predict(p, t, query())
        self.assertEqual(out["models"][0]["coefficients"], ["0", "1", "1", "1"])
        self.assertEqual(out["models"][0]["observed_pairs"], 6)
        basis = out["curves"][0]["curve"]
        self.assertEqual(basis, ["1", "3", "5", "7"])
        fallback = ["1", "1", "8", "7"]
        for observed, expected in [(basis, ("0", "19/15")), (fallback, ("19/15", "0"))]:
            inputs = {"direction": "INCREASING", "max_gap_v": 1,
                      **{k: [list(pair) for pair in enumerate(z)] for k, z in
                         (("observed", observed), ("candidate", basis), ("baseline", fallback))}}
            score = evaluate({"min_common_fraction": 1, "branches": {"up": inputs}})
            self.assertEqual((score["macro_equal_branch_candidate_mae_a"],
                              score["macro_equal_branch_baseline_mae_a"]), expected)

    def test_nonrectangular_design_hull_and_boundary(self):
        p = plan((0, 1, 2))
        t = train(("A", 0, [0, 1, None]), ("B", 2, [None, 5, 8]))
        out = predict(p, t, query())["curves"][0]
        self.assertEqual(out["curve"], [None, "3", None])
        self.assertEqual(out["status_by_coordinate"], ["OUTSIDE_OBSERVED_DESIGN_HULL", "PREDICTED",
                                                        "OUTSIDE_OBSERVED_DESIGN_HULL"])
        self.assertEqual(predict(p, t, query(0))["curves"][0]["curve"], ["0", "1", None])
        self.assertEqual(predict(p, t, query(3))["curves"][0]["curve"], [None] * 3)

    def test_density_changes_do_not_upweight_device(self):
        # Two x=0 devices with different counts but symmetric voltage supports
        # and distinct constants: the branch fit must average equally by device.
        p = plan()
        t = train(("A", 0, [0, None, None, 0]), ("B", 0, [2, 2, 2, 2]),
                  ("C", 2, [4, 4, 4, 4]))
        out = predict(p, t, query())
        self.assertEqual(out["models"][0]["coefficients"], ["1", "3/2", "0", "0"])
        self.assertEqual(out["curves"][0]["curve"], ["5/2"] * 4)

    def test_rank_deficient_branch_does_not_collapse_other_branch(self):
        p = plan((0, 1))
        p["grid"] += [{"branch": "down", "voltage": v} for v in (1, 0)]
        t = train(("A", 0, [0, 1, 3, 0]), ("B", 2, [2, 5, None, None]))
        out = predict(p, t, query())
        self.assertEqual(out["curves"][0]["curve"], ["1", "3", None, None])
        self.assertEqual([r["state"] for r in out["models"]], ["FIT", "RANK_DEFICIENT"])

    def test_bounded_exact_reconstruction(self):
        p = plan(("0", "1/3", "2/3", "1"), "2")
        v = [Fraction(0), Fraction("1/3"), Fraction("2/3"), Fraction(1)]
        for mask_pair in itertools.product(tuple(itertools.combinations(range(4), 2)), repeat=2):
            a = [str(1+2*v[i]) if i in mask_pair[0] else None for i in range(4)]
            b = [str(4+6*v[i]) if i in mask_pair[1] else None for i in range(4)]
            t = train(("A", 0, a), ("B", 2, b))
            out = predict(p, t, query())
            self.assertEqual(out["models"][0]["coefficients"], ["1", "3", "2", "4"])
            lo = (v[mask_pair[0][0]] + v[mask_pair[1][0]]) / 2
            hi = (v[mask_pair[0][1]] + v[mask_pair[1][1]]) / 2
            self.assertEqual(out["curves"][0]["curve"],
                             [str(Fraction("5/2")+4*q) if lo <= q <= hi else None for q in v])

    def test_fitted_projection_has_no_response_rows(self):
        p = plan((0, 1))
        t = train(("A", 0, [0, 1]), ("B", 2, [2, 5]))
        artifact = fit(p, t)
        t["rows"][0]["y"] = [180, 200]
        self.assertEqual(project(artifact, query())[0]["curve"], ["1", "3"])
        bad = query()
        bad["rows"][0]["y"] = [1, 3]
        with self.assertRaisesRegex(ValueError, "fields"):
            project(artifact, bad)
        with self.assertRaisesRegex(ValueError, "overlap"):
            project(artifact, query(name="A"))
        p["grid"] += p["grid"][:1]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            fit(p, t)

    def test_pinned_cli(self):
        args = [sys.executable, str(TOOL)]
        pins = []
        with TemporaryDirectory() as loc:
            for k, doc in zip(("plan", "train", "queries"),
                              (plan((0, 1)), train(("A", 0, [0, 1]), ("B", 2, [2, 5])), query())):
                path = Path(loc, k)
                data = json.dumps(doc).encode()
                path.write_bytes(data)
                args.append(str(path))
                pins.extend((f"--expected-{k}-sha256", sha256(data).hexdigest()))
            result = subprocess.run(args + pins, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(result.stdout)["curves"][0]["curve"], ["1", "3"])
            Path(loc, "queries").write_text("{}")
            wrong = subprocess.run(args + pins, capture_output=True, text=True)
            self.assertEqual(wrong.returncode, 2)
            self.assertIn("SHA-256 mismatch", wrong.stderr)
