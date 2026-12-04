import itertools
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.evaluate_masked_curve_integral import evaluate

TOOL = Path(__file__).resolve().parents[1] / "tools" / "evaluate_masked_curve_integral.py"


def branch(obs=None, cand=None, base=None, direction="INCREASING", cap=3):
    return {"direction": direction, "max_gap_v": cap,
            "observed": obs if obs is not None else [[0, 0], [1, 0]],
            "candidate": cand if cand is not None else [[0, 1], [1, -1]],
            "baseline": base if base is not None else [[0, 1], [1, 1]]}


def payload(b, floor="1"):
    return {"min_common_fraction": floor, "branches": {"forward": b}}


class CurveIntegral(unittest.TestCase):
    def test_absolute_crossing_is_not_endpoint_trapezoid(self):
        r = evaluate(payload(branch()))
        self.assertEqual(r["macro_equal_branch_candidate_mae_a"], "1/2")
        self.assertEqual(r["macro_candidate_minus_baseline_mae_a"], "-1/2")

    def test_irregular_different_grids_partition_overlap_exactly(self):
        b = branch([[0, 0], [3, 0], [4, 0]], [[1, 0], [2, 2], [4, 6]],
                   [[0, 1], [2, 1], [3, 1], [5, 1]])
        r = evaluate(payload(b, "0.75"))["branches"]["forward"]
        self.assertEqual((r["observed_domain_v"], r["common_domain_v"], r["common_fraction"]),
                         ("4", "3", "3/4"))
        self.assertEqual((r["candidate_integral_a_v"], r["candidate_mae_a_on_common"],
                          r["baseline_mae_a_on_common"]), ("9", "3", "1"))

    def test_missing_nodes_suppress_adjacent_segments_and_cap_gap(self):
        pts = [[0, 0], [1, 0], [2, None], [3, 0], [4, 0], [10, 0]]
        b = branch([[v, 0] for v, _ in pts], pts, [[v, 0] for v, _ in pts], cap=2)
        r = evaluate(payload(b, "0.5"))["branches"]["forward"]
        self.assertEqual((r["observed_domain_v"], r["candidate_domain_v"], r["common_domain_v"]),
                         ("4", "2", "2"))
        self.assertEqual(r["candidate_mae_a_on_common"], "0")

    def test_masked_observation_and_no_common_never_make_zero_score(self):
        p = payload(branch([[0, None], [1, 0]]))
        r = evaluate(p)
        self.assertEqual(r["branches"]["forward"]["reason"], "NO_OBSERVED_SEGMENT")
        self.assertIsNone(r["macro_equal_branch_candidate_mae_a"])
        p["branches"]["forward"] = branch(cand=[[1, 1], [2, 1]])
        r = evaluate(p)["branches"]["forward"]
        self.assertEqual(r["common_domain_v"], "0")
        self.assertIsNone(r["candidate_integral_a_v"])

    def test_reverse_is_distinct_branch_and_macro_equally_weights_branches(self):
        p = payload(branch())
        p["branches"]["return"] = branch([[3, 0], [0, 0]], [[3, 3], [0, 3]],
                                          [[3, 0], [0, 0]], direction="DECREASING")
        r = evaluate(p)
        self.assertEqual(r["macro_equal_branch_candidate_mae_a"], "7/4")
        self.assertEqual(r["macro_equal_branch_baseline_mae_a"], "1/2")
        p["branches"]["return"]["baseline"][0][1] = None
        self.assertIsNone(evaluate(p)["macro_candidate_minus_baseline_mae_a"])

    def test_bad_curves_do_not_silently_sort_fill_or_coerce(self):
        for bad in ([[1, 0], [0, 0]], [[0, 0], [0, 1]], [[0, 0], [1, True]],
                    [[0, 0], [1, "0.5", True]], [[0, 0], [1, 0.5]], [[0, 0], [None, 0]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate(payload(branch(cand=bad)))
        for direction, cap, minimum in [("SIDEWAYS", 1, 1), ("INCREASING", 0, 1),
                                         ("INCREASING", 1, 0), ("INCREASING", 1, True)]:
            with self.assertRaises(ValueError):
                evaluate(payload(branch(direction=direction, cap=cap), minimum))

    def test_exact_piecewise_integral_matches_independent_midpoint_sum(self):
        # For integer endpoint heights and widths, split numerically at the
        # analytically known root then use the exactly affine midpoint rule.
        for u, v, width in itertools.product(range(-5, 6), range(-5, 6), (1, 2, 7)):
            cuts = [Fraction(0), Fraction(width)]
            if u * v < 0:
                cuts.insert(1, Fraction(-u * width, v - u))
            oracle = sum((r - l) * abs(u + Fraction(v-u, width)*(l+r)/2)
                         for l, r in zip(cuts, cuts[1:]))
            b = branch([[0, 0], [width, 0]], [[0, u], [width, v]],
                       [[0, 0], [width, 0]], cap=width)
            self.assertEqual(evaluate(payload(b))["branches"]["forward"]["candidate_integral_a_v"],
                             str(oracle))

    def test_cli_and_duplicate_keys(self):
        with TemporaryDirectory() as directory:
            path = Path(directory, "curve.json")
            path.write_text(json.dumps(payload(branch())))
            result = subprocess.run([sys.executable, str(TOOL), str(path)], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            path.write_text('{"branches":{},"branches":{},"min_common_fraction":1}')
            result = subprocess.run([sys.executable, str(TOOL), str(path)], capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(json.loads(result.stdout)["status"], "HOLD")

class MaskedCurveWorkflow(unittest.TestCase):
    def test_grid_baselines_crossing_and_score_without_rounding(self):
        from tools.prepare_branch_curve_grid import prepare
        from tools.predict_curve_local_support import predict as local_predict
        from tools.predict_curve_masked_ridge import predict as ridge_predict
        from tools.predict_iv_crossing_bracket import decode

        grid = ["0", "1", "3"]
        grid_plan = {"branches": [{"branch": "forward", "direction": "UP",
                                   "voltage_v": grid, "max_gap_v": "3"}]}

        def aligned(start):
            trace = {"branches": {"forward": {"voltage_v": ["0", "3"],
                                              "current_a": [str(start), str(start + 1)]}}}
            result = prepare(grid_plan, trace)["branches"][0]
            self.assertEqual(result["evidence"][1]["status"], "INTERPOLATED")
            return result["current_a_exact"]

        training = {"rows": [{"device_id": "A", "x": [0], "y": aligned(0)},
                             {"device_id": "B", "x": [2], "y": aligned(2)}]}
        query = {"rows": [{"device_id": "D", "x": [1]}]}
        features = {"features": [{"name": "process", "scale": 1}],
                    "grid": [{"branch": "forward", "voltage": v} for v in grid]}
        ridge = ridge_predict({**features, "alpha": 1, "min_devices": 2}, training, query)
        near = local_predict({**features, "radius": 1, "k": 2}, training, query)
        candidate = ridge["curves"][0]["curve"]
        baseline = [p["prediction_exact"] for p in near["predictions"][0]["curve"]]
        reference = aligned(1)
        self.assertEqual(candidate, ["1", "4/3", "2"])
        self.assertEqual(baseline, reference)
        crossing = decode({"threshold": "3/2", "trigger": "at_or_above", "branches": [
            {"branch": "forward", "voltage": grid, "current": candidate}]})
        self.assertEqual(crossing["branches"][0]["interpolated_voltage_point"], "3/2")

        def score(a):
            rows = lambda curve: [list(pair) for pair in zip(grid, curve, strict=True)]
            return evaluate(payload(branch(rows(reference), rows(a), rows(baseline))))
        self.assertEqual(score(candidate)["macro_equal_branch_candidate_mae_a"], "0")
        self.assertEqual(score(["1", None, "2"])["branches"]["forward"]["common_domain_v"], "0")
