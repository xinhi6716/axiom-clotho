import copy
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_shared_epoch_route_residuals import audit


def route(ident, residual, **supports):
    return {"route_id": ident, "residual": residual, "mode_feasible": supports}


def plan(*routes, modes=None, bound=None):
    return {
        "coupling": "SHARED_CONSTANT_EPOCH_INDEPENDENT_ROUTE_RESIDUALS",
        "epoch_id": "capture-epoch-1",
        "epoch_bound": bound,
        "modes": ["START"] if modes is None else modes,
        "routes": list(routes),
    }


class AuditSharedEpochRouteResiduals(unittest.TestCase):
    def test_independent_route_calibrations_recover_a_singleton(self):
        p = plan(route("a", ["-1/2", 0], START=[[0, 0]]),
                 route("b", [0, "1/2"], START=[[1, 1]]))
        result = audit(p)
        self.assertEqual(result["status"], "FEASIBLE")
        self.assertEqual(result["modes"]["START"], {
            "epoch_support": [["1/2", "1/2"]],
            "route_effective_offset_marginals": {"a": [["0", "0"]], "b": [["1", "1"]]},
            "witness": {"epoch_offset": "1/2", "route_residuals": {"a": "-1/2", "b": "1/2"}},
        })
        p["routes"][1]["residual"] = [0, "0.49"]
        self.assertEqual(audit(p)["status"], "HOLD_NO_JOINT_MODE")

    def test_calibrated_bound_modes_empty_and_disconnected_unions(self):
        p = plan(
            route("a", [0, 0], START=[[3, 6], [-2, -1], [-1, 0]], END=[[1, 3]]),
            route("b", [0, 0], START=[[4, 5], [-3, -2]], END=[]),
            modes=["START", "END"], bound=[-2, 4])
        result = audit(p)["modes"]
        self.assertEqual(result["START"]["epoch_support"], [["-2", "-2"], ["4", "4"]])
        self.assertEqual(result["END"], {"epoch_support": []})
        p["epoch_bound"] = [1, 3]
        self.assertEqual(audit(p)["status"], "HOLD_NO_JOINT_MODE")

    def test_modes_never_cross_and_marginal_projections_are_conditioned(self):
        p = plan(
            route("a", [-1, 1], START=[[0, 4]], END=[[7, 7]]),
            route("b", [0, 0], START=[[0, 0]], END=[[0, 0]]),
            modes=["START", "END"])
        result = audit(p)["modes"]
        self.assertEqual(result["END"]["epoch_support"], [])
        self.assertEqual(result["START"]["epoch_support"], [["0", "0"]])
        self.assertEqual(result["START"]["route_effective_offset_marginals"]["a"], [["0", "1"]])
        p["routes"].reverse()
        self.assertEqual(audit(p)["modes"], result)

    def test_requires_unique_routes_complete_modes_and_an_independence_declaration(self):
        p = plan(route("same", [0, 1], START=[[0, 0]]),
                 route("same", [0, 1], START=[[1, 1]]), bound=[0, 0])
        with self.assertRaisesRegex(ValueError, "unique valid route"):
            audit(p)
        p["routes"].pop()
        p["routes"][0]["mode_feasible"]["EXTRA"] = []
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            audit(p)
        del p["routes"][0]["mode_feasible"]["EXTRA"]
        p["coupling"] = "CORRELATED"
        with self.assertRaisesRegex(ValueError, "explicit independent"):
            audit(p)

    def test_exact_sample_grid_against_direct_residual_witness_enumeration(self):
        points = [-1, 0, 1]
        support_sets = [set(values) for n in range(4)
                        for values in itertools.combinations(points, n)]
        residuals = [list(bounds) for bounds in itertools.combinations_with_replacement(points, 2)]
        grid = [Fraction(i, 2) for i in range(-5, 6)]
        for a, b, da, db in itertools.product(support_sets, support_sets, residuals, residuals):
            p = plan(route("a", da, START=[[v, v] for v in a]),
                     route("b", db, START=[[v, v] for v in b]))
            entry = audit(p)["modes"]["START"]
            predicted = [tuple(map(Fraction, span)) for span in entry["epoch_support"]]
            for x in grid:
                direct = any(da[0] <= v - x <= da[1] and db[0] <= w - x <= db[1]
                             for v, w in itertools.product(a, b))
                self.assertEqual(direct, any(lo <= x <= hi for lo, hi in predicted))
            if predicted:
                w = entry["witness"]
                shift = Fraction(w["epoch_offset"])
                xa = Fraction(w["route_residuals"]["a"])
                xb = Fraction(w["route_residuals"]["b"])
                self.assertIn(shift + xa, a)
                self.assertIn(shift + xb, b)
                self.assertTrue(da[0] <= xa <= da[1] and db[0] <= xb <= db[1])

    def test_pinned_cli_verifies_the_plan_bytes_and_exit_status(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_shared_epoch_route_residuals.py"
        p = plan(route("a", [0, 0], START=[[1, 1]]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            for candidate, status, code in ((p, "FEASIBLE", 0),
                                            ({**copy.deepcopy(p), "epoch_bound": [2, 2]},
                                             "HOLD_NO_JOINT_MODE", 1)):
                raw = json.dumps(candidate).encode()
                path.write_bytes(raw)
                sha = hashlib.sha256(raw).hexdigest()
                cmd = [sys.executable, str(script), str(path), "--expected-plan-sha256", sha]
                good = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(good.returncode, code, good.stderr)
                self.assertEqual(json.loads(good.stdout)["status"], status)
                path.write_bytes(raw + b" ")
                bad = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(bad.returncode, 2)
                self.assertIn("SHA-256 mismatch", bad.stderr)


if __name__ == "__main__":
    unittest.main()
