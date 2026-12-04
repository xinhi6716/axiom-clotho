from fractions import Fraction
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_curve_acquisition_aperture_grid import audit


class AcquisitionApertureGrid(unittest.TestCase):
    def setUp(self):
        self.grid = {"SET": [0, 1, 2]}
        self.plan = {"branches": self.grid, "rows": {"one": "SET"}}

    def one(self, lo, hi):
        return audit(self.plan, {"rows": [["one", lo, hi]]})["rows"]["one"]

    def test_frozen_boundaries_and_closed_interval(self):
        for lo, hi, cells, status in (
            (0, 0, [0], "CERTIFIED"),
            (1, 1, [1], "CERTIFIED"),
            (2, 2, [1], "CERTIFIED"),
            (0, 1, [0, 1], "AMBIGUOUS"),
            ("0.99", "1.01", [0, 1], "AMBIGUOUS"),
            (1, 2, [1], "CERTIFIED"),
            (-1, 0, [0], "AMBIGUOUS"),
            (2, 3, [1], "AMBIGUOUS"),
            (3, 4, [], "OUTSIDE"),
            (-2, -1, [], "OUTSIDE"),
        ):
            with self.subTest(lo=lo, hi=hi):
                r = self.one(lo, hi)
                self.assertEqual((r["possible_cells"], r["status"]), (cells, status))

    def test_retains_roster_and_counts_no_reuse(self):
        p = {"branches": {"SET": [0, 1, 2], "RESET": [-2, -1, 0]},
             "rows": {"a": "SET", "b": "SET", "c": "SET", "d": "RESET",
                      "e": "RESET", "f": "RESET"}}
        out = audit(p, {"rows": [["a", "1/2", "1/2"], ["b", 0, 2],
                                 ["c", None, None], ["d", -1, 0], ["f", 1, 3]]})
        self.assertEqual(out["planned_rows"], 6)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(out["counts"], {"CERTIFIED": 2, "AMBIGUOUS": 1,
                                         "OUTSIDE": 1, "MISSING": 2})
        self.assertEqual(out["rows"]["c"], out["rows"]["e"] | {"branch": "SET"})
        self.assertEqual([c["certified_count"] for c in out["branches"]["SET"]], [1, 0])
        self.assertEqual([c["possible_count"] for c in out["branches"]["SET"]], [2, 1])
        self.assertTrue(out["rows"]["f"]["possibly_outside"])

    def test_exact_small_oracle(self):
        for lo, hi in combinations_with_replacement(range(-4, 13), 2):
            a, b = Fraction(lo, 4), Fraction(hi, 4)
            # All boundaries and interval extrema lie on this lattice; every
            # nonempty cell intersection here has at least one lattice point.
            traversed = [
                0 if 0 <= q < 4 else 1 if 4 <= q <= 8 else None
                for q in range(lo, hi + 1)
            ]
            expected = sorted(set(traversed) - {None})
            outside = None in traversed
            status = "OUTSIDE" if not expected else (
                "CERTIFIED" if len(expected) == 1 and not outside else "AMBIGUOUS")
            out = self.one(str(a), str(b))
            self.assertEqual((out["possible_cells"], out["possibly_outside"], out["status"]),
                             (expected, outside, status))

    def test_invalid_edges_rosters_and_receipts(self):
        for p, r in (
            ({"branches": {"SET": [0, "0/1", 2]}, "rows": self.plan["rows"]}, {"rows": []}),
            ({"branches": {"SET": [1, 0]}, "rows": self.plan["rows"]}, {"rows": []}),
            ({"branches": self.grid, "rows": {"one": "unknown"}}, {"rows": []}),
            (self.plan, {"rows": [["one", None, 0]]}),
            (self.plan, {"rows": [["one", 2, 1]]}),
            (self.plan, {"rows": [["one", 0.1, 1]]}),
            (self.plan, {"rows": [["alien", 0, 1]]}),
            ({"branches": self.grid, "rows": {"one": "SET", "two": "SET"}},
             {"rows": [["one", 0, 1], ["one", 0, 1]]}),
        ):
            with self.subTest(p=p, r=r), self.assertRaises(ValueError):
                audit(p, r)

    def test_cli_pins_and_hold(self):
        tool = Path(__file__).resolve().parents[1] / "tools" / "audit_curve_acquisition_aperture_grid.py"
        with tempfile.TemporaryDirectory() as tmp:
            plan, measured = Path(tmp, "plan.json"), Path(tmp, "measured.json")
            plan.write_text(json.dumps(self.plan))
            measured.write_text('{"rows":[["one",0,0]]}')
            cmd = [sys.executable, str(tool), str(plan), str(measured),
                   "--expected-plan-sha256", sha256(plan.read_bytes()).hexdigest(),
                   "--expected-measured-sha256"]
            def run(digest):
                return subprocess.run(cmd + [digest], capture_output=True, text=True)
            good = run(sha256(measured.read_bytes()).hexdigest())
            self.assertEqual(good.returncode, 0, good.stdout + good.stderr)
            self.assertEqual(json.loads(good.stdout)["status"], "PASS")
            measured.write_text('{"rows":[["one",0,1]]}')
            unresolved = run(sha256(measured.read_bytes()).hexdigest())
            self.assertEqual(unresolved.returncode, 2)
            self.assertEqual(json.loads(unresolved.stdout)["counts"]["AMBIGUOUS"], 1)
            stale = run("0" * 64)
            self.assertEqual(stale.returncode, 2)
            self.assertNotIn("rows", json.loads(stale.stdout))
