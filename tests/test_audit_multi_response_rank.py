from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from tools.audit_multi_response_rank import audit


def reading(lo, hi, h=1):
    return {"plus": str(2*h*lo), "minus": 0, "error_plus": str(2*h*(hi-lo)),
            "error_minus": 0, "third_derivative_bound": 0}


def receipt(bounds):
    # The reading's asymmetric error is absolute, so center the acquisition
    # at the midpoint and give the full radius budget to the plus endpoint.
    ids = [f"f{i}" for i in range(len(bounds))]
    axes = []
    for j in range(2):
        rows = {}
        for key, row in reversed(list(zip(ids, bounds))):
            lo, hi = row[j]
            rows[key] = {"plus": str(lo + hi), "minus": 0, "error_plus": str(hi - lo),
                         "error_minus": 0, "third_derivative_bound": 0}
        axes.append([{"h": 1, "features": rows}])
    return {"feature_ids": ids, "axes": axes}


class TestMultiResponseRank(unittest.TestCase):
    def test_only_later_minor_resolves(self):
        r = audit(receipt([[(0, 0), (0, 0)], [(1, 1), (0, 0)], [(0, 0), (2, 2)]]))
        self.assertEqual([x["excludes_zero"] for x in r["minors"]], [False, False, True])
        self.assertEqual(r["minors"][-1]["determinant_interval"], ["2", "2"])
        self.assertEqual(r["decision"], "CERTIFIED_RANK_TWO")

    def test_all_minor_exact_corners(self):
        rng = random.Random(331)
        for _ in range(640):
            count = rng.randint(3, 7)
            bounds = [[sorted(rng.randrange(-4,5) for _ in range(2)) for j in range(2)]
                      for i in range(count)]
            r = audit(receipt(bounds))
            for (i, j), expected in zip(combinations(range(count), 2), r["minors"], strict=True):
                cells = bounds[i] + bounds[j]
                corners = [a*d-b*c for a,b,c,d in product(*cells)]
                lo, hi = min(corners), max(corners)
                self.assertEqual(list(map(Fraction, expected["determinant_interval"])), [lo, hi])
                self.assertEqual(expected["excludes_zero"], lo > 0 or hi < 0)

    def test_global_ladder_conflict_or_invalid_feature(self):
        s = receipt([[(1, 1), (0, 0)], [(0, 0), (2, 2)], [(0, 0), (0, 0)]])
        s["axes"][1].append({"h": "1/2", "features":
                              {"f0": reading(0,0), "f1": reading(1,1), "f2": reading(5,5)}})
        r = audit(s)
        self.assertEqual(r["decision"], "HOLD_INCONSISTENT_ENTRY_BOUNDS")
        self.assertEqual(r["inconsistent_entries"], [{"feature_id":"f2","axis_index":1}])
        self.assertIsNone(r["minors"])
        del s["axes"][1][-1]["features"]["f2"]
        with self.assertRaisesRegex(ValueError, "roster"):
            audit(s)

    def test_curved_rank_one_unresolved_after_ladder_intersection(self):
        s = {"feature_ids": ["linear", "cubic", "fifth"], "axes": []}
        for k in (1, 2):
            levels = []
            for h in (Fraction(1,8), Fraction(1,16)):
                x = k*h
                f = {key: {"plus": str(x**p), "minus":str(-x**p), "error_plus":0,
                           "error_minus":0,
                           "third_derivative_bound":str({1:0,3:6*k**3,5:60*k**5*h*h}[p])}
                     for key, p in zip(s["feature_ids"], (1,3,5), strict=True)}
                levels.append({"h":str(h), "features":f})
            s["axes"].append(levels)
        r = audit(s)
        self.assertEqual(r["decision"], "UNRESOLVED_ALL_MINORS_ADMIT_ZERO_INDIVIDUALLY")
        self.assertTrue(all(not m["excludes_zero"] for m in r["minors"]))

    def test_actual_cli_and_duplicate_keys(self):
        tool = Path(__file__).resolve().parents[1] / "tools" / "audit_multi_response_rank.py"
        s = receipt([[(1, 1), (0, 0)], [(0, 0), (2, 2)], [(0, 0), (0, 0)]])
        run = subprocess.run([sys.executable, str(tool)], input=json.dumps(s), text=True,
                             capture_output=True, check=True)
        self.assertEqual(json.loads(run.stdout), audit(s))
        run = subprocess.run([sys.executable, str(tool)], input='{"feature_ids":[],"feature_ids":[]}',
                             text=True, capture_output=True, check=False)
        self.assertEqual(run.returncode, 2)
        self.assertIn("duplicate field", run.stderr)
