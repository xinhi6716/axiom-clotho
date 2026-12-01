import importlib.util
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/audit_rram_descriptor_hull.py"
SPEC = importlib.util.spec_from_file_location("rram_hull", TOOL)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def contract(fit, evaluation):
    def rows(tag, xy):
        return [{"unit": f"{tag}-{i}", "coordinates": list(map(str, p))}
                for i, p in enumerate(xy)]
    return {"schema": "rram-descriptor-hull-v1", "axes": ["x", "y"],
            "fit": rows("fit", fit), "evaluate": rows("eval", evaluation)}


def oracle(data, p):
    def side(a, b, x):
        return (x[1]-a[1])*(b[0]-a[0]) - (x[0]-a[0])*(b[1]-a[1])
    pts = sorted(set(data))
    segments = list(combinations(pts, 2))
    for a, b in segments:
        signs = [side(a, b, x) for x in pts]
        if min(signs) < 0 < max(signs):
            continue
        if side(a, b, p) == 0 and a <= p <= b:
            return "boundary"
    if len(pts) == 1:
        return "boundary" if pts[0] == p else "outside"
    for a, b, c in combinations(pts, 3):
        area = side(a, b, c)
        if area and all(area*d >= 0 for d in
                        (side(a, b, p), side(b, c, p), side(c, a, p))):
            return "interior"
    return "outside"


class DescriptorHull(unittest.TestCase):
    def test_seeded_independent_triangle_and_supporting_line_oracle(self):
        rng = random.Random(653711)
        for _ in range(500):
            fit = [tuple(rng.randrange(-5, 6) for _ in range(2))
                   for _ in range(rng.randrange(1, 10))]
            query = [tuple(rng.randrange(-6, 7) for _ in range(2)) for _ in range(15)]
            ans = M.audit(contract(fit, query))
            self.assertEqual([r["support"] for r in ans["evaluation"]],
                             [oracle(fit, p) for p in query], (fit, query))
            self.assertEqual(ans["attempted_units"], 15)

    def test_support_gap_degenerate_and_exact_boundary(self):
        ans = M.audit(contract([(0, 0), (2, 0), (0, 2)],
                               [(2, 2), (1, 1), ("0.3", "0.2"), ("1e-900", 2)]))
        self.assertEqual(ans["support_counts"], {"interior": 1, "boundary": 1, "outside": 2})
        self.assertEqual(ans["marginal_only_units"], 2)
        ans = M.audit(contract([(3, 2), (4, 1), (5, 0)],
                               [("4.5", "0.5"), (4, 2), (3, 2), (6, -1)]))
        self.assertEqual(ans["hull_dimension"], 1)
        self.assertEqual(ans["support_counts"], {"interior": 0, "boundary": 2, "outside": 2})
        ans = M.audit(contract([(3, 2), (3, 2)], [(3, 2), (3, 0)]))
        self.assertEqual((ans["hull_dimension"], ans["fit_units"]), (0, 2))

    def test_rejects_cross_role_ids_unbounded_and_outcomes(self):
        for key, val in (("unit", "fit-0"), ("coordinates", [2, "0"]),
                         ("coordinates", ["NaN", "0"]), ("observed", "1")):
            doc = contract([(0, 0)], [(1, 1)])
            doc["evaluate"][0][key] = val
            with self.assertRaises(ValueError):
                M.audit(doc)

    def test_cli_and_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "case.json"
            p.write_text(json.dumps(contract([(0, 0)], [(1, 1)])), encoding="utf-8")
            cmd = [sys.executable, str(TOOL), str(p)]
            r = subprocess.run(cmd, capture_output=True, check=True, text=True)
            self.assertEqual(json.loads(r.stdout)["attempted_units"], 1)
            p.write_text('{"schema":"a","schema":"b"}', encoding="utf-8")
            r = subprocess.run(cmd, capture_output=True, check=False, text=True)
            self.assertEqual((r.returncode, r.stdout), (2, ""))
            self.assertIn("duplicate JSON key", r.stderr)
