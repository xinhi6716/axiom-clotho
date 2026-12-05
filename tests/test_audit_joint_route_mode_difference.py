from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_joint_route_mode_difference import audit


def mode(name, a, b, epoch=(0, 0), da=(-16, 16), db=(-16, 16)):
    return {"id": name, "epoch": list(epoch), "route_a": {"residual": list(da), "totals": a},
            "route_b": {"residual": list(db), "totals": b}}


class JointModeTests(unittest.TestCase):
    def bounds(self, report):
        return [row["interval"] for row in report["support"]]

    def assert_witnesses(self, report, modes):
        by_name = {m["id"]: m for m in modes}
        for row in report["support"]:
            for i, flag in enumerate(("lo_witness", "hi_witness")):
                w = row[flag]
                m = by_name[w["mode"]]
                e, a, b, da, db = (Fraction(w[k]) for k in
                                    ("epoch", "total_a", "total_b", "residual_a", "residual_b"))
                self.assertEqual((e + da, e + db, b - a), (a, b, Fraction(row["interval"][i])))
                self.assertLessEqual(Fraction(m["epoch"][0]), e)
                self.assertLessEqual(e, Fraction(m["epoch"][1]))
                for value, delta, r in ((a, da, "route_a"), (b, db, "route_b")):
                    lo, hi = map(Fraction, m[r]["totals"][w[r + "_index"]])
                    dl, dh = map(Fraction, m[r]["residual"])
                    self.assertTrue(lo <= value <= hi and dl <= delta <= dh)

    def test_no_cross_mode_pair(self):
        modes = [mode("x", [[0, 0]], [[0, 0]]), mode("y", [[10, 10]], [[10, 10]])]
        report = audit({"modes": modes})
        self.assertEqual(self.bounds(report), [["0", "0"]])
        self.assert_witnesses(report, modes)

    def test_gaps_and_touching_fractional_intervals(self):
        modes = [mode("x", [[0, 0]], [[0, "1/2"], [3, 4]]),
                 mode("y", [[0, 0]], [["1/2", 1]])]
        report = audit({"modes": modes})
        self.assertEqual(self.bounds(report), [["0", "1"], ["3", "4"]])
        self.assertEqual(report["support"][0]["hi_witness"]["mode"], "y")
        self.assert_witnesses(report, modes)

    def test_exact_finite_support_oracle(self):
        subsets = [s for size in range(3) for s in combinations(range(-2, 3), size)]
        for xs, ys, da, db in product(subsets, subsets, [(-2, 0), (0, 2)], [(-2, 0), (0, 2)]):
            m = mode("x", [[x, x] for x in xs], [[y, y] for y in ys], (-1, 1), da, db)
            expected = sorted({b - a for e, a, b in product(range(-1, 2), xs, ys)
                               if da[0] <= a - e <= da[1] and db[0] <= b - e <= db[1]})
            report = audit({"modes": [m]})
            self.assertEqual(self.bounds(report), [[str(v)] * 2 for v in expected])
            self.assert_witnesses(report, [m])

    def test_all_modes_infeasible_and_strict_schema(self):
        m = mode("x", [[0, 0]], [[1, 1]], (0, 1), (0, 0), (0, 0))
        self.assertEqual(audit({"modes": [m]})["status"], "HOLD_NO_FEASIBLE_MODE")
        for value in ([m, m], [], [mode("x", [[1, 0]], [])], [mode("x", [[0, 0]] * 9, [])]):
            with self.assertRaises(ValueError):
                audit({"modes": value})

    def test_cli_external_pin(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "p.json"
            raw = json.dumps({"modes": [mode("x", [[0, 0]], [[0, 0]])]}).encode()
            path.write_bytes(raw)
            cmd = [sys.executable, "-m", "tools.audit_joint_route_mode_difference", str(path),
                   "--expected-plan-sha256", sha256(raw).hexdigest()]
            ok = subprocess.run(cmd, capture_output=True, check=True)
            self.assertEqual(json.loads(ok.stdout)["status"], "BOUNDED")
            path.write_bytes(raw + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
