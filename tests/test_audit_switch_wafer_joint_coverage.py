from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_wafer_joint_coverage import audit, plan_sha256


def receipt(rows, grid=(0, 1, 2)):
    def make(i, row):
        return {"wafer_id": row[0], "cell_id": f"cell-{i}"}
    plan = {"grid": list(grid), "calibration_wafer_ids": ["cal"], "training_wafer_ids": ["train"],
            "roster": [make(i, row) for i, row in enumerate(rows)],
            "predictions": [dict(make(i, row), covered=row[1]) for i, row in enumerate(rows)]}
    return dict(plan, observations=[dict(make(i, row), interval=row[2]) for i, row in enumerate(rows)])


def args(data):
    plan = {k: v for k, v in data.items() if k != "observations"}
    raw = json.dumps(data).encode()
    return raw, plan_sha256(plan), sha256(raw).hexdigest()


class WaferJointCoverage(unittest.TestCase):
    def test_wafer_denominator_not_pooled_cell_accuracy(self):
        rows = [(f"wafer-{i}", [0], [int(j == i)] * 2) for i in range(10) for j in range(20)]
        baseline = audit(*args(receipt(rows)))
        self.assertEqual((baseline["cell_coverage_bounds"]["lower"],
                          baseline["cell_coverage_bounds"]["upper"]), ("19/20", "19/20"))
        self.assertEqual(baseline["wafer_coverage_bounds"],
                         dict(count=10, certain_cover=0, certain_fail=10, ambiguous=0, lower="0", upper="0"))
        candidate = audit(*args(receipt([(w, [0, 1], bounds) for w, _, bounds in rows])))
        self.assertEqual(candidate["wafer_coverage_bounds"]["lower"], "1")
        self.assertEqual(candidate["wafer_coverage_bounds"]["upper"], "1")
        self.assertEqual(candidate["fits_performed"], 0)

    def test_missing_and_censoring_use_full_held_roster(self):
        result = audit(*args(receipt([
            ("a", [0, 1, 2], None),
            ("a", [0, 1], ["1/5", "3/2"]),
            ("b", [0], [None, 1]),
            ("c", [0, 1], [2, None]),
            ("c", [1], None),
            ("d", [], [None, None]),
        ])))
        self.assertEqual([r["verdict"] for r in result["wafer_rows"]],
                         ["CERTAIN_COVER", "AMBIGUOUS", "CERTAIN_FAIL", "CERTAIN_FAIL"])
        self.assertEqual(result["wafer_coverage_bounds"],
                         dict(count=4, certain_cover=1, certain_fail=2, ambiguous=1, lower="1/4", upper="1/2"))
        self.assertEqual(result["cell_coverage_bounds"],
                         dict(count=6, certain_cover=2, certain_fail=2, ambiguous=2, lower="1/3", upper="2/3"))
        self.assertEqual(result["wafer_rows"][0]["missing_observations"], 1)
        self.assertEqual(result["wafer_rows"][3]["missing_observations"], 0)

    def test_reject_invalid_intervals_sets_and_changed_seals(self):
        base = receipt([("held", [0], [0, 1])])
        for interval in ([1, 0], ["1/4", "1/2"], [3, None], [None, -1], [True, 0], [0, 1, 2]):
            data = deepcopy(base)
            data["observations"][0]["interval"] = interval
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                audit(*args(data))
        for candidate in ([0, "0"], [4], [False], "0,1"):
            data = deepcopy(base)
            data["predictions"][0]["covered"] = candidate
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                audit(*args(data))
        raw, plan_pin, receipt_pin = args(base)
        with self.assertRaisesRegex(ValueError, "receipt SHA-256 mismatch"):
            audit(raw+b"\n", plan_pin, receipt_pin)
        with self.assertRaisesRegex(ValueError, "plan SHA-256 mismatch"):
            audit(raw, "0" * 64, receipt_pin)
        changed = deepcopy(base)
        changed["predictions"][0]["covered"] = [0, 1]
        changed_raw, _, changed_pin = args(changed)
        with self.assertRaisesRegex(ValueError, "plan SHA-256 mismatch"):
            audit(changed_raw, plan_pin, changed_pin)

    def test_roster_mismatch_duplicate_physical_id_and_split_overlap(self):
        base = receipt([("a", [], [0, 1]), ("b", [1], None)])
        changes = [
            dict(observations=base["observations"][:1]),
            dict(predictions=base["predictions"][:1]),
            dict(roster=base["roster"][:1]),
            dict(roster=[base["roster"][0], dict(base["roster"][1], cell_id="cell-0")]),
            dict(training_wafer_ids=["a"]),
            dict(calibration_wafer_ids=["b"]),
            dict(training_wafer_ids=base["calibration_wafer_ids"]),
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit(*args(dict(base, **change)))

    def test_assignment_oracle_confirms_both_sharp_bounds(self):
        rng = random.Random(41324)
        for _ in range(200):
            rows = []
            for j in range(rng.randrange(1, 7)):
                wafer = f"held-{rng.randrange(3)}"
                lo = rng.randrange(3)
                hi = rng.randrange(lo, 3)
                obs = None if rng.randrange(3) == 0 else [lo, hi]
                rows.append((wafer, [g for g in range(3) if rng.randrange(2)], obs))
            measured = audit(*args(receipt(rows)))
            wafer_n = len({x[0] for x in rows})
            rates = []
            for points in product(*(range(3) if obs is None else range(obs[0], obs[1]+1)
                                    for _, _, obs in rows)):
                bad_wafers = set()
                covered = 0
                for (wafer, subset, _), point in zip(rows, points):
                    if point in subset:
                        covered += 1
                    else:
                        bad_wafers.add(wafer)
                rates.append((F(wafer_n-len(bad_wafers), wafer_n), F(covered, len(rows))))
            for j, key in enumerate(("wafer_coverage_bounds", "cell_coverage_bounds")):
                self.assertEqual(F(measured[key]["lower"]), min(x[j] for x in rates))
                self.assertEqual(F(measured[key]["upper"]), max(x[j] for x in rates))

    def test_cli_verified_receipt_and_cli_hold(self):
        raw, p, r = args(receipt([("a", [0, 1], None)]))
        script = Path(__file__).resolve().parents[1] / "tools/audit_switch_wafer_joint_coverage.py"
        with TemporaryDirectory() as work:
            f = Path(work) / "coverage.json"
            f.write_bytes(raw)
            cmd = [sys.executable, str(script), str(f),
                   "--expected-plan-sha256", p, "--expected-receipt-sha256", r]
            good = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout), audit(raw, p, r))
            f.write_bytes(raw + b" ")
            bad = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("HOLD", bad.stderr)
            self.assertEqual(bad.stdout, "")


if __name__ == "__main__":
    unittest.main()
