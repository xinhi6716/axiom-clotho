import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

from tools.audit_joint_route_difference import audit


def plan(epoch, a_residual, a_total, b_residual, b_total):
    return {"epoch": epoch, "route_a": {"residual": a_residual, "total": a_total},
            "route_b": {"residual": b_residual, "total": b_total}}


class JointRouteDifferenceTests(unittest.TestCase):
    def test_shared_epoch_cancels(self):
        p = plan([0, 10], [-1, 1], [-1, 11], [-1, 1], [-1, 11])
        r = audit(p)
        self.assertEqual(r["difference"], ["-2", "2"])
        self.assertEqual(r["feasible_epoch"], ["0", "10"])
        for name, want in (("min_witness", -2), ("max_witness", 2)):
            w = {key: Fraction(value) for key, value in r[name].items()}
            self.assertEqual(w["total_b"] - w["total_a"], want)
            for k in ("a", "b"):
                self.assertEqual(w["epoch"] + w[f"residual_{k}"], w[f"total_{k}"])
                self.assertTrue(-1 <= w[f"residual_{k}"] <= 1)

    def test_fractional_boundary_singleton_and_distinct_local_worlds(self):
        p = plan([0, 2], ["-1/2", 0], [0, 0], [0, "1/2"], [1, 1])
        self.assertEqual(audit(p)["feasible_epoch"], ["1/2", "1/2"])
        self.assertEqual(audit(p)["difference"], ["1", "1"])
        p["route_b"]["residual"][1] = "0.49"
        self.assertIsNone(audit(p)["difference"])

    def test_internal_knot_is_needed(self):
        p = plan([0, 10], [0, 4], [4, 12], [-4, 1], [-9, 7])
        r = audit(p)
        self.assertEqual(r["difference"], ["-8", "1"])
        self.assertTrue(0 < Fraction(r["max_witness"]["epoch"]) < 10)

    def test_exhaustive_integer_controls(self):
        # The feasible extrema for integer input occur at integer b,
        # with integer route endpoints, permitting exhaustive triple search.
        intervals = list(itertools.combinations_with_replacement(range(-1, 2), 2))
        for box in itertools.product(intervals, repeat=5):
            epoch, ra, ca, rb, cb = box
            feasible = [(b, y - x) for b in range(epoch[0], epoch[1] + 1)
                        for x in range(ca[0], ca[1] + 1) for y in range(cb[0], cb[1] + 1)
                        if ra[0] <= x - b <= ra[1] and rb[0] <= y - b <= rb[1]]
            r = audit(plan(*map(list, box)))
            if feasible:
                values = [d for _, d in feasible]
                self.assertEqual(r["difference"], list(map(str, (min(values), max(values)))), box)
                epochs = [b for b, _ in feasible]
                self.assertEqual(r["feasible_epoch"], list(map(str, (min(epochs), max(epochs)))), box)
            else:
                self.assertIsNone(r["difference"], box)

    def test_pinned_cli_exit_codes(self):
        script = Path(__file__).resolve().parents[1] / "tools" / "audit_joint_route_difference.py"
        cases = [(plan([0, 0], [0, 0], [0, 0], [0, 0], [0, 0]), 0),
                 (plan([0, 0], [0, 0], [0, 0], [0, 0], [1, 1]), 1),
                 (plan([1, 0], [0, 0], [0, 0], [0, 0], [0, 0]), 2)]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "plan.json"
            for p, code in cases:
                raw = json.dumps(p).encode()
                path.write_bytes(raw)
                cmd = [sys.executable, str(script), str(path), "--expected-plan-sha256"]
                digest = hashlib.sha256(raw).hexdigest()
                r = subprocess.run(cmd + [digest], check=False, capture_output=True)
                self.assertEqual(r.returncode, code, r.stderr)
                if code <= 1:
                    self.assertEqual(json.loads(r.stdout)["plan_sha256"], digest)
                r = subprocess.run(cmd + ["0" * 64], check=False, capture_output=True)
                self.assertEqual(r.returncode, 2)
                self.assertEqual(r.stdout, b"")


if __name__ == "__main__":
    unittest.main()
