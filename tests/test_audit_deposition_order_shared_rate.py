import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_deposition_order_shared_rate import audit


def arm(time, rate=(1, 2), lag=(0, 5), scope="batch-a"):
    return {"time_s": time, "rate_nm_per_s": None if rate is None else list(rate),
            "lag_s": None if lag is None else list(lag), "calibration_scope": scope}


def plan(a, b, mode="SHARED_RATE_AND_LAG"):
    return {"mode": mode, "a": a, "b": b}


class SharedRateAuditTests(unittest.TestCase):
    def test_shared_certifies_where_separate_intervals_cannot(self):
        p = plan(arm(10), arm(9))
        out = audit(p)
        self.assertEqual(out["difference_nm"], ["1", "2"])
        self.assertEqual(out["direction"], "A_STRICTLY_THICKER")
        out = audit({**p, "mode": "INDEPENDENT_OUTER_BOX"})
        self.assertEqual(out["difference_nm"], ["-13", "16"])
        self.assertEqual(out["direction"], "NO_STRICT_ORDER")

    def test_kink_boundary_and_overlap_of_calibrations(self):
        out = audit(plan(arm("5/2", ("1/2", "3/2"), ("3/2", "7/2")),
                         arm("3/2", (1, 2), ("1/2", 3))))
        self.assertEqual(out["difference_nm"], ["0", "3/2"])
        self.assertEqual(out["direction"], "NO_STRICT_ORDER")
        self.assertEqual(out["max_witness"]["lag_a_s"], "3/2")
        self.assertEqual(out["min_witness"]["lag_a_s"], "5/2")

    def test_no_assumed_calibration_or_sharing(self):
        for args, status in ((plan(arm(10), arm(9, scope="different")), "HOLD_SHARED_CALIBRATION_SCOPE_MISMATCH"),
                             (plan(arm(10), arm(9, rate=(3, 4))), "HOLD_EMPTY_SHARED_CALIBRATION"),
                             (plan(arm(10), arm(9, rate=None)), "HOLD_UNRESOLVED_CALIBRATION_OR_DEPENDENCE"),
                             (plan(arm(10), arm(9), "UNKNOWN"), "HOLD_UNRESOLVED_CALIBRATION_OR_DEPENDENCE")):
            report = audit(args)
            self.assertEqual(report["status"], status)
            self.assertIsNone(report["difference_nm"])
        with self.assertRaises(ValueError):
            audit(plan(arm(1, rate=(0, 1)), arm(2)))

    def test_exact_exhaustive_lattice_oracle(self):
        rates = [(1, 1), (1, 2), (2, 2)]
        lags = list(itertools.combinations_with_replacement(range(4), 2))
        for a, b, ar, br, ad, bd in itertools.product(range(4), range(4), rates, rates, lags, lags):
            aa, bb = arm(a, ar, ad), arm(b, br, bd)
            shared = [r*(max(0, a-d)-max(0, b-d)) for r in range(1, 3) for d in range(4)
                      if ar[0] <= r <= ar[1] and br[0] <= r <= br[1] and
                      ad[0] <= d <= ad[1] and bd[0] <= d <= bd[1]]
            result = audit(plan(aa, bb))
            self.assertEqual(result["difference_nm"], [str(min(shared)), str(max(shared))] if shared else None)
            x = [r*max(0,a-d) for r in range(ar[0],ar[1]+1) for d in range(ad[0],ad[1]+1)]
            y = [r*max(0,b-d) for r in range(br[0],br[1]+1) for d in range(bd[0],bd[1]+1)]
            bounds = audit(plan(aa, bb, "INDEPENDENT_OUTER_BOX"))["difference_nm"]
            self.assertEqual(bounds, [str(min(x)-max(y)), str(max(x)-min(y))])

    def test_pinned_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            body = json.dumps(plan(arm(10), arm(9))).encode()
            path.write_bytes(body)
            cmd = [sys.executable, "-m", "tools.audit_deposition_order_shared_rate", str(path),
                   "--expected-plan-sha256", hashlib.sha256(body).hexdigest()]
            self.assertEqual(json.loads(subprocess.run(cmd, capture_output=True, check=True).stdout)["direction"],
                             "A_STRICTLY_THICKER")
            path.write_bytes(body+b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
