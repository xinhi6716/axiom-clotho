import itertools
import json
from pathlib import Path
import subprocess
import sys
import unittest

from tools.audit_shared_lag_vi_bins import audit


def receipt(**overrides):
    return dict(alignment="EXTERNALLY_CALIBRATED_SHARED_LAG_ROSTER",
                bin_duration_s=1, lag_bins=[1, 0], window_start_index=0,
                voltage_a_v=[1, 2], voltage_b_v=[1, 2],
                current_a_a=[1, 3, 5], current_b_a=[2, 4, 6]) | overrides


class SharedLagEnergyTests(unittest.TestCase):
    def test_same_lag_retains_strict_rank(self):
        out = audit(receipt())
        self.assertEqual(out["a_minus_b_range_j"], ["-3", "-3"])
        self.assertEqual(out["ranking"], "A_STRICTLY_LOWER")
        self.assertEqual(out["by_lag"], [
            {"lag_bins": 0, "a_j": "7", "b_j": "10", "a_minus_b_j": "-3"},
            {"lag_bins": 1, "a_j": "13", "b_j": "16", "a_minus_b_j": "-3"},
        ])

    def test_crossing_and_ties(self):
        out = audit(receipt(voltage_a_v=[-1, -1], voltage_b_v=[0, -1],
                            current_a_a=[1, -1, -1], current_b_a=[-1, -1, -1]))
        self.assertEqual(out["a_minus_b_range_j"], ["-1", "1"])
        self.assertEqual(out["ranking"], "NO_STRICT_ORDER")
        self.assertEqual(audit(receipt(current_b_a=[1, 3, 5]))["ranking"], "ALL_TIED")
        self.assertEqual(audit(receipt(current_b_a=[1, 3, 6]))["ranking"], "NO_STRICT_ORDER")
        self.assertEqual(audit(receipt(current_a_a=[2, 4, 6], current_b_a=[1, 3, 5]))
                         ["ranking"], "B_STRICTLY_LOWER")

    def test_negative_lag_and_exact_duration(self):
        out = audit(receipt(lag_bins=[0, -1], window_start_index=1, bin_duration_s="1/3"))
        self.assertEqual(out["a_minus_b_range_j"], ["-1", "-1"])
        self.assertEqual(out["by_lag"][0]["a_j"], "7/3")

    def test_incomplete_or_invalid_is_not_dropped(self):
        for kw in (dict(lag_bins=[-1, 0]), dict(lag_bins=[0, 2]), dict(lag_bins=[0, 0]),
                   dict(lag_bins=[False]), dict(bin_duration_s=0), dict(bin_duration_s=0.2),
                   dict(window_start_index=True), dict(voltage_a_v=[1]),
                   dict(current_b_a=[1, 2]), dict(voltage_b_v=[True, 2]),
                   dict(alignment="ASSUMED"),
                   dict(lag_bins=list(range(128)), voltage_a_v=[1]*1024,
                        voltage_b_v=[1]*1024, current_a_a=[1]*1200, current_b_a=[1]*1200)):
            with self.subTest(fields=list(kw)), self.assertRaises(ValueError):
                audit(receipt(**kw))

    def test_exact_small_integer_oracle(self):
        for c in itertools.product((-1, 0, 1), repeat=6):
            out = audit(receipt(current_a_a=list(c[:3]), current_b_a=list(c[3:])))
            diff = sorted([c[k]-c[k+3]+2*(c[k+1]-c[k+4]) for k in (0, 1)])
            self.assertEqual(out["a_minus_b_range_j"], list(map(str, diff)))

    def test_cli(self):
        path = Path(__file__).resolve().parents[1] / "tools" / "audit_shared_lag_vi_bins.py"
        cmd = [sys.executable, str(path)]
        good = subprocess.run(cmd, input=json.dumps(receipt()), text=True, capture_output=True)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertEqual(json.loads(good.stdout)["ranking"], "A_STRICTLY_LOWER")
        for raw in ('{"lag_bins":[0],"lag_bins":[1]}', " " * 1_000_001, "{" * 2000):
            bad = subprocess.run(cmd, input=raw, text=True, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("invalid receipt:", bad.stderr)
            self.assertEqual(bad.stdout, "")


if __name__ == "__main__":
    unittest.main()
