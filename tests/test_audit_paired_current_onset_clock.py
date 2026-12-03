from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from test_audit_paired_current_wave_onset import receipt, oracle
from tools import audit_paired_current_onset_clock as clock


def model(scale=(1, 1), ao=(0, 0), bo=(0, 0), aa=(0, 0), ba=(0, 0)):
    return dict(zip(clock.FIELDS, map(list, (scale, ao, bo, aa, ba))))


def run(wave, policy):
    return clock.audit({"paired_receipt": wave, "clock_policy": policy},
                       expected_policy_sha256=clock.policy_sha256(policy))


def waves():
    return receipt([(0, 0), (1, 2), (2, 2)], [(0, 0), (1, 1), (2, 2)])


class OnsetClockTest(unittest.TestCase):
    def test_shared_scale_and_reversal_vs_tie(self):
        wave = waves()
        got = run(wave, model(("1/2", "3/2"), aa=(0, 1)))
        self.assertEqual(got["latency_s_bounds"], ["-3/4", "3/4"])
        self.assertTrue(got["strict_reversal_possible"])
        self.assertEqual(got["possible_orders"], ["B_FIRST", "TIED", "A_FIRST"])
        tie = run(wave, model(aa=(0, "1/2")))
        self.assertEqual(tie["possible_orders"], ["TIED", "A_FIRST"])
        self.assertFalse(tie["strict_reversal_possible"])
        self.assertIsNone(tie["robust_order"])
        self.assertEqual(run(wave, model())["robust_order"], "A_FIRST")
        self.assertEqual(run(wave, model(ao=("1/2", "1/2")))["robust_order"], "TIED")

    def test_censor_and_gap_do_not_become_numeric(self):
        a = [(0, 0), (1, 1), (2, 2)]
        for b, caps in (([(0, 2), (2, 0)], (2, 2)), ([(0, 0), (2, 1)], (2, 2)),
                        ([(0, 1), (2, 3)], (2, 2)), (a, (2, "1/2"))):
            got = run(receipt(a, b, caps=caps), model(ao=(-3, 3)))
            self.assertIsNone(got["latency_s_bounds"])
            self.assertEqual(got["possible_orders"], [])
            self.assertIsNone(got["extremal_corrections"])

    def test_rational_corner_oracle(self):
        rng = random.Random(410486)
        done = 0
        for _ in range(1500):
            def pts(times):
                return [(x, rng.randint(-3, 3) if i else 0) for i, x in enumerate(times)]

            a, b = pts((0, "1/3", "3/2", 2)), pts((0, "2/5", "4/3", 2))
            raw_a, raw_b = (oracle(p, F(0), F(2), F(1))[1] for p in (a, b))
            def pair():
                return [str(x) for x in sorted(F(rng.randint(-8, 8), rng.randint(1, 8))
                                              for _ in range(2))]

            p = model(("1/2", "5/4"), *(pair() for _ in range(4)))
            got = run(receipt(a, b), p)
            if raw_a in (None, "0") or raw_b in (None, "0"):
                self.assertIsNone(got["latency_s_bounds"])
                continue
            done += 1
            da, db = F(raw_a), F(raw_b)
            corner = lambda s, oa, ob, aa, ab: (s * db + ob + ab) - (s * da + oa + aa)
            vals = [corner(*args) for args in product(*(map(F, p[k]) for k in clock.FIELDS))]
            self.assertEqual(list(map(F, got["latency_s_bounds"])), [min(vals), max(vals)])
            for kind, expected in (("lower", min(vals)), ("upper", max(vals))):
                w = got["extremal_corrections"][kind]
                self.assertEqual(corner(*(F(w[k]) for k in clock.FIELDS)), expected)
                self.assertTrue(all(w[k] in p[k] or F(w[k]) in list(map(F, p[k]))
                                    for k in clock.FIELDS))
        self.assertGreater(done, 300)

    def test_policy_and_cli(self):
        p = model()
        self.assertEqual(clock.policy_sha256(p), clock.policy_sha256(model(("1.0", "1/1"))))
        for bad in (model((0, 1)), model((1, 0)), model(bo=(3, 0)), model(aa=(0.0, 1))):
            with self.assertRaises(ValueError):
                clock.policy_sha256(bad)
        path = Path(__file__).resolve().parents[1] / "tools/audit_paired_current_onset_clock.py"
        cmd = [sys.executable, str(path), "--expected-policy-sha256", clock.policy_sha256(p)]
        for row, status in ((waves(), 0), (receipt([(0, 0), (2, 0)], [(0, 0), (2, 1)]), 1)):
            raw = json.dumps({"paired_receipt": row, "clock_policy": p})
            got = subprocess.run(cmd, text=True, input=raw, capture_output=True)
            self.assertEqual(got.returncode, status, got.stderr)
            bad = subprocess.run(cmd[:-1] + ["0" * 64], text=True, input=raw, capture_output=True)
            self.assertEqual(bad.returncode, 2, bad.stderr)


if __name__ == "__main__":
    unittest.main()
