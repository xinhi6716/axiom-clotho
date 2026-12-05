from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from tools.audit_paired_current_dwell import BASIS
from tools.audit_paired_current_persistent_onset import audit, detection_plan_sha256, policy_sha256


def fixture(a, b, minimum, *, window=(0, 6), cap=6, threshold=1):
    return {"minimum_persistence_s": minimum, "paired_receipt": {
        "time_basis": BASIS, "window_s": list(window), "threshold_a": threshold,
        **{key: {"samples": list(map(list, trace)), "max_adjacent_gap_s": cap}
           for key, trace in (("arm_a", a), ("arm_b", b))}}}


def run(a, b, minimum, **kw):
    return audit(fixture(a, b, minimum, **kw),
                 expected_policy_sha256=policy_sha256(minimum))["complete_window_persistent_onset"]


def direct_components(rows, threshold):
    # Halfline clipping on each polarity separately; no atom enumeration.
    portions = []
    for (a, i), (b, j) in zip(rows, rows[1:]):
        for sign in (-1, 1):
            l, r = sign * i - threshold, sign * j - threshold
            if l > 0 and r > 0:
                portions.append((F(a), F(b), True, True))
            elif l > 0:
                end = a + (b - a) * F(l, l - r)
                portions.append((F(a), end, True, False))
            elif r > 0:
                start = a + (b - a) * F(-l, r - l)
                portions.append((start, F(b), False, True))
    merged = []
    for lo, hi, il, ih in sorted(portions):
        if merged and merged[-1][1] == lo and merged[-1][3] and il:
            lo, _, il, _ = merged.pop()
        merged.append((lo, hi, il, ih))
    return merged


class PersistenceTest(unittest.TestCase):
    def test_first_one_point_short_pulse_does_not_win(self):
        a = [(0, 0), (1, 2), (2, 0), (3, 0), (4, 2), (6, 2)]
        b = [(0, 0), (1, 0), (2, 2), (5, 2), (6, 0)]
        got = run(a, b, 2)
        self.assertEqual(got["arm_a"]["onset_s"], "7/2")
        self.assertEqual(got["arm_a"]["short_completed_episodes"], 1)
        self.assertEqual(got["arm_b"]["onset_s"], "3/2")
        self.assertEqual(got["b_minus_a_onset_s"], "-2")
        self.assertEqual(got["interior_onset_order"], "B_FIRST")

    def test_exact_touch_splits_at_zero_or_positive_threshold(self):
        for threshold in (0, 1):
            a = list(enumerate([threshold, threshold+1, threshold, threshold+1, threshold]))
            got = run(a, a, 2, window=(0, 4), threshold=threshold)["arm_a"]
            self.assertEqual(got["status"], "START_BOUNDARY")
            self.assertEqual(got["episode"], {"start_s": "0", "end_s": "2", "span_s": "2",
                                              "start_included": False, "end_included": False})
            self.assertFalse(got["qualification_boundary_included"])
            self.assertEqual(run(a, a, "5/2", window=(0, 4), threshold=threshold)["arm_a"]
                             ["short_completed_episodes"], 2)

    def test_censor_and_terminated_right_boundary(self):
        a = [(0, 2), (1, 0), (3, 0), (4, 2), (6, 2)]
        b = [(0, 0), (5, 0), (6, 2)]
        got = run(a, b, 2)
        self.assertEqual(got["arm_a"]["status"], "LEFT_CENSORED_FIRST_EPISODE")
        self.assertFalse(got["arm_a"]["observed_span_meets_minimum"])
        self.assertEqual(got["arm_b"]["status"], "RIGHT_CENSORED_PENDING")
        self.assertIsNone(got["b_minus_a_onset_s"])
        ended = [(0, 0), (5, 0), ("11/2", 2), (6, 1)]
        self.assertEqual(run(ended, ended, 2)["arm_a"]["status"],
                         "NO_QUALIFYING_EPISODE_IN_WINDOW")

    def test_exact_oracle_many_async_pairs(self):
        rng = random.Random(452859)
        for _ in range(1100):
            threshold = rng.randrange(3)
            minimum = F(rng.randint(1, 16), 4)
            traces = []
            for arm in range(2):
                times = [0, *sorted(rng.sample(range(1, 6), rng.randrange(6))), 6]
                traces.append([(t, rng.randint(-4, 4)) for t in times])
            got = run(*traces, str(minimum), threshold=threshold)
            for key, trace in zip(("arm_a", "arm_b"), traces):
                components = direct_components(trace, threshold)
                qualified = None
                skipped = 0
                status = "NO_QUALIFYING_EPISODE_IN_WINDOW"
                for c in components:
                    l, r, il, ir = c
                    if (l, il) == (0, True):
                        qualified, status = c, "LEFT_CENSORED_FIRST_EPISODE"
                    elif r-l >= minimum:
                        qualified, status = c, "START_BOUNDARY" if not l else "INTERIOR_ONSET"
                    elif (r, ir) == (6, True):
                        qualified, status = c, "RIGHT_CENSORED_PENDING"
                    else:
                        skipped += 1
                        continue
                    break
                actual = got[key]
                self.assertEqual((actual["status"], actual["short_completed_episodes"]),
                                 (status, skipped))
                if qualified is None:
                    self.assertIsNone(actual["episode"])
                else:
                    l, r, il, ir = qualified
                    self.assertEqual(actual["episode"],
                                     dict(start_s=str(l), end_s=str(r), span_s=str(r-l),
                                          start_included=il, end_included=ir))

    def test_pin_and_original_gap_fail_closed(self):
        a = [(0, 0), (6, 3)]
        receipt = fixture(a, [(0, 0), (3, 0), (6, 3)], 1, window=(2, 4), cap=3)
        self.assertEqual(policy_sha256("1.00"), policy_sha256("2/2"))
        out = audit(receipt, expected_policy_sha256=policy_sha256(1))
        self.assertFalse(out["complete_window"])
        self.assertIsNone(out["complete_window_persistent_onset"])
        with self.assertRaisesRegex(ValueError, "external pin"):
            audit(receipt, expected_policy_sha256=policy_sha256(2))
        for invalid in (0, -1, True, 0.3):
            with self.assertRaises(ValueError):
                policy_sha256(invalid)

    def test_detection_plan_pins_threshold_window_caps_but_not_samples(self):
        a, b = [(0, 0), (2, 3), (6, 2)], [(0, 0), (4, 3), (6, 2)]
        data = fixture(a, b, "2/2", cap=6)
        independent = sha256(
            b"clotho.current-persistence.plan.v1\n"
            b"clotho.current-persistence.v1:strict-abs;connected-span>=duration\n"
            b"EXTERNALLY_ESTABLISHED_COMMON_CLOCK\n1\n0\n6\n1\n6\n6\n"
        ).hexdigest()
        self.assertEqual(detection_plan_sha256(data["paired_receipt"], "1.0"), independent)
        kw = {"expected_policy_sha256": policy_sha256(1),
              "expected_detection_plan_sha256": independent}
        result = audit(data, **kw)
        self.assertEqual(result["detection_plan_sha256"], independent)
        self.assertEqual(result["detection_plan_pin_scope"],
                         "POLICY_THRESHOLD_WINDOW_GAP_CAPS_NOT_PAIRED_DATA")
        for field, value in (("threshold_a", 2), ("window_s", [0, 5]),
                             ("arm_a", {"samples": list(map(list, a)), "max_adjacent_gap_s": 5}),
                             ("arm_b", {"samples": list(map(list, b)), "max_adjacent_gap_s": 5})):
            altered = deepcopy(data)
            altered["paired_receipt"][field] = value
            with self.assertRaisesRegex(ValueError, "detection plan"):
                audit(altered, **kw)
        altered = deepcopy(data)
        altered["paired_receipt"]["threshold_a"] = "1.00"
        altered["paired_receipt"]["arm_a"]["max_adjacent_gap_s"] = "12/2"
        altered["paired_receipt"]["arm_b"]["samples"][1][1] = 4
        self.assertNotEqual(audit(altered, **kw)["complete_window_persistent_onset"],
                            result["complete_window_persistent_onset"])

    def test_cli_status(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_paired_current_persistent_onset.py"
        p = [sys.executable, str(script), "--expected-policy-sha256", policy_sha256(1)]
        a = [(0, 0), (6, 3)]
        for cap, code in ((6, 0), (3, 1)):
            data = json.dumps(fixture(a, a, 1, cap=cap)).encode()
            r = subprocess.run(p, input=data, capture_output=True)
            self.assertEqual(r.returncode, code, r.stderr)
        raw = fixture(a, a, 1)
        external = detection_plan_sha256(raw["paired_receipt"], 1)
        for value, code in ((external, 0), ("0"*64, 2)):
            process = subprocess.run(p+["--expected-detection-plan-sha256", value],
                                     input=json.dumps(raw).encode(), capture_output=True)
            self.assertEqual(process.returncode, code, process.stderr)
        self.assertEqual(subprocess.run(p, input=b'{"paired_receipt":1,"paired_receipt":2}',
                                        capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
