import itertools
from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_adjacent_time_secant_bounds import audit, envelope

TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_adjacent_time_secant_bounds.py"


class TestSecantBounds(unittest.TestCase):
    def test_exact_oracle(self):
        domain = tuple(itertools.combinations_with_replacement(range(4), 2))
        volts = (F(0), F(2), F(-1))
        for boxes in itertools.product(domain, repeat=3):
            schedules = [ts for ts in itertools.product(range(4), repeat=3)
                         if all(lo <= t <= hi for t, (lo, hi) in zip(ts, boxes))
                         and all(a < b for a, b in zip(ts, ts[1:]))]
            if not schedules:
                with self.assertRaises(ValueError):
                    envelope(boxes, volts, 1)
                continue
            got = envelope(boxes, volts, 1)
            got_witness = tuple(map(F, got["attaining_schedule_s"]))
            self.assertIn(got_witness, schedules)
            for i, segment in enumerate(got["segments"]):
                gaps = [t[i + 1] - t[i] for t in schedules]
                self.assertEqual(tuple(map(F, segment["gap_s"])), (min(gaps), max(gaps)))
            self.assertEqual(F(got["sharp_max_abs_secant_v_per_s"]),
                             max(abs(volts[i+1]-volts[i])/(t[i+1]-t[i])
                                 for t in schedules for i in range(2)))
            shift = F(17, 13)
            shifted = envelope([(a + shift, b + shift) for a, b in boxes], volts, 1)
            self.assertEqual(got["segments"], shifted["segments"])

    def test_joint_ceiling_and_touching(self):
        with self.assertRaisesRegex(ValueError, "no full timestamp schedule"):
            envelope([(2, 3), (1, 4), (0, 2)], [0, 1, 2], 1)
        boxes = [(F(0), F(0)), (F(0), F(10)), (F(10), F(10))]
        volts = [F(0), F(6), F(12)]
        bad = envelope(boxes, volts, F(1), F(1))
        self.assertTrue(all(F(x["abs_secant_v_per_s"][0]) < 1 for x in bad["segments"]))
        self.assertEqual(bad["status"], "EVERY_FEASIBLE_SCHEDULE_EXCEEDS_CEILING")
        equal = envelope(boxes, volts, F(1), F(6, 5))
        self.assertEqual(equal["status"], "BOTH_WITHIN_AND_EXCEEDING_SCHEDULES")
        self.assertEqual(equal["within_ceiling_schedule_s"], ["0", "5", "10"])
        self.assertEqual(envelope(boxes, volts, F(1), F(6))["status"],
                         "EVERY_FEASIBLE_SCHEDULE_WITHIN_CEILING")
        self.assertEqual(envelope(boxes, [F(0)] * 3, F(1), F(0))["status"],
                         "EVERY_FEASIBLE_SCHEDULE_WITHIN_CEILING")

    def test_upper_gap_blocks_long_gap_only_slew_compatibility(self):
        boxes = [(F(0), F(0)), (F(1), F(10))]
        legacy = envelope(boxes, [0, 8], F(1), F(1))
        self.assertEqual(legacy["status"], "BOTH_WITHIN_AND_EXCEEDING_SCHEDULES")
        self.assertEqual(legacy["within_ceiling_schedule_s"], ["0", "8"])
        bounded = envelope(boxes, [0, 8], F(1), F(1), max_gap=F(3))
        self.assertEqual(bounded["status"], "EVERY_FEASIBLE_SCHEDULE_EXCEEDS_CEILING")
        self.assertNotIn("within_ceiling_schedule_s", bounded)
        self.assertEqual(bounded["segments"][0]["gap_s"], ["1", "3"])
        self.assertEqual(bounded["max_adjacent_spacing_s"], "3")
        self.assertEqual(envelope(boxes, [0, 3], F(1), F(1), max_gap=F(3))
                         ["within_ceiling_schedule_s"], ["0", "3"])
        for limit in (F(0), F(1, 2)):
            with self.assertRaisesRegex(ValueError, "below minimum"):
                envelope(boxes, [0, 8], F(1), max_gap=limit)

    def test_upper_gap_oracle_and_exact_witnesses(self):
        domain = tuple(itertools.combinations_with_replacement(range(4), 2))
        volts = (0, 2, 3)
        for boxes, max_gap in itertools.product(itertools.product(domain, repeat=3), (1, 2)):
            schedules = [ts for ts in itertools.product(range(4), repeat=3)
                         if all(lo <= t <= hi for t, (lo, hi) in zip(ts, boxes))
                         and all(1 <= b-a <= max_gap for a, b in zip(ts, ts[1:]))]
            if not schedules:
                with self.assertRaisesRegex(ValueError, "no full timestamp schedule"):
                    envelope(boxes, volts, F(1), F(1), max_gap=F(max_gap))
                continue
            got = envelope(boxes, volts, F(1), F(1), max_gap=F(max_gap))
            self.assertIn(tuple(map(F, got["attaining_schedule_s"])), schedules)
            for i, segment in enumerate(got["segments"]):
                gaps = [(t[i+1]-t[i]) for t in schedules]
                self.assertEqual(tuple(map(F, segment["gap_s"])), (min(gaps), max(gaps)))
            safe = [t for t in schedules if t[1]-t[0] >= 2]
            status = ("EVERY_FEASIBLE_SCHEDULE_WITHIN_CEILING" if len(safe) == len(schedules)
                      else "BOTH_WITHIN_AND_EXCEEDING_SCHEDULES" if safe
                      else "EVERY_FEASIBLE_SCHEDULE_EXCEEDS_CEILING")
            self.assertEqual(got["status"], status)
            if status == "BOTH_WITHIN_AND_EXCEEDING_SCHEDULES":
                self.assertIn(tuple(map(F, got["within_ceiling_schedule_s"])), safe)

    def test_input_schema_and_cli(self):
        d = {"timestamp_model": "DECLARED_CARTESIAN_BOXES_WITH_MINIMUM_SPACING",
             "min_adjacent_spacing_s": ".001",
             "ordered_samples": [["0", "0", "0"], ["0.001", "0.002", "0.02"]]}
        with self.assertRaises(ValueError):
            audit(d)
        d["min_adjacent_spacing_s"] = "0.001"
        self.assertEqual(audit(d)["segments"][0]["abs_secant_v_per_s"], ["10", "20"])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "receipt.json"
            p.write_text(json.dumps(dict(d, max_abs_secant_v_per_s="15")))
            cmd = [sys.executable, str(TOOL), str(p)]
            proc = subprocess.run(cmd, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["within_ceiling_schedule_s"], ["0", "1/750"])
            p.write_text(json.dumps(d)[:-1] + ', "ordered_samples": null}')
            proc = subprocess.run(cmd, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 2)
            self.assertIn("duplicate receipt key", proc.stderr)
            self.assertEqual(proc.stdout, "")
