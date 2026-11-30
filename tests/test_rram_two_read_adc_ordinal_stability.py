import json
from pathlib import Path
import random
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli

FLAG = "--diagnose-adc-ordinal-stability"
KEY = "adc_ordinal_stability"


def rows(address, pairs):
    return [[address, lane, 1, "1.00", start, stop, ""]
            for lane, (start, stop) in enumerate(pairs)]


class ADCOrdinalStability(unittest.TestCase):
    def test_same_absolute_and_common_mode_error_can_hide_a_rank_reversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("inverted.csv", "preserved.csv"))
            capture(a, rows(1, [(10, 11), (11, 10)] + [(30, 30)] * 14))
            capture(b, rows(1, [(10, 11), (13, 12)] + [(30, 30)] * 14))
            args = ("--capture", "a", "A", str(a), "--capture", "b", "B", str(b),
                    "--diagnose-adc-common-mode", "--diagnose-adc-code-boundaries")
            default, enabled = cli(*args), cli(*args, FLAG)
            self.assertEqual((default.returncode, enabled.returncode), (0, 0), default.stderr + enabled.stderr)
            report = json.loads(enabled.stdout)
            x, y = [item.pop(KEY) for item in report["captures"]]
            self.assertEqual(report, json.loads(default.stdout))
            x_old, y_old = report["captures"]
            for k in ("same_row_persistence_abs_error_sum_adc_codes", "adc_common_mode",
                      "adc_code_boundary_transitions"):
                self.assertEqual(x_old[k], y_old[k])
            self.assertEqual(x["strict_order_inverted"], 1)
            self.assertEqual(y["strict_order_inverted"], 0)
            self.assertEqual(x["strict_at_both_reads"], y["strict_at_both_reads"])
            self.assertEqual(x["tied_at_both_reads"], 91)
            self.assertEqual(x["within_address_unordered_lane_pairs"], 120)

    def test_independent_pair_rank_sets_with_shuffled_rows_and_complete_ties(self):
        rng = random.Random(73312)
        groups = [[(42, 42)] * 16, [(lane + 10, 42) for lane in range(16)],
                  [(42, lane + 10) for lane in range(16)],
                  [(lane + 10, 50 - lane) for lane in range(16)]]
        groups += [[(rng.choice(range(2, 65)), rng.choice([2, 10, 30, 64]))
                    for _ in range(16)] for _ in range(192)]
        def edges(codes):
            return {(a, b) for a, x in enumerate(codes)
                    for b, y in enumerate(codes) if x < y}
        expected = {key: 0 for key in ("strict_order_preserved", "strict_order_inverted",
                                     "tie_formed_at_final_read", "tie_broken_at_final_read",
                                     "tied_at_both_reads", "address_groups_with_strict_inversion")}
        worst = 0
        for group in groups:
            start, stop = (edges(codes) for codes in zip(*group))
            opposite = {(y, x) for x, y in stop}
            retained, inverted = len(start & stop), len(start & opposite)
            union = len(start | stop)
            expected["strict_order_preserved"] += retained
            expected["strict_order_inverted"] += inverted
            expected["tie_formed_at_final_read"] += len(start) - retained - inverted
            expected["tie_broken_at_final_read"] += len(stop) - retained - inverted
            expected["tied_at_both_reads"] += 120 - union + inverted
            expected["address_groups_with_strict_inversion"] += inverted > 0
            worst = max(worst, inverted)
        obs = [r for addr, group in enumerate(groups) for r in rows(addr, group)]
        rng.shuffle(obs)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "adc.csv"
            capture(source, obs)
            result = cli("--capture", "a", "A", str(source), FLAG)
            self.assertEqual(result.returncode, 0, result.stderr)
        found = json.loads(result.stdout)["captures"][0][KEY]
        self.assertEqual({key: found[key] for key in expected}, expected)
        self.assertEqual(found["max_strict_inversions_in_one_address_group"], worst)
        self.assertEqual(worst, 120)
        self.assertEqual(found["within_address_unordered_lane_pairs"], 120 * len(groups))
        self.assertEqual(found["strict_at_both_reads"],
                         found["strict_order_preserved"] + found["strict_order_inverted"])
