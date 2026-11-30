import itertools
import json
from pathlib import Path
import random
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli


NAMES = ("lower_endpoint", "interior", "upper_endpoint")
FLAG = "--diagnose-adc-code-boundaries"
KEY = "adc_code_boundary_transitions"


def rows(address, code_pairs):
    return [[address, lane, 1, "1.000", start, stop, "unused"]
            for lane, (start, stop) in enumerate(code_pairs)]


class ADCCodeBoundaryTransitions(unittest.TestCase):
    def test_equal_old_aggregates_hide_endpoint_contact(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("boundary.csv", "interior.csv"))
            capture(a, rows(1, [(2, 5), (61, 64), (5, 2), (64, 61)] * 4))
            capture(b, rows(1, [(31, 34), (34, 37), (34, 31), (37, 34)] * 4))
            args = ("--capture", "a", "A", str(a), "--capture", "b", "B", str(b),
                    "--diagnose-adc-common-mode")
            default, opt_in = cli(*args), cli(*args, FLAG)
            self.assertEqual((default.returncode, opt_in.returncode), (0, 0), default.stderr + opt_in.stderr)
            report = json.loads(opt_in.stdout)
            boundary, interior = [item.pop(KEY) for item in report["captures"]]
            self.assertEqual(report, json.loads(default.stdout))
            a_report, b_report = report["captures"]
            self.assertEqual(a_report["same_row_persistence_abs_error_sum_adc_codes"], 48)
            self.assertEqual(b_report["same_row_persistence_abs_error_sum_adc_codes"], 48)
            self.assertEqual(a_report["adc_common_mode"], b_report["adc_common_mode"])
            self.assertEqual(boundary["address_groups_with_any_endpoint_contact"], 1)
            self.assertEqual(interior["address_groups_with_any_endpoint_contact"], 0)
            cell = interior["transitions_by_initial_then_final_region"]["interior"]["interior"]
            self.assertEqual(cell, {"lane_pairs": 16, "persistence_abs_error_sum_adc_codes": 48})
            self.assertIn("not verified instrument rails", boundary["interpretation"])

    def test_matrix_against_independent_support_sets_and_conserves_both_totals(self):
        rng = random.Random(9593)
        # Every possible accepted ADC pair plus padding to a complete lane group.
        vectors = list(itertools.product(range(2, 65), repeat=2))
        vectors += [(2, 2)] * (-len(vectors) % 16)
        rng.shuffle(vectors)
        groups = [vectors[i:i + 16] for i in range(0, len(vectors), 16)]
        observations = [row for addr, group in enumerate(groups) for row in rows(addr, group)]
        rng.shuffle(observations)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "capture.csv")
            capture(path, observations)
            r = cli("--capture", "x", "y", str(path), FLAG)
            self.assertEqual(r.returncode, 0, r.stderr)
            result = json.loads(r.stdout)["captures"][0]
        diag = result[KEY]
        self.assertEqual(diag["accepted_code_endpoints"], [2, 64])
        self.assertEqual(diag["address_groups_with_any_endpoint_contact"],
                         sum(any(2 in pair or 64 in pair for pair in group) for group in groups))
        cells = diag["transitions_by_initial_then_final_region"]
        self.assertEqual(set(cells), set(NAMES))
        support = dict(zip(NAMES, ({2}, set(range(3, 64)), {64})))
        n = total = 0
        for a in NAMES:
            self.assertEqual(set(cells[a]), set(NAMES))
            for b in NAMES:
                selected = [(x, y) for x, y in vectors if x in support[a] and y in support[b]]
                expected = len(selected), sum(abs(x - y) for x, y in selected)
                cell = cells[a][b]
                self.assertEqual((cell["lane_pairs"], cell["persistence_abs_error_sum_adc_codes"]), expected)
                n += cell["lane_pairs"]
                total += cell["persistence_abs_error_sum_adc_codes"]
        self.assertEqual(n, result["native_paired_rows"])
        self.assertEqual(total, result["same_row_persistence_abs_error_sum_adc_codes"])

    def test_prior_capture_report_is_not_emitted_on_invalid_adc_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("good.csv", "invalid.csv"))
            capture(a, rows(1, [(2, 64)] * 16))
            capture(b, rows(1, [(2, 65)] * 16))
            result = cli("--capture", "good", "A", str(a), "--capture", "bad", "B", str(b), FLAG)
            self.assertEqual(result.returncode, 2)
            self.assertIn("ADC codes 2–64", result.stderr)
            self.assertEqual(result.stdout, "")
