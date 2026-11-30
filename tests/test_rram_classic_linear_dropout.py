from bisect import bisect_left, bisect_right
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
import unittest

from tools.preflight_rram_classic_linear import dropout_design, dropout_support

TOOL = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_classic_linear.py"


class ClassicLinearDropoutTests(unittest.TestCase):
    def test_arbitrary_omissions_against_literal_subsets(self):
        for early, terminal, budget in product(range(5), range(5), range(5)):
            early_slots = set(range(early))
            terminal_slots = set(range(early, early + terminal))
            all_slots = range(early + terminal + 2)  # two irrelevant recorded slots
            counts = [(len(early_slots - set(loss)), len(terminal_slots - set(loss)))
                      for size in range(min(budget, len(all_slots)) + 1)
                      for loss in combinations(all_slots, size)]
            got = dropout_support(100_001, early, terminal, budget)
            self.assertEqual(got["worst_case_surviving_early_starts"], min(a for a, _ in counts))
            self.assertEqual(got["worst_case_surviving_terminal_starts"], min(b for _, b in counts))
            self.assertEqual(got["both_windows_guaranteed_nonempty"], all(a and b for a, b in counts))

    def test_all_supported_robustness_budgets_against_timestamp_rosters(self):
        candidates = []
        # Independent construction: binary-search literal timestamp ranges,
        # then use the exact overlap sub-rosters rather than ceil arithmetic.
        for interval in range(2_000, 1_020_001, 1_000):
            starts = range(0, 120_000_000_001, interval)
            early = starts[1:bisect_right(starts, 1_020_000)]
            terminal_first = bisect_left(starts, 80_000_000_000)
            terminal = starts[terminal_first:]
            candidates.append((len(early), terminal_first, terminal, interval))
        for budget in range(512):
            possible = [(i + budget + 1, timestamps[budget], interval)
                        for n, i, timestamps, interval in candidates
                        if budget < min(n, len(timestamps))]
            expected = None
            if possible:
                n, tick, step = min(possible)
                expected = {"sample_interval_us": step, "samples_per_channel": n,
                            "witness_terminal_start_us": tick, "within_per_channel_sample_cap": n <= 100_001}
            self.assertEqual(dropout_design(100_001, budget), expected, budget)

    def test_cli_counterexample_zero_budget_and_legacy_shape(self):
        args = [sys.executable, "-I", str(TOOL), "--confirm-classic-linear-standard-grid",
                "--measurement-channels", "1", "--samples-per-channel", "100001",
                "--sample-interval-us", "1020000", "--diagnose-joint-anchor-design"]

        def run(option=None, code=0):
            extra = [] if option is None else ["--maximum-missing-post-origin-slots", option]
            got = subprocess.run(args + extra, text=True, capture_output=True, check=False)
            self.assertEqual(got.returncode, code, got.stderr)
            return json.loads(got.stdout) if got.stdout else None

        base = run()
        one = run("1")
        report = one.pop("post_origin_dropout_support")
        self.assertEqual(base, one)
        self.assertFalse(report["both_windows_guaranteed_nonempty"])
        self.assertEqual(report["worst_case_surviving_early_starts"], 0)
        self.assertGreater(report["worst_case_surviving_terminal_starts"], 0)
        self.assertEqual(report["minimum_samples_robust_window_design_before_cap"], {
            "sample_interval_us": 510_000, "samples_per_channel": 156_865,
            "witness_terminal_start_us": 80_000_640_000, "within_per_channel_sample_cap": False,
        })
        zero = run("0")["post_origin_dropout_support"]
        self.assertTrue(zero["both_windows_guaranteed_nonempty"])
        design = zero["minimum_samples_robust_window_design_before_cap"]
        self.assertTrue(design.pop("within_per_channel_sample_cap"))
        self.assertEqual(design, base["joint_anchor_design"]["minimum_samples_window_witness"])
        self.assertIsNone(run("100000")["post_origin_dropout_support"][
            "minimum_samples_robust_window_design_before_cap"])
        self.assertIsNone(run("-1", 2))
        self.assertIsNone(run("100001", 2))
