from fractions import Fraction
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.preflight_rram_split_read_pairing import shared_clock_rate_status

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "preflight_rram_split_read_pairing.py"


class SharedClockDelayTests(unittest.TestCase):
    def test_exact_against_rate_grid_oracle(self):
        # Physical band [1,2] seconds yields integer/half-integer support
        # endpoints. Quarter tick/s probes include every endpoint and open
        # region between possible changes, not a tolerance on the inputs.
        intervals = tuple(combinations_with_replacement(range(1, 8), 2))
        certified = tuple(combinations_with_replacement(range(1, 6), 2))
        for a, b, (slow, fast) in product(intervals, intervals, certified):
            rates = [Fraction(k, 4) for k in range(4 * slow, 4 * fast + 1)]
            delay_domains = [[(lower / rate, upper / rate) for rate in rates] for lower, upper in (a, b)]
            feasible = [{i for i, (low, high) in enumerate(domain) if low <= 2 and high >= 1}
                        for domain in delay_domains]
            if not all(feasible):
                expected = "some_pair_has_no_feasible_rate"
            elif not feasible[0] & feasible[1]:
                expected = "individually_possible_no_common_rate"
            elif all(1 <= low <= high <= 2 for domain in delay_domains for low, high in domain):
                expected = "all_certified_rates_robust"
            else:
                expected = "common_rate_possible_not_robust"
            self.assertEqual(shared_clock_rate_status((a, b), (10**9, 2 * 10**9), (slow, fast)),
                             expected, (a, b, slow, fast))

    def test_actual_cli_preserves_conservative_status(self):
        with tempfile.TemporaryDirectory() as directory:
            def write(name, content):
                f = Path(directory) / name
                f.write_text(content, encoding="utf-8")
                return str(f)
            header = "chip,address,lane,episode,condition,clock,epoch,earliest_tick,latest_tick\n"
            pre = write("pre", header + "die,0,0,a,c,k,e,0,0\ndie,1,0,a,c,k,e,0,0\n")
            post = write("post", header + "die,0,0,a,c,k,e,2,2\ndie,1,0,a,c,k,e,6,6\n")
            rates = write("rates", "clock,epoch,min_ticks_per_second,max_ticks_per_second\nk,e,1,6\n")
            args = [sys.executable, "-I", str(TOOL), "--pre-roster", pre, "--post-roster", post,
                    "--check-declared-timing", "--clock-rate-bounds-manifest", rates,
                    "--declared-delay-ns", str(10**9), str(2 * 10**9)]
            first = subprocess.run(args, capture_output=True, text=True)
            second = subprocess.run(args + ["--diagnose-shared-clock-rate"], capture_output=True, text=True)
            self.assertEqual((first.returncode, second.returncode), (1, 1), second.stderr)
            report = json.loads(second.stdout)
            self.assertEqual(report.pop("shared_clock_rate_support"), {
                "eligible_forward_pairs": 2,
                "eligible_clock_epochs": 1,
                "excluded_matched_pairs_no_rate_or_resolved_clock_order": 0,
                "clock_epochs_by_status": {"individually_possible_no_common_rate": 1},
            })
            self.assertEqual(report, json.loads(first.stdout))
