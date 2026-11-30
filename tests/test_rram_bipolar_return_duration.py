"""Exact matched-interval timing support, distinct from grid equality."""
from collections import Counter
from decimal import Decimal
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.preflight_rram_bipolar_sweeps import classify_local_clocks, local_return_duration_support

TOOL = Path(__file__).resolve().parents[1] / "tools/preflight_rram_bipolar_sweeps.py"


def leg(volts, durations):
    t = 0
    points = [(Decimal(0), Decimal(volts[0]))]
    for v, dt in zip(volts[1:], durations):
        t += dt
        points.append((Decimal(t), Decimal(v)))
    return points


class ReturnDurationTest(unittest.TestCase):
    def test_all_pairs_oracle(self):
        grids = [(0, *g, 3) for n in range(3) for g in combinations((1, 2), n)]
        options = [(g, d) for g in grids for d in product((1, 2), repeat=len(g) - 1)]
        for (og, od), (rg, rd), (lower, upper) in product(
                options, options, ((1, 1), (1, 2), (2, 2), (2, 3))):
            points = (leg(og, od) + leg(rg[::-1], rd[::-1]) +
                      leg(tuple(-v for v in og), od) + leg(tuple(-v for v in rg[::-1]), rd[::-1]))
            got = local_return_duration_support(
                {"one": points}, [classify_local_clocks(points)], [str(lower), str(upper)])
            expected = Counter()
            # Consider every interval, add durations of its contained steps,
            # and discard it if another observed intersection splits it.
            for a, b in combinations(range(4), 2):
                if not all(a in g and b in g for g in (og, rg)):
                    continue
                if any(a < v < b and v in og and v in rg for v in range(4)):
                    continue
                def inside(grid, durations):
                    return [d for l, r, d in zip(grid, grid[1:], durations) if a <= l < r <= b]
                x, y = inside(og, od), inside(rg, rd)
                category = ("single_step_spans" if len(x) == len(y) == 1 else
                            "spans_with_unmatched_interior_rows")
                comparison = ("below" if sum(y) < lower * sum(x) else
                              "above" if sum(y) > upper * sum(x) else "within")
                expected[category, comparison] += 1
            for polarity in ("positive", "negative"):
                result = got["by_polarity"][polarity]
                for category in ("single_step_spans", "spans_with_unmatched_interior_rows"):
                    for relation in ("below", "within", "above"):
                        self.assertEqual(result[category][relation], expected[category, relation])
                self.assertEqual(result["traces_with_any_span_outside_band"],
                                 int(any(n > 0 and k[1] != "within" for k, n in expected.items())))

    def test_cli_equal_grids_hide_mismatched_duration_and_emit_no_identifiers(self):
        points = leg((0, 1, 2), (1, 1)) + leg((2, 1, 0), (2, 2))
        points += leg((0, -2), (1,)) + leg((-2, 0), (1,))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.csv"
            path.write_text("trace_id,time_s,voltage_V\n" +
                            "".join(f"SHOULD_NOT_LEAK,{t},{v}\n" for t, v in points) +
                            "OTHER_INVALID,0,0\n")
            pre = [sys.executable, str(TOOL), str(path)]
            args = ["--confirmed-four-local-segment-clocks", "--compare-local-return-voltage-grids"]
            got = subprocess.run(pre + args + ["--local-return-duration-ratio-band", "1", "1"],
                                 capture_output=True, text=True)
            self.assertEqual(got.returncode, 0, got.stderr)
            self.assertNotIn("SHOULD_NOT_LEAK", got.stdout)
            self.assertNotIn("OTHER_INVALID", got.stdout)
            report = json.loads(got.stdout)
            self.assertEqual(report["local_return_grid_support"]["by_polarity"]["positive"]
                             ["traces_with_identical_nonempty_interior_grids"], 1)
            duration = report["local_return_duration_support"]
            self.assertEqual(duration["traces_without_usable_local_geometry"], 1)
            self.assertEqual(duration["by_polarity"]["positive"]["single_step_spans"],
                             {"above": 2, "below": 0, "within": 0})
            self.assertEqual(duration["by_polarity"]["negative"]["single_step_spans"]["within"], 1)
            for opt in ([], args):
                bad = subprocess.run(pre + opt + ["--local-return-duration-ratio-band", "2", "1"],
                                     capture_output=True, text=True)
                self.assertEqual((bad.returncode, bad.stdout), (2, ""))


if __name__ == "__main__":
    unittest.main()
