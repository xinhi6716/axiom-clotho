from itertools import product
import json
from pathlib import Path
import runpy
import unittest

import test_rram_thermal_coverage as fixtures

TOOL = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_thermal_coverage.py"
status = runpy.run_path(str(TOOL))["shared_group_status"]


class TestThermalCrossEpisodeOffset(unittest.TestCase):
    def test_cli_cross_episode_conflict_without_changing_local_counts(self):
        run = fixtures.ThermalCoverageTest().run_audit
        plan = "".join(f"{i},0,1,20,24,m,c,{e}\n" for i, e in
                       [("a", "e1"), ("b", "e1"), ("c", "e2"), ("d", "e3")])
        logged = ("a,0,1,19,22,m,c,e1\n"
                  "b,0,1,22,25,m,c,e1\n"
                  "c,0,1,19,22,m,c,e2\n")
        base = run(plan, logged, "--shared-offset-range-c", "-2", "2", source=True, clock=True)
        result = run(plan, logged, "--shared-offset-range-c", "-2", "2",
                     "--diagnose-cross-episode-offset", source=True, clock=True)
        self.assertEqual((base.returncode, result.returncode), (1, 1), result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload.pop("cross_episode_offset_support"), {
            "monitor_timebases": 3,
            "by_status": {"cross_episode_offset_conflict": 1,
                          "possible_not_certified": 1, "no_observed_blocks": 1},
        })
        self.assertEqual(payload, json.loads(base.stdout))
        self.assertNotIn("e1", result.stdout)

    def test_requires_joint_range_and_clock(self):
        run = fixtures.ThermalCoverageTest().run_audit
        for opts in [(), ("--shared-offset-range-c", "-2", "2")]:
            got = run("a,0,1,20,24,m\n", "a,0,1,20,24,m\n",
                      "--diagnose-cross-episode-offset", *opts, source=True)
            self.assertEqual((got.returncode, got.stdout), (2, ""))

    def test_oracle_enumerates_corrected_band_on_exact_grid(self):
        values = (-2, -1, 0, 1, 2)
        options = (None,) + tuple(product(values[0:3], values, values, [False, True]))
        for a, b in product(options, repeat=2):
            rows = [r for r in (a, b) if r is not None]
            if not rows:
                expected = "no_observed_blocks"
            else:
                physical = {i for i in values if all(i >= r[0] for r in rows)}
                support = [{i for i in physical if r[1] <= i <= r[2]} for r in rows]
                joint = set.intersection(*support)
                if not joint:
                    expected = ("cross_episode_offset_conflict" if all(support)
                                else "incompatible_observed_band")
                elif len(rows) < 2 or any(r[3] for r in rows):
                    expected = "incomplete_observation"
                elif joint == physical:
                    expected = "complete_in_band"
                else:
                    expected = "possible_not_certified"
            self.assertEqual(status((a, b), 2), expected, (a, b))
