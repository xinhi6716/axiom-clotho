"""Check exact signed bands through the sweep-coverage command line."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/check_sweep_coverage.py"


class CurrentBandTest(unittest.TestCase):
    def check(self, rows, band=None, *, complete=False, adjacent=False, adjacent_coverage=False, require_band=False):
        with tempfile.TemporaryDirectory() as tmp:
            plan, samples = (Path(tmp) / name for name in ("plan.csv", "samples.csv"))
            plan.write_text("sub_sweep_id,expected_points,termination\ns,10,completed\nt,1,unknown\n")
            samples.write_text("sub_sweep_id,ordinal,current_status,current_A\n" + rows)
            args = [sys.executable, str(TOOL), str(plan), str(samples),
                    "--samples-sha256", hashlib.sha256(samples.read_bytes()).hexdigest()]
            if band is not None:
                args.append(f"--observed-current-band={band}")
            if adjacent:
                args.append("--adjacent-band-transitions")
            if adjacent_coverage:
                args.append("--adjacent-current-coverage")
            if require_band:
                args.append("--require-observed-current-band")
            if complete:
                args.append("--require-complete")
            return subprocess.run(args, capture_output=True, text=True)

    def test_exact_boundaries_only_observed_and_order_independent(self):
        rows = [
            "s,10,observed,1.000000000000000000001e-6",
            "s,3,observed,-1.000000000000000000001e-6",
            "s,2,observed,-.000001",
            "s,5,observed,1e-6",
            "s,6,invalid,30",
            "s,1,unknown,-30",
            "s,7,missing,",
            "s,4,observed,2e-6",
            "s,9,observed,-0.0",
        ]
        reference = None
        for sequence in (rows, rows[::-1]):
            text = "\n".join(sequence) + "\n"
            got = self.check(text, "-1e-6,1e-6", complete=True)
            default = self.check(text, complete=True)
            self.assertEqual(got.returncode, 1, got.stderr)
            self.assertEqual(default.returncode, got.returncode, default.stderr)
            out = json.loads(got.stdout)
            self.assertEqual(out.pop("observed_current_band_A"), {"lower": "-0.000001", "upper": "0.000001"})
            active, empty = (x.pop("observed_current_band") for x in out["sub_sweeps"])
            self.assertEqual(active, dict(below_points=1, inside_points=3, above_points=2,
                                          lowest_below_ordinal=3, lowest_above_ordinal=4))
            self.assertEqual(empty, dict(below_points=0, inside_points=0, above_points=0,
                                         lowest_below_ordinal=None, lowest_above_ordinal=None))
            self.assertEqual(out, json.loads(default.stdout))
            if reference is not None:
                self.assertEqual(reference, active)
            reference = active

    def test_degenerate_zero_band_includes_signed_zero_and_subnormals_are_distinct(self):
        got = self.check("s,1,observed,-0e-100\ns,2,observed,1e-900\ns,3,observed,-1e-900\n", "0,0")
        self.assertEqual(got.returncode, 0, got.stderr)
        block = json.loads(got.stdout)["sub_sweeps"][0]["observed_current_band"]
        self.assertEqual(block, dict(below_points=1, inside_points=1, above_points=1,
                                     lowest_below_ordinal=3, lowest_above_ordinal=2))

    def test_rejects_bad_band_without_a_report(self):
        for band in ("1,-1", "NaN,2", "-1,Infinity", "1", "1,2,3", "1, 2", ",1"):
            with self.subTest(band=band):
                got = self.check("", band)
                self.assertEqual(got.returncode, 2)
                self.assertEqual(got.stdout, "")
                self.assertIn("current band", got.stderr)

    def test_adjacent_band_directions_keep_gaps_unclassified(self):
        rows = [
            "s,1,observed,-1.000000000000000000001",
            "s,2,observed,1.000000000000000000001",
            "s,3,observed,1",
            "s,4,invalid,-20",
            "s,5,observed,-2",
            "s,6,missing,",
            "s,7,observed,-0.0",
            "s,9,observed,0",
            "s,10,observed,-1",
            "t,1,observed,2",
        ]
        for sequence in (rows, rows[::-1], rows[3:] + rows[:3]):
            got = self.check("\n".join(sequence) + "\n", "-1,1", complete=True,
                             adjacent=True, adjacent_coverage=True)
            self.assertEqual(got.returncode, 1, got.stderr)
            report = json.loads(got.stdout)
            s, t = report["sub_sweeps"]
            self.assertEqual(s["adjacent_band_transitions"], {
                "transition_counts": {
                    "below": {"below": 0, "inside": 0, "above": 1},
                    "inside": {"below": 0, "inside": 1, "above": 0},
                    "above": {"below": 0, "inside": 1, "above": 0},
                },
                "unclassified_pairs": 6,
                "first_changed_pair": [1, 2],
            })
            for block in (s, t):
                band = block["adjacent_band_transitions"]
                adjacent = block["adjacent_current_coverage"]
                self.assertEqual(sum(sum(row.values()) for row in band["transition_counts"].values()),
                                 adjacent["both_observed_pairs"])
                self.assertEqual(band["unclassified_pairs"],
                                 adjacent["one_observed_pairs"] + adjacent["neither_observed_pairs"])
            self.assertIsNone(t["adjacent_band_transitions"]["first_changed_pair"])
            self.assertEqual(t["adjacent_band_transitions"]["unclassified_pairs"], 0)

    def test_adjacent_band_requires_band_and_is_opt_in(self):
        missing = self.check("", adjacent=True)
        self.assertEqual(missing.returncode, 2)
        self.assertEqual(missing.stdout, "")
        self.assertIn("requires --observed-current-band", missing.stderr)
        report = self.check("", "-1,1")
        self.assertEqual(report.returncode, 0, report.stderr)
        self.assertNotIn("adjacent_band_transitions", json.loads(report.stdout)["sub_sweeps"][0])

    def test_required_band_distinguishes_empty_and_outside_evidence(self):
        result = self.check("s,10,observed,-1.00000000000000001\nt,1,invalid,10\n",
                            "-1,1", require_band=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        out = json.loads(result.stdout)
        self.assertEqual(out["observed_current_band_gate"], {
            "met": False, "without_observed_current": ["t"], "with_outside_current": ["s"],
        })
        self.assertEqual(out["sub_sweeps"][0]["observed_current_band"]["lowest_below_ordinal"], 10)
        plain = self.check("s,10,observed,-1.00000000000000001\nt,1,invalid,10\n", "-1,1")
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertNotIn("observed_current_band_gate", json.loads(plain.stdout))

    def test_required_band_is_inclusive_not_complete_sweep_eligibility(self):
        samples = "s,2,observed,-1\ns,9,unknown,15\nt,1,observed,1\n"
        result = self.check(samples, "-1,1", require_band=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        out = json.loads(result.stdout)
        self.assertTrue(out["observed_current_band_gate"]["met"])
        self.assertFalse(out["all_sub_sweeps_eligible"])
        self.assertEqual(self.check(samples, "-1,1", require_band=True, complete=True).returncode, 1)
        missing = self.check(samples, require_band=True)
        self.assertEqual(missing.returncode, 2)
        self.assertEqual(missing.stdout, "")
        self.assertIn("requires --observed-current-band", missing.stderr)
