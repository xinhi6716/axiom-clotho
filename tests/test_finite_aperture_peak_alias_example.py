from pathlib import Path
from runpy import run_path
from unittest import TestCase

fixture = run_path(str(Path(__file__).resolve().parents[1] / "examples"
                    / "finite-aperture-peak-alias" / "run.py"))
case = fixture["case"]


class FiniteAperturePeakAliasTests(TestCase):
    def test_equal_full_apertures_do_not_determine_peak(self):
        report = case()
        self.assertEqual({v["full_aperture_mean"] for v in report.values()}, {"1"})
        self.assertEqual({v["peak"] for v in report.values()}, {1, 2, 4})

    def test_partially_resolved_apertures_still_hide_threshold_crossing(self):
        a, b, c = (case()[k] for k in ("constant", "sharp", "broad"))
        self.assertEqual(a["half_aperture_means"], ["1", "1"])
        self.assertEqual(b["half_aperture_means"], c["half_aperture_means"])
        self.assertEqual(b["half_aperture_means"], ["2", "0"])
        self.assertEqual((b["fraction_above_two"], c["fraction_above_two"]), ("1/4", "0"))


class JointApertureEnvelopeTests(TestCase):
    def test_exact_overlap_and_fractional_controls(self):
        from fractions import Fraction
        bound = fixture["bin_amplitude_envelopes"]
        self.assertEqual(bound(3, 4, [(0, 2, 3, 3), (1, 3, 1, 1)]),
                         ((2, 3), (0, 1), (0, 1)))
        half = Fraction(1, 2)
        self.assertEqual(bound(2, 1, [(0, 2, half, half), (0, 1, half, half)]),
                         ((half, half), (0, 0)))
        self.assertEqual(bound(1, 2, [(0, 1, 0, 2), (0, 1, 1, 1)]), ((1, 1),))
        self.assertEqual(bound(1, 0, []), ((0, 0),))

    def test_exhaustive_integer_coordinate_bounds(self):
        from itertools import product
        bound = fixture["bin_amplitude_envelopes"]
        traces = tuple(product(range(3), repeat=3))
        triples = ((0, 2), (1, 3), (0, 3))
        intervals = ((0, 0), (0, 2), (1, 1), (1, 3), (2, 2), (2, 4), (3, 3), (4, 5))
        cases = 0
        for bounds in product(intervals, repeat=len(triples)):
            apertures = [(*indices, *window) for indices, window in zip(triples, bounds)]
            worlds = [x for x in traces if all(lo <= sum(x[a:b]) <= hi for a, b, lo, hi in apertures)]
            if worlds:
                self.assertEqual(bound(3, 2, apertures),
                                 tuple((min(xs), max(xs)) for xs in zip(*worlds)))
            else:
                with self.assertRaisesRegex(ValueError, "inconsistent"):
                    bound(3, 2, apertures)
            cases += 1
        self.assertEqual(cases, 512)

    def test_manifest_entry_and_malformed(self):
        import json
        from pathlib import Path
        import subprocess
        import sys
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "manifest.json"
            cmd = [sys.executable, fixture["__file__"], "--grid-aperture-json", str(p)]
            p.write_text('{"bin_count":2,"amplitude_cap":2,"aperture_sums":[[0,2,"1/3","1/3"]]}')
            r = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(r.stdout), {
                "amplitude_bounds_by_bin": [["0", "1/3"], ["0", "1/3"]],
                "sharp_upper_grid_peak": "1/3",
            })
            for text in (
                '{"bin_count":true,"aperture_sums":[],"amplitude_cap":9}',
                '{"bin_count":2,"bin_count":3,"aperture_sums":[],"amplitude_cap":9}',
                '{"bin_count":2,"aperture_sums":[[0,1,1,0]],"amplitude_cap":9}',
                '{"bin_count":2,"aperture_sums":[[0,3,0,1]],"amplitude_cap":9}',
                '{"bin_count":2,"aperture_sums":[[0,1,0.0,2]],"amplitude_cap":9}',
                '{"bin_count":2,"aperture_sums":[[0,1,"1/0",2]],"amplitude_cap":9}',
            ):
                p.write_text(text)
                r = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(r.returncode, 2, text)
                self.assertFalse(r.stdout)


class JointMinimumPeakTests(TestCase):
    def test_joint_minimum_can_be_strictly_above_all_separate_lower_bounds(self):
        from fractions import Fraction
        apertures = [(0, 2, 3, 3)]
        bound = fixture["bin_amplitude_envelopes"]
        minimum = fixture["minimum_feasible_grid_peak"]
        self.assertEqual(bound(2, 3, apertures), ((0, 3), (0, 3)))
        self.assertEqual(minimum(2, 3, apertures),
                         (Fraction(3, 2), (Fraction(3, 2), Fraction(3, 2))))
        self.assertEqual(minimum(3, 4, [(0, 3, 1, 1)])[0], Fraction(1, 3))
        self.assertEqual(minimum(3, 0, [(0, 3, 0, 0)]), (0, (0, 0, 0)))

    def test_grid_oracle_using_scaled_integer_enumeration(self):
        from fractions import Fraction
        from itertools import product
        minimum = fixture["minimum_feasible_grid_peak"]
        spans = ((0, 2), (1, 3), (0, 3))
        # All source bounds are integral and a minimizing simple cycle has
        # at most three cap edges, so a denominator of 6 contains an attaining
        # witness for each optimum cap. Enumerate grid without graph logic.
        values = [Fraction(i, 6) for i in range(13)]
        worlds = sorted(product(values, repeat=3), key=max)
        intervals = ((0, 0), (0, 3), (1, 1), (1, 4), (2, 2), (3, 5))
        scenarios = 0
        for limits in product(intervals, repeat=3):
            constraints = [(*span, *limit) for span, limit in zip(spans, limits)]
            eligible = next((world for world in worlds
                             if all(lo <= sum(world[i:j]) <= hi
                                    for i,j,lo,hi in constraints)), None)
            if eligible is None:
                with self.assertRaisesRegex(ValueError, "inconsistent"):
                    minimum(3, 2, constraints)
            else:
                peak, witness = minimum(3, 2, constraints)
                self.assertEqual(peak, max(eligible))
                self.assertEqual(max(witness), peak)
                self.assertTrue(all(lo <= sum(witness[i:j]) <= hi
                                    for i,j,lo,hi in constraints))
            scenarios += 1
        self.assertEqual(scenarios, 216)

    def test_optional_cli_exact_valid_and_too_large(self):
        import json, subprocess, sys
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "aperture.json"
            args = [sys.executable, fixture["__file__"], "--grid-aperture-json", str(p),
                    "--minimize-grid-peak"]
            p.write_text('{"bin_count":2,"amplitude_cap":3,"aperture_sums":[[0,2,3,3]]}')
            r = subprocess.run(args, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(r.stdout)["sharp_lower_grid_peak"], "3/2")
            p.write_text('{"bin_count":33,"amplitude_cap":3,"aperture_sums":[]}')
            r = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertFalse(r.stdout)
