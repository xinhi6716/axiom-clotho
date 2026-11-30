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
