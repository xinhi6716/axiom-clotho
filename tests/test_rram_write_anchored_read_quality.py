import csv
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.preflight_rram_read_quality import write_anchored_age_status

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ("ADC", "cycle")


class AnchoredReadQualityTests(unittest.TestCase):
    def test_compares_against_exact_quarter_grid_oracle(self):
        pairs = list(combinations_with_replacement(range(4), 2))
        windows = [(a, b) for a, b in pairs if a < b]
        # Testing anchors at every integer breakpoint and intervening
        # midpoint suffices for integer interval endpoints. At each such
        # anchor, quarter ticks include all breakpoints for each read time,
        # as well as an interior point between each pair of breakpoints.
        checked = 0
        for anchor, early, late, ea, la in product(pairs, windows, windows, pairs, pairs):
            outcomes = set()
            for w in range(4 * anchor[0], 4 * anchor[1] + 1, 2):
                def possible_truth(read, band):
                    return {4 * band[0] <= x - w <= 4 * band[1]
                            for x in range(4 * read[0], 4 * read[1])}

                outcomes.update(x and y for x in possible_truth(early, ea)
                                for y in possible_truth(late, la))
            if outcomes == {True}:
                expected = "within_both_bands"
            elif outcomes == {False}:
                expected = "jointly_impossible"
            else:
                expected = "ambiguous"
            self.assertEqual(write_anchored_age_status(
                (SOURCE, *anchor), (SOURCE, *early), (SOURCE, *late), ea, la), expected,
                (anchor, early, late, ea, la))
            checked += 1
        self.assertEqual(checked, 36000)

    def invoke(self, anchors, *extra, early_band=("5", "7"), late_band=("9", "11"), apertures=None):
        aperture_rows = [("p", "early", *SOURCE, 6, 7), ("p", "late", *SOURCE, 10, 11)]
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)

            def write(name, header, rows):
                path = d / name
                with path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(header)
                    writer.writerows(rows)
                return str(path)

            plan = write("plan", ("pair", "expected_range"), [("p", "range1")])
            quality = write("quality", ("pair", "role", "status", "range"),
                            [("p", role, "settled", "range1") for role in ("early", "late")])
            header = ("pair", "role", "clock", "epoch", "start_tick", "end_tick")
            aperture = write("aperture", header, aperture_rows if apertures is None else apertures)
            status = write("status", header + ("status",),
                           [(*row, "settled") for row in aperture_rows])
            anchor = write("anchor", ("pair", "clock", "epoch", "start_tick", "end_tick"), anchors)
            return subprocess.run([sys.executable, str(ROOT / "tools/preflight_rram_read_quality.py"),
                                   "--plan", plan, "--quality", quality, "--apertures", aperture,
                                   "--status-windows", status, "--write-anchors", anchor,
                                   "--write-early-age-band-ticks", *early_band,
                                   "--write-late-age-band-ticks", *late_band, *extra],
                                  text=True, capture_output=True, check=False)

    def test_robust_success_and_existing_delay_gate_still_applies(self):
        for anchors in ([("p", *SOURCE, 0, 0)], [("p", *SOURCE, 0, 1)]):
            result = self.invoke(anchors)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["pairs_matching_write_anchored_aperture_status"], 1)
        result = self.invoke(anchors, "--aperture-elapsed-band-ticks", "20", "21")
        self.assertEqual(result.returncode, 1)
        report = json.loads(result.stdout)
        self.assertEqual(report["pairs_matching_write_anchored_aperture_status"], 1)
        self.assertEqual(report["pairs_matching_within_elapsed_aperture_status"], 0)

    def test_shared_completion_is_stricter_than_independent_plausibility(self):
        r = self.invoke([("p", *SOURCE, 0, 6)], early_band=("5", "5"), late_band=("5", "5"))
        self.assertEqual(r.returncode, 1)
        self.assertEqual(json.loads(r.stdout)["pairs_by_write_anchored_age"]["jointly_impossible"], 1)
        r = self.invoke([("p", *SOURCE, 0, 6)], early_band=("5", "7"), late_band=("9", "11"))
        self.assertEqual(r.returncode, 1)
        self.assertEqual(json.loads(r.stdout)["pairs_by_write_anchored_age"]["ambiguous"], 1)

    def test_missing_or_incomparable_evidence_and_invalid_anchor_rejected(self):
        for anchors, apertures, reason in (
            ([], None, "missing_write_anchor"),
            ([("p", "ADC", "another_epoch", 0, 1)], None, "incomparable_timebases"),
            ([("p", *SOURCE, 0, 1)], [("p", "early", *SOURCE, 6, 7)], "missing_read_aperture"),
        ):
            r = self.invoke(anchors, apertures=apertures)
            self.assertEqual(r.returncode, 1)
            self.assertEqual(json.loads(r.stdout)["pairs_by_write_anchored_age"][reason], 1)
        for anchors in ([("p", *SOURCE, 3, 2)], [("another", *SOURCE, 0, 1)],
                        [("p", *SOURCE, 0, 1)] * 2):
            self.assertEqual(self.invoke(anchors).returncode, 2)
        self.assertEqual(self.invoke([("p", *SOURCE, 0, 1)], early_band=("7", "5")).returncode, 2)
