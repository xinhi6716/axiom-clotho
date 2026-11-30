from pathlib import Path
from runpy import run_path
from unittest import TestCase

fixture = run_path(str(Path(__file__).resolve().parents[1] / "examples"
                       / "paired-waveform-energy" / "run.py"))


class PairedWaveformEnergyTests(TestCase):
    def test_same_marginals_opposite_reference_order(self):
        a, b = fixture["demonstrate"]().values()
        self.assertEqual(a["product_of_channel_means_times_duration"], "8")
        self.assertEqual(b["product_of_channel_means_times_duration"], "8")
        self.assertEqual((a["paired_energy"], b["paired_energy"]), (10, 6))
        self.assertEqual((a["contrast_to_fixed_reference"], b["contrast_to_fixed_reference"]), (3, -1))

    def test_zip_cannot_silently_truncate_misaligned_channels(self):
        with self.assertRaisesRegex(ValueError, "common bin grid"):
            fixture["energy"]((1, 3), (1,))

    def test_signed_exact_bounds_match_every_permutation(self):
        from fractions import Fraction
        from itertools import permutations, product

        bound = fixture["unpaired_energy_interval"]
        values = (-2, 0, 3)
        duration = Fraction(2, 7)
        checked = 0
        for size in range(1, 5):
            currents = list(product(values, repeat=size))
            for voltage in product(values, repeat=size):
                for current in currents:
                    energies = [duration * sum(v * i for v, i in zip(voltage, order))
                                for order in set(permutations(current))]
                    self.assertEqual(bound(voltage, current, bin_duration=duration),
                                     (min(energies), max(energies)))
                    checked += 1
        self.assertEqual(checked, 7380)

    def test_fixed_reference_strict_boundaries(self):
        report = fixture["unpaired_report"]
        for reference, expected in [(5, "strictly_above"), (6, "strict_ranking_not_identified"),
                                    (7, "strict_ranking_not_identified"),
                                    (10, "strict_ranking_not_identified"), (11, "strictly_below")]:
            self.assertEqual(report((1, 3), (1, 3), bin_duration=1, reference=reference)
                             ["ranking_against_fixed_reference"], expected)
        self.assertEqual(report((-1, -1), (1, 3), bin_duration=1, reference=-4)
                         ["ranking_against_fixed_reference"], "exact_tie")

    def test_cli_uses_exact_decimals_and_rejects_partial_marginals(self):
        import json
        import subprocess
        import sys

        command = [sys.executable, fixture["__file__"]]
        result = subprocess.run(command + ["--voltage=-1.5,2", "--current=1,3",
                                           "--bin-duration", "1/10", "--reference-energy", "1/2"],
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), {
            "signed_energy_lower": "-1/4", "signed_energy_upper": "9/20",
            "contrast_lower": "-3/4", "contrast_upper": "-1/20",
            "ranking_against_fixed_reference": "strictly_below",
        })
        for bad in (["--voltage=1,3"], ["--voltage=1,3", "--current=1",
                                            "--bin-duration", "1"],
                    ["--voltage=1", "--current=1", "--bin-duration", "0"],
                    ["--voltage=1,1/0", "--current=1,2", "--bin-duration", "1"]):
            result = subprocess.run(command + bad, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)

    def test_trusted_blocks_can_identify_sign_lost_by_pooling(self):
        blocks = [("early", (1, 2), (1, 2), 1), ("late", (4, 5), (4, 5), 1)]
        report = fixture["frozen_block_report"](blocks, reference=40)
        self.assertEqual((report["signed_energy_lower"], report["signed_energy_upper"]),
                         ("44", "46"))
        self.assertEqual(report["ranking_against_fixed_reference"], "strictly_above")
        self.assertEqual(fixture["unpaired_energy_interval"]((1, 2, 4, 5), (1, 2, 4, 5)),
                         (26, 46))

    def test_block_extrema_attained_over_independent_permutations(self):
        from fractions import Fraction
        from itertools import permutations, product

        checked = 0
        v_options = tuple(product((-2, 0, 3), repeat=2))
        for a, b, c, d in product(v_options, repeat=4):
            blocks = [("a", a, b, Fraction(2, 3)), ("b", c, d, Fraction(1, 7))]
            worlds = [sum(dt * sum(x * y for x, y in zip(row[1], order))
                          for row, order, dt in zip(blocks, orders, (Fraction(2, 3), Fraction(1, 7))))
                      for orders in product(permutations(b), permutations(d))]
            report = fixture["frozen_block_report"](blocks)
            self.assertEqual((Fraction(report["signed_energy_lower"]),
                              Fraction(report["signed_energy_upper"])), (min(worlds), max(worlds)))
            checked += 1
        self.assertEqual(checked, 6561)

    def test_frozen_block_cli_strict_manifest(self):
        import json
        import subprocess
        import sys
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "blocks.json"
            command = [sys.executable, fixture["__file__"], "--frozen-blocks-json", str(path)]
            path.write_text('[{"id":"early","voltage":[-1,2],"current":[0.25,"1/3"],'
                            '"bin_duration":"3/2"}]')
            good = subprocess.run(command, check=True, capture_output=True, text=True)
            result = json.loads(good.stdout)
            self.assertEqual((result["signed_energy_lower"], result["signed_energy_upper"]),
                             ("1/4", "5/8"))
            valid = {"id": "a", "voltage": [1], "current": [2], "bin_duration": 1}
            for invalid in (
                "[]", "{}", '[{"id":"a","id":"b"}]',
                json.dumps([valid, valid]), json.dumps([{**valid, "current": []}]),
                json.dumps([{**valid, "bin_duration": True}]),
                json.dumps([{**valid, "current": [float("nan")]}]),
                json.dumps([{**valid, "current": ["1/0"]}]),
                json.dumps([{**valid, "current": ["1e999999999"]}]),
                '[{"id":"a","voltage":[1],"current":[1e999999999],"bin_duration":1}]',
                json.dumps([{**valid, "id": " a"}]), json.dumps([{**valid, "phase": "e"}]),
            ):
                with self.subTest(invalid=invalid):
                    path.write_text(invalid)
                    bad = subprocess.run(command, capture_output=True, text=True)
                    self.assertEqual(bad.returncode, 2)
                    self.assertFalse(bad.stdout)
            path.write_text(json.dumps([valid]))
            mixed = subprocess.run(command + ["--voltage=1"], capture_output=True, text=True)
            self.assertEqual(mixed.returncode, 2)
            self.assertFalse(mixed.stdout)
