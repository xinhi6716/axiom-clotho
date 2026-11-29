from decimal import Decimal
from fractions import Fraction
import unittest

from groupbench.elapsed_lag_support import audit_physical_block_weights as audit


class PhysicalBlockWeightTests(unittest.TestCase):
    def test_fixed_group_mass_invariant_to_record_duplication(self):
        roster = [(str(i), name) for i,name in enumerate("abcd")]
        a = audit([("0", 7), ("1", 1), ("2", 1), ("3", 1)],
                  expected_roster=roster, maximum_block_share=Decimal("0.3333"))
        repeated = [(str(i), "a" if i < 7 else "bcd"[i-7]) for i in range(10)]
        b = audit([(i, 1) for i, _ in reversed(repeated)], expected_roster=repeated,
                  maximum_block_share=Decimal("0.3333"))
        self.assertEqual(a["n_rows"], 4)
        self.assertEqual(b["n_rows"], 10)
        for report in (a, b):
            self.assertEqual(report["n_positive_mass_blocks"], 4)
            self.assertEqual(report["maximum_block_share"], Fraction(7,10))
            self.assertEqual(report["sum_squared_block_shares"], Fraction(13,25))
            self.assertEqual(report["minimum_remaining_mass_fraction_after_one_loss"], Fraction(3,10))
            self.assertIs(report["within_declared_share_cap"], False)

    def test_exact_threshold_zero_mass_and_no_implicit_cap(self):
        roster = [("x", "opaque-A"), ("y", "opaque-B")]
        masses = [("x", 2), ("y", 0)]
        got = audit(masses, expected_roster=roster)
        self.assertIsNone(got["within_declared_share_cap"])
        self.assertEqual((got["n_declared_blocks"], got["n_positive_mass_blocks"]), (2, 1))
        self.assertNotIn("opaque", str(got))
        self.assertIs(audit(masses, expected_roster=roster, maximum_block_share=1)
                      ["within_declared_share_cap"], True)
        self.assertIs(audit(masses, expected_roster=roster,
                            maximum_block_share=Decimal("0.99999999999999999999"))
                      ["within_declared_share_cap"], False)

    def test_invalid_or_substituted_roster_rejected(self):
        roster = [("a", "x"), ("b", "y")]
        for rows in [[("a", 0), ("b", 0)], [("a", 1), ("c", 1)],
                     [("a", -1), ("b", 1)], [("a", 1), ("a", 1)],
                     [("a", True), ("b", 1)], [("a", 1)]]:
            with self.assertRaises(ValueError):
                audit(rows, expected_roster=roster)


class PhysicalBlockWeightsCliTests(unittest.TestCase):
    def test_aliases_audit_exact_mass_and_keep_zero_rows(self):
        import json
        import os
        from pathlib import Path
        import subprocess
        import sys
        from tempfile import TemporaryDirectory
        from groupbench import cli

        with TemporaryDirectory() as work:
            root = Path(work)
            files = {
                "weights": '{"schema_version":1,"rows":[["p1",0.7],["p2",0.3],["p3",0]],"maximum_block_share":0.6999999999999999999}',
                "roster": '{"schema_version":1,"associations":[["p1","private-a"],["p2","private-b"],["p3","private-c"]]}',
                "short": '{"schema_version":1,"rows":[["p1",0.7],["p2",0.3]],"maximum_block_share":null}',
            }
            for name, data in files.items():
                (root / name).write_text(data, encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]))
            for module, prefix in (("groupbench", ()), ("mlworkflow", ("tabular",))):
                with self.subTest(module=module):
                    def invoke(*args):
                        return subprocess.run([sys.executable, "-S", "-m", module, *prefix, *args],
                                              cwd=root, env=env, text=True, capture_output=True, timeout=15)
                    name = "audit-physical-block-weights"
                    output = invoke(name, "weights", "roster")
                    self.assertEqual((output.returncode, output.stderr), (0, ""), output.stderr)
                    parsed = json.loads(output.stdout)
                    self.assertEqual(parsed["maximum_block_share_exact"], "7/10")
                    self.assertEqual(parsed["sum_squared_block_shares_exact"], "29/50")
                    self.assertEqual(parsed["minimum_remaining_mass_fraction_after_one_loss_exact"], "3/10")
                    self.assertEqual((parsed["n_declared_blocks"], parsed["n_positive_mass_blocks"]), (3, 2))
                    self.assertIs(parsed["within_declared_share_cap"], False)
                    self.assertNotIn("private-", output.stdout)
                    self.assertIn(name, invoke("--help").stdout)
                    self.assertEqual(invoke("compare-release-count-shared-offset", "--help").returncode, 0)
                    for args in (("short", "roster"), ("weights", "roster", "--unsupported"), ()):
                        rejected = invoke(name, *args)
                        self.assertEqual((rejected.returncode, rejected.stdout), (2, ""))
                        self.assertNotIn("Traceback", rejected.stderr)
            self.assertEqual({p.name: p.read_text() for p in root.iterdir()}, files)
