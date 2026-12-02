import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.read_easyexpert_tagged import describe_structure


TOOL = Path(__file__).resolve().parents[1] / "tools/read_easyexpert_tagged.py"
DATA = """Data Name,Field,Response,Tail
Data Unit,V,A,s
Dimension1,8,7,3
Data Value,91.987,,0
Data Value,91.988,,1
Data Value,,71.123,2
Data Value,,71.124,
Data Value,91.989,71.125,
Data Value,,,
"""


class PairedCoverage(unittest.TestCase):
    def invoke(self, *flags, data=DATA):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "source.txt"
            path.write_text(data, encoding="utf-8")
            return subprocess.run([sys.executable, str(TOOL), str(path), "--delimiter", "comma",
                                   *flags], capture_output=True, text=True, timeout=10)

    def test_equal_marginals_hide_incomplete_pairs(self):
        p = self.invoke("--structure-only", "--coverage-runs", "--paired-coverage",
                        "Field", "Response", "--paired-coverage", "Field", "Tail")
        self.assertEqual(p.returncode, 0, p.stderr)
        out = json.loads(p.stdout)
        self.assertEqual([x["populated_rows"] for x in out["columns"]], [3, 3, 3])
        pair, tail = out["paired_coverage"]
        self.assertEqual(pair["presence_counts"],
                         {"left_only": 2, "right_only": 2, "both": 1, "neither": 1})
        self.assertEqual(pair["incomplete_pair_data_value_ordinal_runs"],
                         {"left_only": [[1, 2]], "right_only": [[3, 4]], "neither": [[6, 6]]})
        self.assertEqual(pair["common_declared_slots_without_rows"], 1)
        self.assertEqual(tail["presence_counts"],
                         {"left_only": 0, "right_only": 1, "both": 2, "neither": 0})
        self.assertEqual(tail["common_observed_rows"], 3)
        self.assertEqual(tail["common_declared_slots_without_rows"], 0)
        self.assertNotIn("91.987", p.stdout)
        self.assertNotIn("71.123", p.stdout)

    def test_undeclared_common_extent_is_unknown_and_default_report_is_unchanged(self):
        p = self.invoke("--structure-only", "--paired-coverage", "Field", "Response",
                        data=DATA.replace("8,7,3", ",7,3"))
        pair = json.loads(p.stdout)["paired_coverage"][0]
        self.assertEqual(pair["common_observed_rows"], 6)
        self.assertIsNone(pair["common_declared_slots_without_rows"])
        self.assertNotIn("incomplete_pair_data_value_ordinal_runs", pair)
        self.assertNotIn("paired_coverage", json.loads(self.invoke("--structure-only").stdout))

    def test_unknown_self_and_repeated_pairs_fail_closed(self):
        for flags in (
            ("--paired-coverage", "Field", "Tail"),
            ("--structure-only", "--paired-coverage", "Field", "unknown"),
            ("--structure-only", "--paired-coverage", "Field", "Field"),
            ("--structure-only", "--paired-coverage", "Tail", "Field",
             "--paired-coverage", "Field", "Tail"),
        ):
            with self.subTest(flags=flags):
                p = self.invoke(*flags)
                self.assertEqual((p.returncode, p.stdout), (2, ""))
                self.assertIn("--paired-coverage", p.stderr)

    def test_joint_counts_equal_explicit_set_partition(self):
        for left, right in itertools.product(range(32), repeat=2):
            a = {i for i in range(5) if left & (1 << i)}
            b = {i for i in range(5) if right & (1 << i)}
            archive = {
                "columns": [{"name": "a", "dimension1": 5}, {"name": "b", "dimension1": 5}],
                "preamble": [],
                "samples": [{"values": ["X" if i in a else " ", "0" if i in b else ""]}
                            for i in range(5)],
            }
            p = describe_structure(archive, include_coverage_runs=True,
                                   paired_coverage=[("a", "b")])["paired_coverage"][0]
            subsets = dict(both=a & b, neither=set(range(5)) - (a | b),
                           left_only=a - b, right_only=b - a)
            self.assertEqual(p["presence_counts"], {k: len(v) for k, v in subsets.items()})
            for kind, runs in p["incomplete_pair_data_value_ordinal_runs"].items():
                self.assertEqual({i - 1 for lo, hi in runs for i in range(lo, hi + 1)}, subsets[kind])
