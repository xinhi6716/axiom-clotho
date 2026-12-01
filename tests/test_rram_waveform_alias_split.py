"""Synthetic-only regression tests for complete waveform fingerprint receipts."""
from itertools import combinations
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
try:
    from preflight_rram_group_split import UNITS, waveform_alias_support
finally:
    sys.path.pop(0)

ROSTER = "chip,address,lane,episode,condition\n"
FINGERPRINTS = "chip,address,lane,episode,waveform_sha256\n"


class WaveformAliasTest(unittest.TestCase):
    def cli(self, digest_rows, *, unit="cell"):
        with tempfile.TemporaryDirectory() as temp:
            config = (
                ("fit", ROSTER + "F,01,0,a,p\n"),
                ("calibration", ROSTER + "C,1,0,a,q\nC,1,0,b,q\n"),
                ("evaluation", ROSTER + "E,1,0,a,r\n"),
                ("fingerprints", FINGERPRINTS + "".join(digest_rows)),
            )
            files = {}
            for name, data in config:
                files[name] = Path(temp, name)
                files[name].write_text(data, encoding="utf-8")
            cmd = [sys.executable, str(TOOLS / "preflight_rram_group_split.py"),
                   "--fit-roster", str(files["fit"]), "--calibration-roster", str(files["calibration"]),
                   "--evaluation-roster", str(files["evaluation"]), "--disjoint-at", unit,
                   "--waveform-fingerprints", str(files["fingerprints"])]
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)

    def digests(self, *, valid=True):
        return [f"{chip},01,0,{episode},{digest * 64}\n"
                for chip, episode, digest in (("F", "a", "a"), ("C", "a", "a" if valid else "d"),
                                              ("C", "b", "b"), ("E", "a", "b" if valid else "e"))]

    def test_bridge_series_counts_without_exporting_identifiers(self):
        completed = self.cli(self.digests())
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertNotIn("a" * 64, completed.stdout)
        self.assertNotIn("b" * 64, completed.stdout)
        report = json.loads(completed.stdout)["declared_waveform_alias_support"]
        self.assertEqual(report["alias_components"], 1)
        pair = report["role_pairs"]["fit_vs_evaluation"]
        self.assertEqual(pair, {"direct_shared_waveform_digests": 0, "shared_alias_components": 1,
                                "right_rows_on_shared_alias_components": 1})
        # At episode depth the two calibration episodes no longer bridge.
        result = self.cli(self.digests(), unit="episode")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["declared_waveform_alias_support"]["role_pairs"]
                         ["fit_vs_evaluation"]["shared_alias_components"], 0)

    def test_disjoint_and_bad_receipts(self):
        good = self.digests(valid=False)
        completed = self.cli(good)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)["declared_waveform_alias_support"]
        self.assertEqual(report["declared_episodes_with_fingerprints"], 4)
        self.assertEqual(report["declared_groups"], 3)
        self.assertEqual(report["alias_components"], 3)
        self.assertTrue(report["all_alias_components_disjoint"])
        for bad in (good[:-1], good + [good[0]], good + [good[0].replace("F", "X", 1)],
                    [good[0].replace("a" * 64, "A" * 64), *good[1:]],
                    [good[0].strip() + ",0.5\n", *good[1:]]):
            with self.subTest(bad=bad):
                result = self.cli(bad)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("a" * 64, result.stderr)

    def test_oracle_one_row_at_a_time_graph(self):
        rng = Random(22102)
        roles = ("fit", "calibration", "evaluation")
        for _ in range(300):
            keys = [(str(chip), address, 0, str(episode)) for chip in range(5)
                    for address in range(2) for episode in range(2)]
            digests = {key: rng.randrange(17) for key in keys}
            splits = {name: [] for name in roles}
            for key in keys:
                splits[rng.choice(roles)].append(key)
            for unit, d in UNITS.items():
                graph = {}
                for key in keys:
                    seen = {key}
                    frontier = [key]
                    while frontier:
                        x = frontier.pop()
                        for y in keys:
                            if y not in seen and (x[:d] == y[:d] or digests[x] == digests[y]):
                                seen.add(y)
                                frontier.append(y)
                    graph[key] = frozenset(seen)
                report = waveform_alias_support(splits, digests, unit)
                self.assertEqual(report["alias_components"], len(set(graph.values())))
                for left, right in combinations(roles, 2):
                    a, b = splits[left], splits[right]
                    shared = {graph[key] for key in a} & {graph[key] for key in b}
                    observed = report["role_pairs"][left + "_vs_" + right]
                    self.assertEqual(observed["shared_alias_components"], len(shared))
                    self.assertEqual(observed["right_rows_on_shared_alias_components"],
                                     sum(graph[key] in shared for key in b))
                    self.assertEqual(observed["direct_shared_waveform_digests"],
                                     len({digests[key] for key in a} & {digests[key] for key in b}))


if __name__ == "__main__":
    unittest.main()
