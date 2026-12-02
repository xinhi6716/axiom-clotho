"""Exact availability differences with one shared release-clock offset."""
from decimal import Decimal as D
from itertools import product
import unittest
from groupbench.elapsed_lag_support import compare_release_count_shared_offset as compare


def docs(rows):
    return ({"schema_version":1, "time_unit":"ticks", "rows":rows},
            {"schema_version":1,"associations":[r[:2] for r in rows]})


class SharedOffsetTests(unittest.TestCase):
    def test_identical_releases_uncertain_but_exactly_tied(self):
        x,r = docs([['a','g',2,2,2],['b','h',3,3,2]])
        out=compare(x,r,offset_bounds=(-2,2))
        self.assertEqual(out['concurrent_count_difference_bounds'],(0,0))
        self.assertEqual(out['n_rows'],2)

    def test_interior_signed_peaks_and_strict_cutoff(self):
        x,r=docs([['a','g',2,0,3],['b','g',0,3,3]])
        out=compare(x,r,offset_bounds=(0,4))
        self.assertEqual(out['concurrent_count_difference_bounds'],(-1,0))
        self.assertEqual(out['attaining_offsets'],(0,1))
        z=compare(x,r,offset_bounds=(3,3))
        self.assertEqual(z['concurrent_count_difference_bounds'],(0,0))

    def test_exact_independent_oracle_with_ties_and_fractional_probe_points(self):
        grid = [D(i)/2 for i in range(-4,7)]
        for ra, rb, ca, cb in product(range(3),repeat=4):
            rows=[['a','g',ra,ca,1],['b','h',rb,cb,2]]
            x,r=docs(rows)
            out=compare(x,r,offset_bounds=(-2,3))
            vals = {t:sum(int(c+t<cut)-int(a+t<cut) for _,_,a,c,cut in rows) for t in grid}
            self.assertEqual(out['concurrent_count_difference_bounds'],(min(vals.values()),max(vals.values())))
            for witness, extreme in zip(out['attaining_offsets'],out['concurrent_count_difference_bounds']):
                w = D(witness.numerator)/D(witness.denominator)
                self.assertEqual(vals[w],extreme)

    def test_pooled_tie_can_hide_opposing_groups(self):
        x, r = docs([["a", "g", 9, -9, 0], ["b", "h", -9, 9, 0],
                     ["c", "zero", 10, 10, 0]])
        plain = compare(x, r, offset_bounds=(0, 2))
        self.assertNotIn("group_direction_robustness_counts", plain)
        audited = compare(x, r, offset_bounds=(0, 2), group_robustness=True)
        self.assertEqual(audited.pop("group_direction_robustness_counts"), {
            "always_candidate_more": 1, "always_reference_more": 1,
            "always_tied": 1, "candidate_more_or_tied": 0,
            "reference_more_or_tied": 0, "both_directions_possible": 0,
        })
        self.assertEqual(audited, plain)
        self.assertEqual(plain["concurrent_count_difference_bounds"], (0, 0))

    def test_group_bounds_oracle_including_tied_transitions_and_closed_domain(self):
        from collections import Counter
        from random import Random
        rng = Random(120201)
        outcomes = set()
        for _ in range(240):
            rows = [[str(i), str(i % 6), *rng.choices(range(-4, 6), k=3)]
                    for i in range(1, 41)]
            low = rng.randrange(-4, 3)
            high = rng.randrange(low, 5)
            schedule, roster = docs(rows)
            actual = compare(schedule, roster, offset_bounds=(low, high), group_robustness=True)
            expected = Counter()
            for group in set(row[1] for row in rows):
                subset = [row for row in rows if row[1] == group]
                signs = set()
                for tick in range(low, high + 1):
                    delta = sum((c + tick < cut) - (r + tick < cut) for _, _, r, c, cut in subset)
                    signs.add((delta > 0) - (delta < 0))
                names = {frozenset([1]): "always_candidate_more",
                         frozenset([-1]): "always_reference_more",
                         frozenset([0]): "always_tied",
                         frozenset([0, 1]): "candidate_more_or_tied",
                         frozenset([-1, 0]): "reference_more_or_tied"}
                expected[names.get(frozenset(signs), "both_directions_possible")] += 1
                outcomes.update(expected)
            self.assertEqual(Counter(actual["group_direction_robustness_counts"]), expected)
        self.assertEqual(len(outcomes), 6)

    def test_missing_duplicate_nonphysical_booleans_or_bad_offset_rejected(self):
        x,r=docs([['a','g',0,0,0]])
        for limits in ((2,1),(True,1),(0,None),(-1,),()):
            with self.assertRaises(ValueError):
                compare(x,r,offset_bounds=limits)
        for a in ([['a','g',0,0,float('inf')]],x['rows']*2,[['other','g',0,0,0]],[['a','x',0,0,0]]):
            with self.assertRaises(ValueError):
                compare(dict(x,rows=a),r,offset_bounds=(0,1))


class SharedOffsetCliTests(unittest.TestCase):
    def test_real_aliases_exact_witnesses_and_bound_contract(self):
        import json
        import os
        from pathlib import Path
        import subprocess
        import sys
        from tempfile import TemporaryDirectory
        from groupbench import cli

        with TemporaryDirectory() as work:
            root = Path(work)
            schedule, roster = docs([["private-a", "private-g", 2, 0, 3],
                                     ["private-b", "private-g", 0, 3, 3]])
            bounds = {"schema_version": 1, "time_unit": "ticks", "offset_bounds": [0, 4]}
            for name, value in (("schedule", schedule), ("roster", roster), ("bounds", bounds),
                                ("wrong-unit", {**bounds, "time_unit": "seconds"}),
                                ("invalid", {**bounds, "offset_bounds": [4, 0]})):
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            before = {path: path.read_bytes() for path in root.iterdir()}
            env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]))
            for module, prefix in (("groupbench", ()), ("mlworkflow", ("tabular",))):
                with self.subTest(module=module):
                    def run(*args):
                        return subprocess.run([sys.executable, "-S", "-m", module, *prefix, *args],
                                              cwd=root, env=env, text=True, capture_output=True, timeout=15)
                    cmd = "compare-release-count-shared-offset"
                    ok = run(cmd, "schedule", "roster", "bounds")
                    self.assertEqual((ok.returncode, ok.stderr), (0, ""), ok.stderr)
                    report = json.loads(ok.stdout)
                    self.assertEqual(report["concurrent_count_difference_bounds"], [-1, 0])
                    self.assertEqual(report["attaining_offsets_exact"], ["0", "1"])
                    self.assertNotIn("private-", ok.stdout)
                    grouped = run(cmd, "schedule", "roster", "bounds", "--group-robustness")
                    self.assertEqual((grouped.returncode, grouped.stderr), (0, ""))
                    grouped_report = json.loads(grouped.stdout)
                    self.assertEqual(grouped_report.pop("group_direction_robustness_counts")
                                     ["reference_more_or_tied"], 1)
                    self.assertEqual(grouped_report, report)
                    self.assertNotIn("private-", grouped.stdout)
                    self.assertIn(cmd, run("--help").stdout)
                    self.assertEqual(run("compare-control-availability", "--help").returncode, 0)
                    for args in (("schedule", "roster", "wrong-unit"), ("schedule", "roster", "invalid"),
                                 ("schedule", "roster", "bounds", "--unsupported"), ()):
                        failed = run(cmd, *args)
                        self.assertEqual((failed.returncode, failed.stdout), (2, ""))
                        self.assertNotIn("Traceback", failed.stderr)
            self.assertEqual({path: path.read_bytes() for path in root.iterdir()}, before)


class PinnedReleaseEvidenceTests(unittest.TestCase):
    def test_both_cli_aliases_reject_replaced_roles_and_partial_pins(self):
        from hashlib import sha256
        import json
        import os
        from pathlib import Path
        import subprocess
        import sys
        from tempfile import TemporaryDirectory
        from groupbench import cli

        with TemporaryDirectory() as work:
            root = Path(work)
            schedule, roster = docs([["id", "g", 8, 1, 3]])
            bounds = {"schema_version": 1, "time_unit": "ticks", "offset_bounds": [0, 0]}
            roles = ("schedule", "roster", "bounds")
            input_bytes = {role: (json.dumps(document) + "\r\n").encode("utf-8") for role, document
                           in zip(roles, (schedule, roster, bounds))}
            for role, raw in input_bytes.items():
                (root / role).write_bytes(raw)
            hashes = {role: sha256(raw).hexdigest() for role, raw in input_bytes.items()}
            pins = [arg for role in roles for arg in ("--" + role + "-sha256", hashes[role])]
            env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]))
            for module, prefix in (("groupbench", ()), ("mlworkflow", ("tabular",))):
                def run(*opts):
                    return subprocess.run([sys.executable, "-S", "-m", module, *prefix,
                                           "compare-release-count-shared-offset", *roles, *opts],
                                          cwd=root, env=env, text=True,
                                          capture_output=True, timeout=15)

                old = run()
                pinned = run(*pins)
                self.assertEqual((old.returncode, pinned.returncode), (0, 0), pinned.stderr)
                report = json.loads(pinned.stdout)
                self.assertEqual(report.pop("input_sha256"), hashes)
                self.assertEqual(report, json.loads(old.stdout))
                self.assertEqual((run(*pins[:2]).returncode, run(*pins[:2]).stdout), (2, ""))
                for role in roles:
                    with self.subTest(module=module, role=role):
                        p = root / role
                        raw = input_bytes[role]
                        replacement = (raw.replace(b'8, 1, 3', b'8, 8, 3')
                                       if role == "schedule" else raw.replace(b"\r\n", b"\n"))
                        self.assertNotEqual(replacement, raw)
                        p.write_bytes(replacement)
                        unpinned = run()
                        self.assertEqual(unpinned.returncode, 0)
                        if role == "schedule":
                            self.assertEqual(json.loads(unpinned.stdout)["concurrent_count_difference_bounds"], [0, 0])
                        rejected = run(*pins)
                        self.assertEqual((rejected.returncode, rejected.stdout), (2, ""))
                        self.assertNotIn(str(root), rejected.stderr)
                        p.write_bytes(raw)
