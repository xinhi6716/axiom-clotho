"""Exact transport certificates on tiny matched-mass tables, not physical pairing."""
from dataclasses import replace
from itertools import permutations
import unittest

from groupbench import quantity_contract as p


class PairingEnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.l, self.r = (2, 1), (1, 2)
        self.cost = ((0, 4), (3, 1))
        self.low = p.PairingCertificate(((1, 1), (0, 1)), (0, -3), (0, 4))
        self.high = p.PairingCertificate(((0, 2), (1, 0)), (0, 3), (0, 4))

    def test_matches_all_id_assignments_with_repeated_bins(self):
        costs = [sum(self.cost[i][j] for i, j in zip((0, 0, 1), ys))
                 for ys in permutations((0, 1, 1))]
        found = p.certify_pairing_envelope(self.l, self.r, self.cost, self.low, self.high)
        self.assertEqual(found, p.PairingEnvelope(3, min(costs), max(costs)))
        offset = -3
        changed = tuple(tuple(c + offset for c in r) for r in self.cost)
        low = replace(self.low, origin_potential=tuple(v+offset for v in self.low.origin_potential))
        high = replace(self.high, origin_potential=tuple(v+offset for v in self.high.origin_potential))
        self.assertEqual(p.certify_pairing_envelope(self.l, self.r, changed, low, high),
                         p.PairingEnvelope(3, -4, 2))

    def test_invariant_to_constraint_potential_gauge(self):
        low = replace(self.low, origin_potential=(12,9), endpoint_potential=(-12,-8))
        self.assertEqual(p.certify_pairing_envelope(self.l, self.r, self.cost, low, self.high).minimum, 5)

    def test_rejects_bad_primal_dual_and_shape(self):
        for low, high in (
            (replace(self.low, flow=((0, 2), (0, 1))), self.high),  # incorrect endpoints
            (replace(self.low, flow=((2, 0), (-1, 2))), self.high), # negative but correct marginals
            (replace(self.low, origin_potential=(1,-4)), self.high), # objective/dual violation
            (replace(self.low, endpoint_potential=(-1,4)), self.high), # feasible dual with gap
            (self.low, replace(self.high, endpoint_potential=(0,3))), # reverse inequality
            (replace(self.low, flow=((True,1),(0,1))), self.high),
            (replace(self.low, flow=((1,1,0),(0,1,0))), self.high),
            (None, self.high)):
            with self.subTest(low=low,high=high), self.assertRaises(ValueError):
                p.certify_pairing_envelope(self.l,self.r,self.cost,low,high)
        for counts in ((2,2),(2,0),(True,2),(2.0,1),(2,1,1)):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                p.certify_pairing_envelope(counts,self.r,self.cost,self.low,self.high)


class PairingEnvelopeCliTests(unittest.TestCase):
    def test_real_aliases_validate_integer_certificates(self):
        from dataclasses import asdict
        import json
        import os
        from pathlib import Path
        import subprocess
        import sys
        from tempfile import TemporaryDirectory
        from groupbench import cli

        lower = p.PairingCertificate(((1, 1), (0, 1)), (0, -3), (0, 4))
        upper = p.PairingCertificate(((0, 2), (1, 0)), (0, 3), (0, 4))
        valid = {"schema_version": 1, "origin_counts": [2, 1], "endpoint_counts": [1, 2],
                 "costs": [[0, 4], [3, 1]], "minimum": asdict(lower), "maximum": asdict(upper)}
        wrong = {**valid, "minimum": asdict(replace(lower, endpoint_potential=(-1, 4)))}
        fractional = {**valid, "costs": [[0, 4.0], [3, 1]]}
        with TemporaryDirectory() as work:
            root = Path(work)
            files = {"good.json": valid, "bad.json": wrong, "fraction.json": fractional}
            for name, doc in files.items():
                (root / name).write_text(json.dumps(doc), encoding="utf-8")
            before = {path.name: path.read_bytes() for path in root.iterdir()}
            env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]))
            for module, prefix in (("groupbench", ()), ("mlworkflow", ("tabular",))):
                with self.subTest(module=module):
                    def run(*args):
                        return subprocess.run([sys.executable, "-S", "-m", module, *prefix, *args],
                                              cwd=root, env=env, capture_output=True, text=True, timeout=15)
                    command = "certify-pairing-envelope"
                    passed = run(command, "good.json")
                    self.assertEqual((passed.returncode, passed.stderr), (0, ""), passed.stderr)
                    report = json.loads(passed.stdout)
                    self.assertEqual((report["pair_count"], report["minimum_exact"], report["maximum_exact"]),
                                     (3, "5", "11"))
                    self.assertNotIn("costs", report)
                    self.assertIs(report["measured_pairing_verified"], False)
                    self.assertIn(command, run("--help").stdout)
                    self.assertEqual(run("audit-physical-block-weights", "--help").returncode, 0)
                    for options in (("bad.json",), ("fraction.json",), ("good.json", "--unknown"), ()):
                        rejected = run(command, *options)
                        self.assertEqual((rejected.returncode, rejected.stdout), (2, ""))
                        self.assertNotIn("Traceback", rejected.stderr)
            self.assertEqual({path.name: path.read_bytes() for path in root.iterdir()}, before)
