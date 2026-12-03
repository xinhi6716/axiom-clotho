from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from test_audit_trace_provenance_scenarios import fixture, item, pin
from tools.audit_trace_world_counterfactual import audit, condition_worlds


NODES = "TXHP"
CLEAN = "DEFINITELY_CLEAN_IN_RETAINED_WORLDS"
POLLUTED = "DEFINITELY_POLLUTED_IN_RETAINED_WORLDS"
MIXED = "UNRESOLVED_MIXED_IN_RETAINED_WORLDS"


def fact(a, b, key, expected):
    return {"trace_pair": [a, b], "evidence": list(key), "present": expected}


def verdict(world, h):
    edges = [pair for members in world.values() for pair in combinations(members, 2)]
    seen = {"T"}
    while True:
        more = seen | {n for edge in edges if seen.intersection(edge) for n in edge}
        if more == seen:
            return h in seen
        seen = more


def satisfies(world, facts):
    for f in facts:
        endpoints = set(f["trace_pair"])
        if endpoints.issubset(world.get(tuple(f["evidence"]), ())) != f["present"]:
            return False
    return True


class TraceWorldCounterfactualTest(unittest.TestCase):
    def test_negative_evidence_resolves_one_held_trace_but_not_another(self):
        root, digest, device = ("root", "r"), ("digest", "d"), ("device", "ns", "d")
        worlds = {"A": {root: ["T", "H"]}, "B": {digest: ["T", "P"]}, "C": {device: ["P", "H"]}}
        report = condition_worlds(NODES, "T", "HP", worlds, [fact("H", "T", root, False)])
        self.assertEqual(report["retained_worlds"], ["B", "C"])
        h, p = report["held_traces"]
        self.assertEqual(h["classification"], CLEAN)
        self.assertEqual(h["minimum_certificate_observation_indices"], [0])
        self.assertEqual(p["classification"], MIXED)
        self.assertEqual(p["clean_witness_worlds"], ["C"])
        self.assertEqual(p["polluted_witness_worlds"], ["B"])
        self.assertIsNone(p["minimum_certificate_observation_indices"])

    def test_joint_fact_certificate_and_empty_unconditional_certificate(self):
        key, r, s = ("root", "r"), ("root", "s"), ("root", "t")
        worlds = {"A": {key: ["T", "H"], r: ["T", "X"]},
                  "B": {key: ["T", "H"], s: ["H", "X"]},
                  "C": {}}
        facts = [fact("T", "X", r, False), fact("X", "H", s, False)]
        h, p = condition_worlds(NODES, "T", "HP", worlds, facts)["held_traces"]
        self.assertEqual(h["minimum_certificate_observation_indices"], [0, 1])
        self.assertEqual(p["minimum_certificate_observation_indices"], [])

    def test_inconsistent_and_invalid_facts(self):
        key = ("root", "r")
        worlds = {"A": {key: ["T", "H"]}}
        for data, err in [
            ([fact("T", "H", key, False)], "contradict every"),
            ([fact("T", "H", key, True), fact("H", "T", key, False)], "duplicate or contradictory"),
            ([fact("T", "missing", key, False)], "pinned roster"),
            ([fact("T", "H", key, 1)], "invalid evidence"),
        ]:
            with self.assertRaisesRegex(ValueError, err):
                condition_worlds(NODES, "T", "HP", worlds, data)

    def test_exact_random_fixture_independent_exhaustive_subsets(self):
        rng = random.Random(4549)
        keys = [("root", str(i)) for i in range(6)]
        for _ in range(950):
            worlds = {str(i): {key: rng.sample(NODES, rng.randrange(len(NODES) + 1)) for key in keys}
                      for i in range(rng.randrange(1, 8))}
            actual = worlds[rng.choice(list(worlds))]
            facts = []
            for key in keys[:rng.randrange(7)]:
                a, b = rng.sample(NODES, 2)
                facts.append(fact(a, b, key, {a, b}.issubset(actual[key])))
            keep = {k for k, w in worlds.items() if satisfies(w, facts)}
            report = condition_worlds(NODES, "T", "HP", worlds, facts)
            self.assertEqual(report["retained_worlds"], sorted(keep))
            for row in report["held_traces"]:
                h = row["trace_id"]
                statuses = {k: verdict(w, h) for k, w in worlds.items()}
                polluted = {k for k in keep if statuses[k]}
                self.assertEqual(row["polluted_witness_worlds"], sorted(polluted))
                self.assertEqual(row["clean_witness_worlds"], sorted(keep - polluted))
                expected = POLLUTED if polluted == keep else MIXED if polluted else CLEAN
                self.assertEqual(row["classification"], expected)
                cert = None
                if expected != MIXED:
                    cert = next(list(indices) for m in range(len(facts) + 1)
                                for indices in combinations(range(len(facts)), m)
                                if all(statuses[k] == bool(polluted) for k, w in worlds.items()
                                       if satisfies(w, [facts[j] for j in indices])))
                self.assertEqual(row["minimum_certificate_observation_indices"], cert)

    def test_cli_reports_mixed_clean_and_rejects_tampering(self):
        split, policy = fixture()
        world = policy["0"]
        world["devices"] = item(world["devices"]["csv"].replace("test,C,ns,c", "test,C,ns,a"))
        specs = json.dumps(policy).encode()
        signed = json.dumps([fact("A", "C", ("device", "ns", "a"), False)]).encode()
        cmd = [sys.executable, str(Path(__file__).resolve().parents[1] /
                                     "tools/audit_trace_world_counterfactual.py"),
               "--training-split", "train", "--held-split", "test"]
        with tempfile.TemporaryDirectory() as d:
            for key, raw in [("splits", split), ("scenarios", specs), ("observations", b"[]")]:
                p = Path(d) / key
                p.write_bytes(raw)
                cmd.extend(["--" + key, str(p), "--" + key + "-sha256", pin(raw)])
            first = subprocess.run(cmd, capture_output=True)
            self.assertEqual(first.returncode, 1, first.stderr)
            self.assertEqual(json.loads(first.stdout)["held_traces"][0]["classification"], MIXED)
            p.write_bytes(signed)
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
            cmd[-1] = pin(signed)
            final = subprocess.run(cmd, capture_output=True)
            self.assertEqual(final.returncode, 0, final.stderr)
            self.assertEqual(json.loads(final.stdout), audit(
                split, pin(split), specs, pin(specs), signed, pin(signed), "train", "test"))
            self.assertEqual(json.loads(final.stdout)["retained_worlds"], ["1"])
