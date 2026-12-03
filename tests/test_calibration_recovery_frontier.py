import hashlib
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_recovery_frontier import audit


def audit_doc(doc):
    raw = json.dumps(doc, separators=(",", ":")).encode()
    return audit(raw, hashlib.sha256(raw).hexdigest())


def oracle(doc):
    feasible = []
    for n in range(len(doc["actions"]) + 1):
        for subset in itertools.combinations(sorted(doc["actions"]), n):
            avail = {sc: set(s) for sc, s in doc["scenarios"].items()}
            for a in subset:
                for sc, sources in doc["actions"][a]["restores"].items():
                    avail[sc].update(sources)
            if all(avail[sc].intersection(support) for sc in avail for support in doc["targets"].values()):
                feasible.append((n, sum(doc["actions"][a]["cost"] for a in subset), subset))
    groups = {}
    for n, cost, selected in feasible:
        groups.setdefault((n, cost), []).append(selected)
    return [(n, cost, len(groups[n, cost]), list(min(groups[n, cost])))
            for n, cost in sorted(groups)
            if not any(a <= n and b <= cost and (a, b) != (n, cost) for a, b in groups)]


def project(report):
    return [(p["action_count"], p["cost"], p["point_plan_count"], p["witness_action_ids"])
            for p in report["frontier"]]


class RecoveryFrontierTests(unittest.TestCase):
    def test_action_count_vs_cost_and_tied_witnesses(self):
        doc = {
            "sources": ["p", "q"],
            "targets": {"left": ["p"], "right": ["q"]},
            "scenarios": {"out": [], "up": ["p", "q"]},
            "actions": {
                "both": {"cost": 5, "restores": {"out": ["p", "q"], "up": []}},
                "p1": {"cost": 1, "restores": {"out": ["p"], "up": []}},
                "p2": {"cost": 1, "restores": {"out": ["p"], "up": []}},
                "q": {"cost": 1, "restores": {"out": ["q"], "up": []}},
                "dominated": {"cost": 6, "restores": {"out": ["p", "q"], "up": []}},
            },
        }
        out = audit_doc(doc)
        self.assertEqual(project(out), [(1, 5, 1, ["both"]), (2, 2, 2, ["p1", "q"])])
        self.assertEqual(out["frontier"][1]["witness_support"], [
            {"scenario": "out", "target": "left", "action": "p1", "restored_source": "p"},
            {"scenario": "out", "target": "right", "action": "q", "restored_source": "q"},
        ])

    def test_zero_and_impossible(self):
        doc = {"sources": ["s"], "targets": {"t": ["s"]},
               "scenarios": {"ok": ["s"]}, "actions": {}}
        self.assertEqual(project(audit_doc(doc)), [(0, 0, 1, [])])
        doc["scenarios"]["ok"].clear()
        got = audit_doc(doc)
        self.assertEqual(got["frontier"], [])
        self.assertEqual(got["unrecoverable_scenario_targets"], [{"scenario": "ok", "target": "t"}])

    def test_independent_subset_frontier_differential(self):
        rng = random.Random(43103)
        for _ in range(1100):
            sources = ["s0", "s1", "s2", "s3"]

            def support():
                return [s for s in sources if rng.randrange(5) < 2]

            scenarios = {f"g{i}": support() for i in range(rng.randrange(1, 4))}
            doc = {
                "sources": sources,
                "scenarios": scenarios,
                "targets": {f"t{i}": support() for i in range(rng.randrange(1, 4))},
                "actions": {f"a{i}": {"cost": rng.randrange(1, 6),
                                     "restores": {sc: support() for sc in scenarios}}
                            for i in range(rng.randrange(8))},
            }
            got = audit_doc(doc)
            self.assertEqual(project(got), oracle(doc))
            for point in got["frontier"]:
                for atom in point["witness_support"]:
                    sc, key, t, s = (atom[x] for x in ("scenario", "action", "target", "restored_source"))
                    self.assertIn(key, point["witness_action_ids"])
                    self.assertIn(s, doc["targets"][t])
                    self.assertIn(s, doc["actions"][key]["restores"][sc])

    def test_cli_pins_and_exit_status(self):
        cli = Path(__file__).resolve().parents[1] / "tools/audit_calibration_recovery_frontier.py"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            for safe, code in [(["s"], 0), ([], 1)]:
                raw = json.dumps({"sources": ["s"], "targets": {"x": ["s"]},
                                  "scenarios": {"a": safe}, "actions": {}}).encode()
                path.write_bytes(raw)
                pin = hashlib.sha256(raw).hexdigest()
                cmd = [sys.executable, str(cli), str(path), "--expected-policy-sha256"]
                got = subprocess.run(cmd + [pin], capture_output=True)
                self.assertEqual(got.returncode, code, got.stderr)
                self.assertEqual(project(json.loads(got.stdout)), [(0, 0, 1, [])] if safe else [])
                self.assertEqual(subprocess.run(cmd + ["0" * 64], capture_output=True).returncode, 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            raw = b'{"sources":[],"sources":[]}'
            audit(raw, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    unittest.main()
