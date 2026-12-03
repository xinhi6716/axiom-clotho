from hashlib import sha256
from itertools import combinations
import json
import random
import unittest

from tools.audit_calibration_recovery_regret import audit


def inputs(policy, worlds):
    a, b = (json.dumps(x).encode() for x in (policy, worlds))
    return a, sha256(a).hexdigest(), b, sha256(b).hexdigest()


def fixture():
    return {
        "sources": ["S"], "targets": {"T": ["S"]},
        "scenarios": {"left": [], "right": []},
        "actions": {
            a: {"cost": 100, "restores": {"left": ["S"], "right": ["S"]}}
            for a in ("A", "B")
        },
    }


class RecoveryRegretTest(unittest.TestCase):
    def test_distinct_objectives_same_world_comparison(self):
        result = audit(*inputs(fixture(), {"good": {"A": 8, "B": 1}, "bad": {"A": 8, "B": 10}}))
        a, b = (result[k] for k in ("minimax_cost", "minimax_regret"))
        self.assertEqual((a["objective"], a["witness_action_ids"]), (8, ["A"]))
        self.assertEqual((b["objective"], b["witness_action_ids"]), (2, ["B"]))
        self.assertEqual(b["attaining_worlds"], ["bad"])

    def test_infeasible_empty_and_invalid_pins(self):
        p = fixture()
        p["actions"].clear()
        fields = inputs(p, {"W": {}})
        report = audit(*fields)
        self.assertEqual(report["decision"], "NO_FIXED_PLAN")
        self.assertIsNone(report["minimax_regret"])
        p["scenarios"] = {"left": ["S"]}
        report = audit(*inputs(p, {"W": {}}))
        self.assertEqual(report["minimax_regret"]["witness_action_ids"], [])
        self.assertEqual(report["minimax_cost"]["optimal_plan_count"], 1)
        with self.assertRaises(ValueError):
            audit(*fields[:3], "0" * 64)
        for bad in ({}, {"W": {"A": 1}}, {"W": {"A": 1, "B": True}}):
            with self.assertRaises(ValueError):
                audit(*inputs(fixture(), bad))

    def test_randomized_direct_subsets(self):
        rng = random.Random(44102)
        sources, scenarios = list("XYZ"), list("abc")
        for _ in range(1000):
            def source_subset():
                return [s for s in sources if rng.randrange(3) == 0]
            ids = list("ABCDEF")[:rng.randrange(7)]
            p = {"sources": sources,
                 "targets": {t: source_subset() for t in "uv"},
                 "scenarios": {s: source_subset() for s in scenarios},
                 "actions": {a: {"cost": rng.randint(1, 5),
                                 "restores": {s: source_subset() for s in scenarios}}
                             for a in ids}}
            worlds = {w: {a: rng.randint(1, 6) for a in ids} for w in "jkl"}
            result = audit(*inputs(p, worlds))
            feasible = {}
            for count in range(len(ids)+1):
                for plan in combinations(ids, count):
                    if all(
                        set(support) & set(p["scenarios"][s]).union(
                            *(p["actions"][a]["restores"][s] for a in plan))
                        for s in scenarios for support in p["targets"].values()
                    ):
                        feasible[plan] = tuple(sum(cost[a] for a in plan) for cost in worlds.values())
            if not feasible:
                self.assertEqual(result["decision"], "NO_FIXED_PLAN")
                continue
            oracle = [min(v[i] for v in feasible.values()) for i in range(3)]
            self.assertEqual([x["cost"] for x in result["worldwise_best_fixed_plans"]], oracle)
            for key in ("minimax_cost", "minimax_regret"):
                scores = {plan: max(
                    x if key == "minimax_cost" else x-y for x, y in zip(v, oracle))
                    for plan, v in feasible.items()}
                best = min(scores.values())
                winners = [plan for plan, v in scores.items() if v == best]
                actual = result[key]
                self.assertEqual((actual["objective"], actual["optimal_plan_count"]), (best, len(winners)))
                self.assertEqual(tuple(actual["witness_action_ids"]), min(winners, key=lambda p: (len(p), p)))

    def test_cli_valid_pins_and_wrong_roster(self):
        import subprocess
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        script = Path(__file__).resolve().parents[1] / "tools/audit_calibration_recovery_regret.py"
        src, h, cost, k = inputs(fixture(), {"W": {"A": 2, "B": 3}})
        with TemporaryDirectory() as td:
            a, b = Path(td) / "p.json", Path(td) / "c.json"
            a.write_bytes(src)
            b.write_bytes(cost)
            cmd = [sys.executable, str(script), str(a), str(b), "--expected-policy-sha256", h,
                   "--expected-cost-sha256"]
            good = subprocess.run(cmd + [k], capture_output=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["minimax_regret"]["objective"], 0)
            self.assertEqual(subprocess.run(cmd + ["0"*64], capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
