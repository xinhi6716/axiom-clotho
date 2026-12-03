from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
from itertools import combinations
import json
from pathlib import Path
from random import Random
import unittest
from unittest.mock import patch

from tools.audit_calibration_recovery_plan import audit, main


def encode(config):
    raw = json.dumps(config).encode()
    return raw, sha256(raw).hexdigest()


def solve(config):
    return audit(*encode(config))


def explicit(config):
    acts = sorted(config["actions"])
    solutions = []
    for n in range(len(acts) + 1):
        for combo in combinations(acts, n):
            for sc, initially in config["scenarios"].items():
                available = set(initially)
                for act in combo:
                    available.update(config["actions"][act]["restores"][sc])
                if any(available.isdisjoint(ts) for ts in config["targets"].values()):
                    break
            else:
                cost = sum(config["actions"][act]["cost"] for act in combo)
                solutions.append((cost, len(combo), combo))
    if not solutions:
        return None, 0, None
    best = min(solutions)
    return best[0], sum(x[0] == best[0] for x in solutions), list(best[2])


class RecoveryPlanTest(unittest.TestCase):
    def setUp(self):
        self.c = {
            "sources": ["a", "b"],
            "targets": {"T": ["a", "b"]},
            "scenarios": {"north": [], "south": []},
            "actions": {
                "north-local": {"cost": 1, "restores": {"north": ["a"], "south": []}},
                "south-local": {"cost": 1, "restores": {"north": [], "south": ["b"]}},
                "shared": {"cost": 2, "restores": {"north": ["b"], "south": ["a"]}},
            },
        }

    def test_scenario_local_optima_do_not_guarantee_a_fixed_plan(self):
        got = solve(self.c)
        self.assertEqual((got["minimum_cost"], got["minimum_cost_plan_count"]), (2, 2))
        self.assertEqual(got["witness_action_ids"], ["shared"])
        self.assertEqual(got["witness_support"], [
            {"scenario": "north", "target": "T", "action": "shared", "restored_source": "b"},
            {"scenario": "south", "target": "T", "action": "shared", "restored_source": "a"},
        ])

    def test_already_covered_and_unrepairable_remain_distinct(self):
        self.c["scenarios"] = {"north": ["a"], "south": ["b"]}
        got = solve(self.c)
        self.assertEqual((got["minimum_cost"], got["minimum_cost_plan_count"]), (0, 1))
        self.assertEqual(got["witness_action_ids"], [])
        self.c["targets"]["nominal-hole"] = []
        got = solve(self.c)
        self.assertEqual(got["decision"], "NO_FIXED_PLAN")
        self.assertEqual(got["targets_with_no_declared_support"], ["nominal-hole"])
        self.assertEqual(got["unrecoverable_scenario_targets"], [
            {"scenario": "north", "target": "nominal-hole"},
            {"scenario": "south", "target": "nominal-hole"},
        ])

    def test_pin_and_malformed_input(self):
        raw, pin = encode(self.c)
        with self.assertRaisesRegex(ValueError, "SHA"):
            audit(raw + b"\n", pin)
        for costs in (True, 0, 1.0, -2):
            self.c["actions"]["shared"]["cost"] = costs
            with self.assertRaisesRegex(ValueError, "cost"):
                solve(self.c)
        self.c["actions"]["shared"]["cost"] = 2
        self.c["actions"]["shared"]["restores"].pop("south")
        with self.assertRaisesRegex(ValueError, "roster"):
            solve(self.c)
        self.c["actions"]["shared"]["restores"]["south"] = ["missing"]
        with self.assertRaisesRegex(ValueError, "unknown"):
            solve(self.c)
        bad = b'{"sources":[],"sources":["a"],"targets":{},"scenarios":{},"actions":{}}'
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(bad, sha256(bad).hexdigest())

    def test_cli_statuses(self):
        def run(pin=None):
            raw, digest = encode(self.c)
            out, err = StringIO(), StringIO()
            with patch.object(Path, "open", return_value=BytesIO(raw)), \
                    redirect_stdout(out), redirect_stderr(err):
                code = main(["unused", "--expected-policy-sha256", pin or digest])
            return code, out.getvalue(), err.getvalue()

        code, out, err = run()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["minimum_cost"], 2)
        code, out, err = run("0" * 64)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("SHA-256", err)
        self.c["actions"].clear()
        code, out, err = run()
        self.assertEqual((code, err), (1, ""))
        self.assertEqual(json.loads(out)["decision"], "NO_FIXED_PLAN")

    def test_exhaustive_subset_oracle_for_random_pinned_policy(self):
        rng = Random(2901)

        def pick(ids, probability):
            return [a for a in ids if rng.random() < probability]

        for case in range(950):
            src = [f"s{i}" for i in range(rng.randint(1, 5))]
            sc = [f"e{i}" for i in range(rng.randint(1, 5))]
            c = {
                "sources": src,
                "targets": {f"t{i}": pick(src, .4) for i in range(rng.randint(1, 5))},
                "scenarios": {key: pick(src, .25) for key in sc},
                "actions": {
                    f"a{i}": {"cost": rng.randint(1, 5),
                              "restores": {key: pick(src, .35) for key in sc}}
                    for i in range(rng.randint(0, 7))
                },
            }
            got = solve(c)
            fields = ["minimum_cost", "minimum_cost_plan_count", "witness_action_ids"]
            self.assertEqual(tuple(got[k] for k in fields), explicit(c), case)
            if got["witness_support"] is not None:
                required = {(e, t) for e, init in c["scenarios"].items()
                            for t, allowed in c["targets"].items() if set(init).isdisjoint(allowed)}
                self.assertEqual({(d["scenario"], d["target"]) for d in got["witness_support"]},
                                 required, case)
                for witness in got["witness_support"]:
                    act = witness["action"]
                    self.assertIn(act, got["witness_action_ids"])
                    self.assertIn(witness["restored_source"], c["targets"][witness["target"]])
                    self.assertIn(witness["restored_source"],
                                  c["actions"][act]["restores"][witness["scenario"]])


if __name__ == "__main__":
    unittest.main()
