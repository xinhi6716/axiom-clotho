from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_contingent_recovery import audit

def encode(x):
    return json.dumps(x).encode()

def run(policy, observation):
    a, b = map(encode, (policy, observation))
    return audit(a, sha256(a).hexdigest(), b, sha256(b).hexdigest())

def fixture():
    scenarios = {s: [] for s in ("A", "B", "C")}
    return dict(sources=["x"], targets={"t":["x"]}, scenarios=scenarios,
                actions={s.lower(): {"cost": 1, "restores": {q: ["x"] if q == s else []
                                                            for q in scenarios}}
                         for s in scenarios})

def independent(policy, scs):
    ok = []
    keys = sorted(policy["actions"])
    for n in range(len(keys)+1):
        for subset in combinations(keys, n):
            for scenario in scs:
                available = set(policy["scenarios"][scenario])
                for action in subset:
                    available.update(policy["actions"][action]["restores"][scenario])
                if not all(available.intersection(sources) for sources in policy["targets"].values()):
                    break
            else:
                ok.append((sum(policy["actions"][x]["cost"] for x in subset), n, subset))
    if not ok:
        return None, None, 0
    cost, _, witness = min(ok)
    return cost, list(witness), sum(x[0] == cost for x in ok)

class ContingentRecoveryTest(unittest.TestCase):
    def test_information_value_and_residual(self):
        p = fixture()
        r = run(p, {"AB":["A","B"], "C":["C"]})
        self.assertEqual([r[k] for k in ("fixed_worst_cost","observed_worst_cost",
                          "singleton_worst_cost")], [3,2,1])
        self.assertEqual((r["observation_savings_vs_fixed"],r["residual_cost_vs_singleton"]), (1,1))
        self.assertEqual(r["observation_classes"][0]["witness_action_ids"], ["a","b"])
        self.assertEqual(run(p, {"ABC":["A","B","C"]})["observation_savings_vs_fixed"], 0)
        self.assertEqual(run(p, {"a":["A"],"b":["B"],"c":["C"]})["residual_cost_vs_singleton"], 0)

    def test_impossible_is_not_zero_cost(self):
        p = fixture()
        p["actions"].pop("b")
        r = run(p, {"AB":["A","B"],"C":["C"]})
        self.assertEqual(r["decision"], "UNRECOVERABLE_SCENARIO")
        self.assertIsNone(r["observation_savings_vs_fixed"])
        self.assertEqual(r["observation_classes"][0]["unrecoverable_scenario_targets"],
                         [{"scenario":"B","target":"t"}])
        p["scenarios"]={k:["x"] for k in p["scenarios"]}
        self.assertEqual(run(p, {"all":["C","A","B"]})["observed_worst_cost"], 0)

    def test_exhaustive_subset_oracle(self):
        rng = Random(20416)
        S = ["x", "y", "z"]
        def choose():
            return [s for s in S if rng.random() < .4]
        for _ in range(800):
            p = dict(sources=S, targets={str(i): choose() for i in range(rng.randrange(1,5))},
                     scenarios={str(i): choose() for i in range(rng.randrange(1,6))})
            p["actions"] = {str(i): {"cost":rng.randrange(1,5),
                                    "restores": {s:choose() for s in p["scenarios"]}}
                            for i in range(rng.randrange(6))}
            classes = {}
            for sc in p["scenarios"]:
                classes.setdefault(str(rng.randrange(3)), []).append(sc)
            r = run(p, classes)
            self.assertEqual(r["fixed_worst_cost"], independent(p, p["scenarios"])[0])
            for name, v in (("observation_classes", classes), ("singleton_scenarios",
                            {k:[k] for k in p["scenarios"]})):
                costs = []
                for item in r[name]:
                    key = item["observation_class"]
                    a,b,c = independent(p, v[key])
                    self.assertEqual((item["minimum_cost"],item["witness_action_ids"],
                                      item["minimum_cost_plan_count"]), (a,b,c))
                    costs.append(a)
                k = "observed_worst_cost" if name == "observation_classes" else "singleton_worst_cost"
                self.assertEqual(r[k], None if None in costs else max(costs))

    def test_cli_and_external_pins(self):
        p = fixture()
        for obs in ({}, {"ABC":[]}, {"AB":["A","B"],"AC":["A","C"]},
                    {"AB":["A","B"]}, {"ABC":["A","B","d"]}, {"ABC":["A","B","C","C"]}):
            with self.assertRaises(ValueError):
                run(p, obs)
        a, b = encode(p), encode({"AB":["A","B"], "C":["C"]})
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d)/s for s in ("policy","observation")]
            for path, obj in zip(paths, (a,b)):
                path.write_bytes(obj)
            script = Path(__file__).resolve().parents[1]/"tools/audit_calibration_contingent_recovery.py"
            cmd = [sys.executable, str(script), *map(str,paths), "--expected-policy-sha256",
                   sha256(a).hexdigest(), "--expected-observation-sha256", sha256(b).hexdigest()]
            got = subprocess.run(cmd, capture_output=True)
            self.assertEqual(got.returncode, 0, got.stderr)
            self.assertEqual(json.loads(got.stdout)["observed_worst_cost"], 2)
            paths[1].write_bytes(b + b"\n")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
            dup = b'{"all":["A","B","C"],"all":["A","B","C"]}'
            with self.assertRaises(ValueError):
                audit(a, sha256(a).hexdigest(), dup, sha256(dup).hexdigest())
            p["actions"].pop("a")
            a = encode(p)
            paths[0].write_bytes(a)
            paths[1].write_bytes(b)
            cmd[-3] = sha256(a).hexdigest()
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)

if __name__ == "__main__":
    unittest.main()
