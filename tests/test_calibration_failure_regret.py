import hashlib
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_failure_regret import audit


def check(cost, *covers, successful=True):
    return dict(cost=cost, covers=list(covers), successful=successful)


def payload(doc):
    raw = json.dumps(doc).encode()
    return raw, hashlib.sha256(raw).hexdigest()


def example():
    return dict(targets=["d"], worlds={
        "one": {"A": check(2, "d"), "B": check(4, successful=False), "C": check(9, "d")},
        "two": {"A": check(3, successful=False), "B": check(1, "d"), "C": check(9, "d")},
    })


class CalibrationFailureRegretTest(unittest.TestCase):
    def test_prepayment_for_failed_checks_changes_regret(self):
        out = audit(*payload(example()))
        self.assertEqual(out["minimax_regret"], 4)
        self.assertEqual(out["witness_checks"], ["A", "B"])
        self.assertEqual(out["witness_regrets"], {"one": 4, "two": 3})
        self.assertEqual(out["binding_worlds"], ["one"])
        self.assertEqual(out["same_world_success_only_benchmark"], {
            "one": {"minimum_cost": 2, "witness_checks": ["A"]},
            "two": {"minimum_cost": 1, "witness_checks": ["B"]},
        })

    def test_zero_cost_failures_never_enter_hindsight_and_ties_count(self):
        doc = example()
        doc["worlds"] = {"w": {
            "A": check(0, successful=False), "B": check(0, "d"), "C": check(0, "d")
        }}
        out = audit(*payload(doc))
        self.assertEqual(out["robust_plan_count"], 6)
        self.assertEqual(out["regret_optimal_count"], 6)
        self.assertEqual(out["witness_checks"], ["B"])
        self.assertEqual(out["same_world_success_only_benchmark"]["w"]["witness_checks"], ["B"])

    def test_world_uncoverable_has_no_regret_number(self):
        doc = example()
        doc["worlds"]["one"]["A"] = check(0, successful=False)
        doc["worlds"]["one"]["C"] = check(0, successful=False)
        out = audit(*payload(doc))
        self.assertEqual(out["decision"], "WORLD_UNCOVERABLE")
        self.assertIsNone(out["minimax_regret"])
        self.assertEqual(out["same_world_success_only_benchmark"]["one"]["uncovered_targets"], ["d"])

    def test_reject_incomplete_or_malformed_model(self):
        bad = [
            check(True, "d"), check(1.0, "d"), check(-1, "d"), check(0, "z"),
            check(0, "d", successful=False), check(0, "d", "d"),
            check(0, "d", successful=1),
        ]
        for row in bad:
            doc = example()
            doc["worlds"]["one"]["A"] = row
            with self.subTest(row=row), self.assertRaises(ValueError):
                audit(*payload(doc))
        doc = example()
        del doc["worlds"]["one"]["A"]
        with self.assertRaisesRegex(ValueError, "identical"):
            audit(*payload(doc))
        with self.assertRaisesRegex(ValueError, "pin"):
            audit(payload(example())[0], "0" * 64)
        duplicate = b'{"targets":["d"],"targets":["d"],"worlds":{}}'
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(duplicate, hashlib.sha256(duplicate).hexdigest())

    def test_cli_statuses(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_calibration_failure_regret.py"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td, "doc.json")

            def run(doc, bad_pin=False):
                raw, pin = payload(doc)
                path.write_bytes(raw)
                return subprocess.run([sys.executable, str(script), str(path),
                                       "--expected-policy-sha256", "0" * 64 if bad_pin else pin],
                                      text=True, capture_output=True)

            proc = run(example())
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["minimax_regret"], 4)
            proc = run(dict(targets=["d"], worlds={"w": {}}))
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["decision"], "WORLD_UNCOVERABLE")
            self.assertEqual(run(example(), True).returncode, 2)

    def test_seeded_independent_set_enumeration(self):
        rng = random.Random(905)
        for _ in range(700):
            targets = {"a", "b", "c"}
            ids = tuple("ABCDE"[:rng.randrange(6)])
            worlds = {}
            for w in range(rng.randint(1, 4)):
                actions = worlds[str(w)] = {}
                for i in ids:
                    successful = rng.random() < .75
                    covered = [t for t in sorted(targets) if rng.random() < .55] if successful else []
                    actions[i] = check(rng.randrange(7), *covered, successful=successful)
            plans = [s for k in range(len(ids) + 1)
                     for s in itertools.combinations(ids, k)]

            def oracle(actions, plan):
                covers = set().union(*(set(actions[i]["covers"]) for i in plan))
                return sum(actions[i]["cost"] for i in plan) if covers == targets else None

            benches = {}
            for w, actions in worlds.items():
                keys = [(v, len(plan), plan) for plan in plans
                        if all(actions[i]["successful"] for i in plan)
                        and (v := oracle(actions, plan)) is not None]
                if keys:
                    benches[w] = min(keys)
            out = audit(*payload(dict(targets=sorted(targets), worlds=worlds)))
            if len(benches) != len(worlds):
                self.assertEqual(out["decision"], "WORLD_UNCOVERABLE")
                continue
            rows = []
            for plan in plans:
                vals = {w: oracle(actions, plan) for w, actions in worlds.items()}
                if None not in vals.values():
                    rows.append((max(v - benches[w][0] for w, v in vals.items()), len(plan), plan))
            value, _, winner = min(rows)
            self.assertEqual(out["robust_plan_count"], len(rows))
            self.assertEqual(out["regret_optimal_count"], sum(x[0] == value for x in rows))
            self.assertEqual((out["minimax_regret"], tuple(out["witness_checks"])), (value, winner))
            for w, (cost, _, plan) in benches.items():
                self.assertEqual(out["same_world_success_only_benchmark"][w],
                                 {"minimum_cost": cost, "witness_checks": list(plan)})


if __name__ == "__main__":
    unittest.main()
