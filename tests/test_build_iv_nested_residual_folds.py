from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.build_iv_nested_residual_folds import build_nested


def roster(sizes=(2, 2, 2, 2)):
    return [
        {"device_id": f"d{i}{j}", "process_id": f"p{i}", "features": [i, j]}
        for i, n in enumerate(sizes) for j in range(n)
    ]


def bounds(fold):
    return set(fold["train_device_ids"]), set(fold["test_device_ids"])


class NestedFoldsTest(unittest.TestCase):
    def test_group_ancestry_and_complete_crossfit(self):
        r = roster((3, 1, 2, 1, 2))
        plan = build_nested(r[::-1], "process", "process:p2")
        self.assertEqual(plan["status"], "READY")
        self.assertIsNone(plan["reason"])
        outer_train, outer_test = bounds(plan["outer"])
        self.assertEqual(outer_test, {"d20", "d21"})
        self.assertEqual(len(plan["crossfit"]), 4)
        self.assertEqual([e["fold"] for e in plan["validation"]], plan["crossfit"])
        self.assertEqual(
            set().union(*(bounds(f)[1] for f in plan["crossfit"])), outer_train,
        )
        groups = {d["device_id"]: d["process_id"] for d in r}
        for e in plan["validation"]:
            val_train, val_test = bounds(e["fold"])
            seen = set()
            for f in e["crossfit"]:
                train, held = bounds(f)
                self.assertFalse((train | held) & (val_test | outer_test))
                self.assertEqual(train | held, val_train)
                self.assertFalse({groups[x] for x in train} & {groups[x] for x in held})
                self.assertFalse(seen & held)
                seen |= held
            self.assertEqual(seen, val_train)

    def test_naive_outer_crossfit_subsetting_leaks_validation_response(self):
        plan = build_nested(roster((1, 1, 1, 1)), "process", "process:p3")
        entry = plan["validation"][0]
        val_train, val_held = bounds(entry["fold"])
        self.assertEqual(val_held, {"d00"})
        naive = [f for f in plan["crossfit"] if bounds(f)[1] <= val_train]
        self.assertTrue(all(bounds(f)[0] & val_held for f in naive))
        # A mean-response backbone demonstrates the numerical leak, not just
        # overlap of identities: perturb only would-be validation outcomes.
        def residual_targets(crossfit, outcomes):
            return {
                d: outcomes[d] - sum(outcomes[x] for x in fit["train_device_ids"])
                / len(fit["train_device_ids"])
                for fit in crossfit for d in fit["test_device_ids"]
            }
        y = {"d00": 0, "d10": 2, "d20": 4, "d30": 99}
        perturbed = {**y, "d00": 1000}
        self.assertNotEqual(residual_targets(naive, y), residual_targets(naive, perturbed))
        self.assertEqual(residual_targets(entry["crossfit"], y),
                         residual_targets(entry["crossfit"], perturbed))
        self.assertEqual(residual_targets(entry["crossfit"], y), {"d10": -2, "d20": 2})

    def test_device_outer_fold_does_not_imply_whole_process_transfer(self):
        plan = build_nested(roster(), "device", "device:d00")
        self.assertEqual(plan["status"], "READY")
        self.assertEqual(bounds(plan["outer"])[1], {"d00"})
        self.assertIn("d01", bounds(plan["outer"])[0])
        self.assertEqual(bounds(plan["crossfit"][0])[1], {"d01"})
        self.assertTrue(all("d00" not in bounds(f)[0] | bounds(f)[1]
                            for f in plan["crossfit"]))
        plan["validation"][0]["fold"]["test_device_ids"].clear()
        self.assertEqual(bounds(plan["crossfit"][0])[1], {"d01"})

    def test_margin_with_too_few_processes(self):
        hold_one = build_nested(roster((2, 2)), "process", "process:p0")
        hold_two = build_nested(roster((2, 2, 2)), "process", "process:p0")
        for plan in (hold_one, hold_two):
            self.assertEqual(plan["status"], "HOLD_INSUFFICIENT_PROCESSES")
            self.assertIn("at least three", plan["reason"])
            self.assertEqual(plan["validation"], [])
        self.assertEqual(hold_one["crossfit"], [])
        self.assertEqual(len(hold_two["crossfit"]), 2)

    def test_bad_roster_scope_and_budget(self):
        r = roster()
        for axis, identity in (("process", "device:d00"), ("bad", "process:p0"),
                               ("process", "process:p99"), ("process", ["process:p0"])):
            with self.subTest(axis=axis, identity=identity), self.assertRaises(ValueError):
                build_nested(r, axis, identity)
        bad = deepcopy(r)
        bad[1]["current_a"] = 1.0
        with self.assertRaisesRegex(ValueError, "pre-read features"):
            build_nested(bad, "process", "process:p0")
        with patch("tools.build_iv_nested_residual_folds.MAX_MEMBERSHIPS", 67):
            with self.assertRaisesRegex(ValueError, "nested fold membership budget"):
                build_nested(r, "process", "process:p0")
        with patch("tools.build_iv_nested_residual_folds.MAX_MEMBERSHIPS", 68):
            self.assertEqual(build_nested(r, "process", "process:p0")["status"], "READY")

    def test_random_oracle_and_input_order_stability(self):
        rng = random.Random(429)
        for _ in range(100):
            counts = [rng.randint(1, 6) for _ in range(rng.randint(2, 8))]
            r = roster(counts)
            owner = {x["device_id"]: x["process_id"] for x in r}
            d0 = rng.choice(r)["device_id"]
            fold = rng.choice((("device", d0), ("process", owner[d0])))
            axis, selected = fold
            freeze = f"{axis}:{selected}"
            plan = build_nested(r, axis, freeze)
            rng.shuffle(r)
            self.assertEqual(build_nested(r, axis, freeze), plan)
            target = {d for d, p in owner.items() if (d if axis == "device" else p) == selected}
            outer_train = owner.keys() - target
            self.assertEqual(bounds(plan["outer"]), (outer_train, target))
            groups = set(owner[d] for d in outer_train)
            for nested in plan["validation"]:
                held_group = nested["fold"]["fold_id"].split(":", 1)[1]
                expected_validation = {d for d in outer_train if owner[d] == held_group}
                self.assertEqual(bounds(nested["fold"]),
                                 (outer_train - expected_validation, expected_validation))
                self.assertEqual(len(nested["crossfit"]), len(groups)-1)
                for f in nested["crossfit"]:
                    inner_group = f["fold_id"].split(":", 1)[1]
                    expected_inner = {d for d in outer_train if owner[d] == inner_group}
                    self.assertEqual(bounds(f), (outer_train - expected_validation - expected_inner,
                                                expected_inner))

    def test_cli_pins_bytes_and_holds_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "roster.json"
            out = Path(tmp) / "result.json"
            raw = json.dumps(roster((1, 1, 1))).encode()
            p.write_bytes(raw)
            args = [sys.executable, "-m", "tools.build_iv_nested_residual_folds",
                    "--outer-axis", "process", "--outer-fold-id", "process:p2",
                    "--roster", str(p), "--output", str(out), "--roster-sha256"]
            bad = subprocess.run(args + ["a"*64], capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertFalse(out.exists())
            good = subprocess.run(args + [sha256(raw).hexdigest()], capture_output=True)
            self.assertEqual(good.returncode, 1)
            self.assertEqual(json.loads(out.read_bytes())["status"], "HOLD_INSUFFICIENT_PROCESSES")
            snapshot = out.read_bytes()
            again = subprocess.run(args + [sha256(raw).hexdigest()], capture_output=True)
            self.assertEqual(again.returncode, 2)
            self.assertEqual(out.read_bytes(), snapshot)
