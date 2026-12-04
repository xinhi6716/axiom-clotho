from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools.audit_benchmark_hierarchy_holdout import audit

SCRIPT = Path(__file__).resolve().parents[1] / "tools/audit_benchmark_hierarchy_holdout.py"


def device(key, fab="fabA", lot="lot1", wafer="W1", recipe="R1"):
    return dict(device_id=key, fab_id=fab, lot_id=lot, wafer_id=wafer, recipe_id=recipe)


def fixture(train, test, level):
    return (
        {"required_holdout": level, "devices": [train, test]},
        {"memberships": [{"role": role, "device_id": row["device_id"]}
                         for role, row in (("TRAIN", train), ("TEST", test))]},
    )


class BenchmarkHierarchyHoldout(TestCase):
    def test_cross_product_distinguishes_marginal_and_joint_holdout(self):
        baseline = device("A")
        for fab, lot, wafer, recipe in product(range(2), repeat=4):
            test = device("B", f"fab{'B' if fab else 'A'}",
                          f"lot{1+lot}", f"W{1+wafer}", f"R{1+recipe}")
            expected = {
                "DEVICE": True,
                "WAFER": bool(fab or lot or wafer),
                "LOT": bool(fab or lot),
                "RECIPE": bool(recipe),
                "WAFER_RECIPE": bool(fab or lot or wafer or recipe),
                "WAFER_AND_RECIPE": bool((fab or lot or wafer) and recipe),
            }
            for level, passed in expected.items():
                with self.subTest(fab=fab, lot=lot, wafer=wafer, recipe=recipe, level=level):
                    report = audit(*fixture(baseline, test, level))
                    self.assertEqual(report["status"], "PASS" if passed else "HOLD")
                    self.assertFalse(report["physical_genealogy_verified"])
                    self.assertFalse(report["expected_roster_completeness_verified"])

    def test_scoped_identifiers_and_lot_vs_wafer(self):
        other_wafer = device("B", wafer="W2")
        self.assertEqual(audit(*fixture(device("A"), other_wafer, "WAFER"))["status"], "PASS")
        result = audit(*fixture(device("A"), other_wafer, "LOT"))
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["shared_units"]["LOT"], [{
            "unit_key": ["fabA", "lot1"], "device_witness_by_role": {"TRAIN": "A", "TEST": "B"}
        }])
        self.assertEqual(audit(*fixture(device("A"), device("B", lot="lot2"), "WAFER"))["status"], "PASS")

    def test_unknown_device_is_not_an_independent_wafer(self):
        plan, roster = fixture(device("A"), device("B", wafer="W2"), "WAFER")
        plan["devices"].pop()
        report = audit(plan, roster)
        self.assertEqual(report["status"], "HOLD")
        self.assertEqual(report["reason_codes"], ["UNDECLARED_DEVICE_ANCESTRY"])
        self.assertEqual(report["unknown_memberships"], [{"role": "TEST", "device_id": "B"}])

    def test_conflicting_ancestry_and_placeholder(self):
        plan, roster = fixture(device("A"), device("B", wafer="W2"), "WAFER")
        for changed in (device("A"), device("A", wafer="W2"), device("C", wafer="NaN")):
            with self.subTest(changed=changed):
                with self.assertRaises(ValueError):
                    audit({**plan, "devices": [*plan["devices"], changed]}, roster)
        with self.assertRaises(ValueError):
            audit(plan, {"memberships": [*roster["memberships"], roster["memberships"][0]]})

    def test_calibration_conflict_and_lexical_witness(self):
        plan, roster = fixture(device("A"), device("B", wafer="W2"), "WAFER")
        plan["devices"].extend([device("C", wafer="W2"), device("D", wafer="W2")])
        roster["memberships"].extend([{"role": "CALIBRATION", "device_id": key} for key in ("D", "C")])
        result = audit(plan, roster)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["shared_units"]["WAFER"][0]["device_witness_by_role"],
                         {"CALIBRATION": "C", "TEST": "B"})
        rev = deepcopy(roster)
        rev["memberships"].reverse()
        self.assertEqual(result, audit(plan, rev))

    def test_one_device_across_roles_and_missing_test(self):
        plan, roster = fixture(device("A"), device("B", wafer="W2"), "DEVICE")
        roster["memberships"][1]["device_id"] = "A"
        self.assertEqual(audit(plan, roster)["shared_unit_counts"]["DEVICE"], 1)
        roster["memberships"].pop()
        self.assertEqual(audit(plan, roster)["reason_codes"], ["MISSING_TRAIN_OR_TEST"])

    def test_cli_requires_separate_exact_bytes_and_rejects_duplicate_keys(self):
        plan, roster = fixture(device("A"), device("B", wafer="W2"), "WAFER")
        with TemporaryDirectory() as tmp:
            p, r = (Path(tmp) / name for name in ("plan.json", "rows.json"))
            p.write_text(json.dumps(plan), encoding="utf-8")
            r.write_text(json.dumps(roster), encoding="utf-8")

            def run(plan_pin=None, roster_pin=None):
                return subprocess.run([sys.executable, str(SCRIPT), str(p), str(r),
                                       "--expected-plan-sha256", plan_pin or sha256(p.read_bytes()).hexdigest(),
                                       "--expected-memberships-sha256", roster_pin or sha256(r.read_bytes()).hexdigest()],
                                      check=False, capture_output=True, text=True)

            success = run()
            self.assertEqual(success.returncode, 0, success.stderr)
            self.assertEqual(json.loads(success.stdout)["plan_sha256"], sha256(p.read_bytes()).hexdigest())
            self.assertEqual(run(plan_pin="0"*64).returncode, 2)
            self.assertEqual(run(roster_pin="0"*64).returncode, 2)
            r.write_text('{"memberships":[],"memberships":[]}', encoding="utf-8")
            bad = run()
            self.assertEqual(bad.returncode, 2)
            self.assertIn("duplicate", json.loads(bad.stdout)["reason"].lower())
