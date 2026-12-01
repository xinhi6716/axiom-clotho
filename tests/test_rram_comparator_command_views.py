"""Exercise the pre-model declared command-view comparison end to end."""

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_rram_comparator_command_views.py"


def feature(name, kind="command", unit="V"):
    def digest(purpose):
        return hashlib.sha256(f"synthetic|{name}|{purpose}".encode()).hexdigest()

    return {"name": name, "kind": kind, "unit": unit,
            "definition_sha256": digest("definition"), "train_view_sha256": digest("train"),
            "query_view_sha256": digest("query")}


def receipt(condition="raw-command"):
    features = [feature("voltage"), feature("film_thickness", kind="recipe", unit="nm")]
    if condition == "shared-derived":
        features.append(feature("prefix_reversals", kind="derived_command", unit="1"))
    names = ["pointwise_tabpfn", "curve_tabpfn", "candidate"]
    return {"schema": "clotho/rram-comparator-command-views/v1",
            "protocol": {"condition": condition, "required_arms": names, "features": features},
            "arms": [{"name": arm, "features": copy.deepcopy(features)} for arm in reversed(names)]}


class TestCommandViews(unittest.TestCase):
    def run_tool(self, document):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "manifest.json"
            source.write_text(document if isinstance(document, str) else json.dumps(document),
                              encoding="utf-8")
            return subprocess.run([sys.executable, str(TOOL), str(source)], capture_output=True,
                                  text=True, check=False, timeout=5)

    def read(self, document, code=0):
        process = self.run_tool(document)
        self.assertEqual(process.returncode, code, process.stderr)
        if code == 2:
            self.assertEqual(process.stdout, "")
            return process.stderr
        self.assertEqual(process.stderr, "")
        return json.loads(process.stdout)

    def test_matches_raw_receipt_regardless_of_inventory_order(self):
        document = receipt()
        document["arms"][0]["features"].reverse()
        report = self.read(document)
        self.assertEqual(report, {"status": "matched", "condition": "raw-command",
                                  "required_arm_count": 3, "expected_feature_count": 2,
                                  "missing_arms": [], "unexpected_arms": [], "arm_mismatches": {}})

    def test_shared_omission_in_all_arms_does_not_mask_required_command(self):
        document = receipt()
        for arm in document["arms"]:
            arm["features"].pop(0)
        report = self.read(document, code=1)
        self.assertEqual(set(report["arm_mismatches"]), set(document["protocol"]["required_arms"]))
        for mismatch in report["arm_mismatches"].values():
            self.assertEqual(mismatch["missing_features"], ["voltage"])

    def test_missing_and_unexpected_arms_reported(self):
        document = receipt()
        document["arms"][1]["name"] = "proxy_not_preregistered"
        report = self.read(document, code=1)
        self.assertEqual(report["missing_arms"], ["curve_tabpfn"])
        self.assertEqual(report["unexpected_arms"], ["proxy_not_preregistered"])

    def test_derived_history_must_be_shared_under_its_own_condition(self):
        raw = receipt()
        raw["arms"][0]["features"].append(feature("prefix_reversals", "derived_command", "1"))
        mismatch = self.read(raw, code=1)["arm_mismatches"]["candidate"]
        self.assertEqual(mismatch["unexpected_features"], ["prefix_reversals"])
        shared = receipt("shared-derived")
        self.assertEqual(self.read(shared)["status"], "matched")
        shared["arms"][1]["features"].pop()
        mismatch = self.read(shared, code=1)["arm_mismatches"]["curve_tabpfn"]
        self.assertEqual(mismatch["missing_features"], ["prefix_reversals"])
        shared["protocol"]["features"].pop()
        self.assertIn("derived_command", self.read(shared, code=2))

    def test_equal_names_do_not_hide_digest_units_definition_or_type_drifts(self):
        document = receipt()
        a = document["arms"][0]["features"][0]
        b = document["arms"][1]["features"][0]
        a.update(unit="mV", train_view_sha256="0" * 64, definition_sha256="2" * 64)
        b.update(kind="recipe", query_view_sha256="1" * 64)
        report = self.read(document, code=1)["arm_mismatches"]
        self.assertEqual(report["candidate"]["different_fields"],
                         {"voltage": ["unit", "definition_sha256", "train_view_sha256"]})
        self.assertEqual(report["curve_tabpfn"]["different_fields"],
                         {"voltage": ["kind", "query_view_sha256"]})
        self.assertNotIn("0" * 64, json.dumps(report))

    def test_forbidden_measurement_kind_malformed_hash_and_json_duplicates(self):
        document = receipt()
        document["arms"][2]["features"][0]["kind"] = "measured_current"
        self.assertIn("kind", self.read(document, code=2))
        document = receipt()
        document["arms"][1]["features"][0]["train_view_sha256"] = "F" * 64
        self.assertIn("lowercase SHA-256", self.read(document, code=2))
        duplicate = json.dumps(receipt()).replace('"unit": "V"', '"unit": "V", "unit": "mV"', 1)
        self.assertIn("duplicate JSON object key 'unit'", self.read(duplicate, code=2))

    def test_duplicate_names_cannot_silently_overwrite(self):
        document = receipt()
        document["arms"].append(copy.deepcopy(document["arms"][0]))
        self.assertIn("duplicate arm name", self.read(document, code=2))
        document = receipt()
        document["arms"][1]["features"].append(copy.deepcopy(document["arms"][1]["features"][0]))
        self.assertIn("duplicate feature name", self.read(document, code=2))
        document = receipt()
        document["protocol"]["required_arms"].append("candidate")
        self.assertIn("duplicate name", self.read(document, code=2))

    def test_bounded_regular_file_input_and_deep_json(self):
        self.assertIn("1 MiB", self.read(" " * (1 << 20) + "{}", code=2))
        self.assertIn("invalid receipt:", self.read("[" * 4000 + "]" * 4000, code=2))

    @unittest.skipUnless(hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "requires FIFO support")
    def test_fifo_rejected_without_waiting_for_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "receipt"
            os.mkfifo(fifo)
            process = subprocess.run([sys.executable, str(TOOL), str(fifo)], capture_output=True,
                                     text=True, check=False, timeout=5)
        self.assertEqual(process.returncode, 2, process.stderr)
        self.assertEqual(process.stdout, "")
        self.assertIn("regular file", process.stderr)

    def test_protocol_cannot_remove_all_raw_commands(self):
        document = receipt()
        document["protocol"]["features"].pop(0)
        self.assertIn("at least one raw command", self.read(document, code=2))


if __name__ == "__main__":
    unittest.main()
