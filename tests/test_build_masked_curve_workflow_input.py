"""Drive real alignments through the Ridge input bridge and final predictor."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import build_masked_curve_workflow_input as bridge
from tools import predict_curve_masked_ridge as ridge
from tools import prepare_branch_curve_grid as align

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    grid = {"branches": [{"branch": "UP", "direction": "UP", "voltage_v": ["0", "1", "3"], "max_gap_v": "3"},
                        {"branch": "DOWN", "direction": "DOWN", "voltage_v": ["3"], "max_gap_v": "1"}]}
    grid_pin = sha256(bridge._bytes(grid)).hexdigest()
    plan = {"features": [{"name": "power", "scale": "1"}],
            "grid": [{"branch": "UP", "voltage": "1.0"}, {"branch": "DOWN", "voltage": "3"},
                     {"branch": "UP", "voltage": "3"}, {"branch": "UP", "voltage": "0"}],
            "alpha": "1", "min_devices": 2}
    rows, receipts = [{"device_id": "held", "role": "QUERY", "x": ["3/2"]}], []
    for key, x, current in (("b", 2, "4"), ("a", 0, "2")):
        trace = {"branches": {"UP": {"voltage_v": ["0", "3"], "current_a": ["0", current]},
                              "DOWN": None if key == "b" else {"voltage_v": ["3"], "current_a": ["-8"]}}}
        trace_pin = sha256(bridge._bytes(trace)).hexdigest()
        rec = align.prepare(grid, trace)
        rec.update(status="PASS", plan_sha256=grid_pin, trace_sha256=trace_pin)
        rows.append({"device_id": key, "role": "TRAIN", "x": [x], "trace_sha256": trace_pin})
        receipts.insert(0, {"device_id": key, "alignment": rec})
    return plan, {"grid_plan_sha256": grid_pin, "feature_names": ["power"], "rows": rows}, {"rows": receipts}


class WorkflowBridgeTest(unittest.TestCase):
    def test_real_alignment_to_fit_with_reordered_exact_coordinates(self):
        plan, roster, aligned = fixture()
        inputs = bridge.build(plan, roster, aligned)
        self.assertEqual(inputs["train"]["rows"], [
            {"device_id": "a", "x": ["0"], "y": ["2/3", "-8", "2", "0"]},
            {"device_id": "b", "x": ["2"], "y": ["4/3", None, "4", "0"]},
        ])
        self.assertEqual(inputs["queries"]["rows"], [{"device_id": "held", "x": ["3/2"]}])
        result = ridge.predict(plan, **inputs)
        self.assertEqual(result["curves"], [{"device_id": "held", "curve": ["13/12", None, "13/4", "0"]}])

    def test_join_fails_closed_for_held_swapped_missing_duplicates_and_extra_payload(self):
        for mode in ("held_receipt", "swapped_receipt", "missing", "duplicate_receipt", "duplicate_trace",
                     "duplicate_device", "role_extra", "role_label", "feature_order", "wrong_grid_pin"):
            with self.subTest(mode=mode):
                plan, roster, aligned = fixture()
                if mode == "held_receipt":
                    aligned["rows"][0]["device_id"] = "held"
                elif mode == "swapped_receipt":
                    a, b = aligned["rows"]
                    a["alignment"], b["alignment"] = b["alignment"], a["alignment"]
                elif mode == "missing":
                    aligned["rows"].pop()
                elif mode == "duplicate_receipt":
                    aligned["rows"][1] = deepcopy(aligned["rows"][0])
                elif mode == "duplicate_trace":
                    roster["rows"][1]["trace_sha256"] = roster["rows"][2]["trace_sha256"]
                elif mode == "duplicate_device":
                    roster["rows"][0]["device_id"] = "a"
                elif mode == "role_extra":
                    roster["rows"][0]["trace_sha256"] = "a" * 64
                elif mode == "role_label":
                    roster["rows"][0]["y"] = ["100"]
                elif mode == "feature_order":
                    roster["feature_names"] = ["time"]
                else:
                    roster["grid_plan_sha256"] = "e" * 64
                with self.assertRaises(ValueError):
                    bridge.build(plan, roster, aligned)

    def test_grid_and_mask_checks_reject_inconsistent_receipts(self):
        for mode in ("different_grid", "repeated_coordinates", "misaligned_mask", "miscount", "nonadjacent", "wrong_gap", "bool_indices"):
            with self.subTest(mode=mode):
                plan, roster, aligned = fixture()
                branch = aligned["rows"][0]["alignment"]["branches"][0]
                if mode == "different_grid":
                    branch["voltage_v"][1] = "2"
                elif mode == "repeated_coordinates":
                    branch["voltage_v"][1] = "0.0"
                elif mode == "misaligned_mask":
                    branch["observed_mask"][1] = False
                elif mode == "miscount":
                    branch["counts"]["INTERPOLATED"] = 2
                elif mode == "nonadjacent":
                    branch["evidence"][1]["source_indices"] = [0, 0]
                elif mode == "bool_indices":
                    branch["evidence"][0]["source_indices"] = [False]
                else:
                    branch["evidence"][1]["voltage_gap_v"] = "4"
                with self.assertRaises(ValueError):
                    bridge.build(plan, roster, aligned)

    def test_reject_cross_coordinate_source_contradictions(self):
        for mode in ("reverse", "reused", "insufficient_observed", "gap_vs_nodes"):
            with self.subTest(mode=mode):
                plan, roster, aligned = fixture()
                branch = aligned["rows"][0]["alignment"]["branches"][0]
                e = branch["evidence"]
                if mode == "reverse":
                    e[0]["source_indices"], e[2]["source_indices"] = [1], [0]
                elif mode == "reused":
                    e[2]["source_indices"] = [0]
                elif mode == "insufficient_observed":
                    branch["raw_node_count"] = 3
                    e[1]["source_indices"], e[2]["source_indices"] = [1, 2], [2]
                else:
                    e[1]["voltage_gap_v"] = "2"
                with self.assertRaisesRegex(ValueError, "source positions|source node|node availability|exact gap"):
                    bridge.build(plan, roster, aligned)

    def test_real_descending_receipt_allows_multiple_points_in_one_bracket(self):
        raw = {"voltage_v": ["4", "0"], "current_a": ["-4", "0"]}
        nodes = list(map(align.number, ["4", "3", "1", "0"]))
        rec = align.align_branch(
            {"branch": "D", "direction": "DOWN", "voltage_v": ["4", "3", "1", "0"],
             "max_gap_v": "4"}, raw, nodes, -1, align.number("4"))
        alignment = {"scope": bridge.ALIGNMENT_SCOPE, "status": "PASS",
                     "plan_sha256": "a"*64, "trace_sha256": "b"*64, "branches": [rec]}
        self.assertEqual(bridge._alignments(alignment, "a"*64, "b"*64,
                                          [("D", x) for x in nodes]), ["-4", "-3", "-1", "0"])
        rec["evidence"][2]["voltage_gap_v"] = "3"
        with self.assertRaisesRegex(ValueError, "conflicting evidence"):
            bridge._alignments(alignment, "a"*64, "b"*64, [("D", x) for x in nodes])

    def test_cli_pins_exact_bytes_and_will_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            names = ("plan", "roster", "aligned-train")
            files = [path / f"{key}.json" for key in names]
            pins = []
            for key, file, doc in zip(names, files, fixture(), strict=True):
                raw = bridge._bytes(doc)
                file.write_bytes(raw)
                pins += [f"--expected-{key}-sha256", sha256(raw).hexdigest()]
            dest = path / "out"
            cmd = [sys.executable, str(ROOT / "tools/build_masked_curve_workflow_input.py"),
                   *map(str, files), str(dest), *pins]
            okay = subprocess.run(cmd, capture_output=True, check=True, text=True)
            receipt = json.loads((dest / "receipt.json").read_bytes())
            self.assertEqual(receipt, json.loads(okay.stdout))
            for name in ("train.json", "queries.json"):
                self.assertEqual(receipt["outputs"][name]["sha256"], sha256((dest / name).read_bytes()).hexdigest())
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
            new = path / "new"
            cmd[5] = str(new)
            files[1].write_bytes(files[1].read_bytes() + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
            self.assertFalse(new.exists())


if __name__ == "__main__":
    unittest.main()
