from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_switch_wafer_exchangeability import audit


def wafer(role, index, lot):
    return {"role": role, "wafer_id": f"{role}-{index}", "lot_id": lot,
            "protocol_id": "p", "planned_cell_ids": ["east", "west"]}


def plan(cal_lots, prospective_lots=("next",), alpha="1/10"):
    return {
        "alpha": alpha,
        "protocols": [{"protocol_id": "p", "thermal_mk": 298_150, "aperture_ns": [2, 10],
                       "protocol_sha256": "a" * 64, "planned_cells_per_wafer": 2}],
        "wafers": [wafer("TRAIN", 0, "train")] + [
            wafer(role, idx, lot)
            for role, lots in (("CALIBRATION", cal_lots), ("PROSPECTIVE", prospective_lots))
            for idx, lot in enumerate(lots)
        ],
    }


class WaferExchangeability(unittest.TestCase):
    def test_five_wafers_from_two_lots_are_not_five_calibration_units(self):
        out = audit(plan(["a", "a", "a", "b", "b"], ["next"] * 2, alpha="1/4"))
        self.assertEqual(out["counts"]["CALIBRATION"], {"wafers": 5, "lots": 2})
        self.assertEqual(out["wafer"]["k"], 5)
        self.assertTrue(out["wafer"]["finite_rank_arithmetically_available"])
        self.assertFalse(out["wafer"]["candidate_under_declared_checks"])
        self.assertEqual(out["wafer"]["design_blockers"], ["CALIBRATION_WAFERS_SHARE_PHYSICAL_LOT"])
        self.assertEqual(out["lot_maximum"]["k"], 3)
        self.assertEqual(out["lot_maximum"]["design_blockers"],
                         ["MULTIPLE_LOT_PROTOCOL_OR_ROSTER_REGIMES"])

    def test_lot_alternative_requires_complete_matched_profile(self):
        out = audit(plan(["a", "a", "b", "b", "c", "c"], ["next", "next"], alpha="1/4"))
        self.assertFalse(out["wafer"]["candidate_under_declared_checks"])
        self.assertEqual(out["lot_maximum"]["k"], 3)
        self.assertTrue(out["lot_maximum"]["candidate_under_declared_checks"])
        self.assertEqual(out["multi_wafer_lots"]["PROSPECTIVE"], {"next": 2})
        self.assertIn("EXCHANGEABILITY_NOT_ESTABLISHED", out["scope"])

    def test_independent_lot_threshold_exact_rank(self):
        for n in (8, 9):
            out = audit(plan([f"cal-{i}" for i in range(n)]))
            self.assertEqual(out["status"], "PREFLIGHT_OK")
            for key in ("wafer", "lot_maximum"):
                self.assertEqual(out[key]["k"], 9)
                self.assertEqual(out[key]["candidate_under_declared_checks"], n == 9)

    def test_cross_role_lot_blocks_both(self):
        for existing in ("train", "cal"):
            out = audit(plan(["cal"], [existing], alpha="1/2"))
            self.assertIn(existing, out["cross_role_lots"])
            for key in ("wafer", "lot_maximum"):
                self.assertIn("PHYSICAL_LOT_CROSSES_ROLES", out[key]["design_blockers"])
                self.assertFalse(out[key]["candidate_under_declared_checks"])

    def test_protocol_alias_equal_passes_and_thermal_aperture_digest_drift_blocks(self):
        for key, value in ((None, None), ("thermal_mk", 300_000), ("aperture_ns", [1, 10]),
                           ("protocol_sha256", "b" * 64)):
            p = plan(["cal"], alpha="1/2")
            other = deepcopy(p["protocols"][0])
            other["protocol_id"] = "alias"
            if key:
                other[key] = value
            p["protocols"].append(other)
            p["wafers"][-1]["protocol_id"] = "alias"
            out = audit(p)
            self.assertEqual(out["wafer"]["candidate_under_declared_checks"], key is None)
            self.assertEqual(out["lot_maximum"]["candidate_under_declared_checks"], key is None)

    def test_bad_lineage_duplicate_roster_and_any_outcome_fail_closed(self):
        for change in ({"wafer_id": "CALIBRATION-0"}, {"lot_id": None},
                       {"planned_cell_ids": ["east", "east"]}, {"outcome": "0"},
                       {"planned_cell_ids": ["east"]}, {"role": "UNKNOWN"}):
            p = plan(["cal"])
            p["wafers"][-1].update(change)
            with self.assertRaises(ValueError):
                audit(p)

    def test_cli_pins_exact_bytes_and_rejects_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory() as td:
            manifest = Path(td) / "plan.json"
            cmd = [sys.executable, str(Path(__file__).resolve().parent.parent
                                      / "tools/audit_switch_wafer_exchangeability.py"),
                   str(manifest), "--expected-manifest-sha256"]
            body = json.dumps(plan(["cal"])).encode()
            manifest.write_bytes(body)
            pin = sha256(body).hexdigest()
            result = subprocess.run(cmd + [pin], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["manifest_sha256"], pin)
            changed = b'{"alpha":"1/10",' + body[1:]
            manifest.write_bytes(changed)
            for test_pin, reason in ((pin, "pinned SHA-256 mismatch"),
                                     (sha256(changed).hexdigest(), "duplicate")):
                result = subprocess.run(cmd + [test_pin], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn(reason.lower(), result.stderr.lower())


if __name__ == "__main__":
    unittest.main()
