from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_wgfmu_landmark_offset import audit


ROOT = Path(__file__).resolve().parents[1]


def fixture(prior=(-10, 10)):
    return {
        "prior_offset_s": list(prior),
        "drive_support_s": [-20, 20],
        "reference_support_s": [-20, 20],
        "landmark_ids": ["p", "q"],
        "landmarks": [
            {"landmark_id": "p", "drive_time_s": [3, 4], "reference_time_s": [1, 2]},
            {"landmark_id": "q", "drive_time_s": [8, 9], "reference_time_s": [6, 6]},
        ],
    }


def brute(doc):
    a, b = doc["prior_offset_s"]
    admissible = set(range(a, b+1))
    for p in doc["landmarks"]:
        d, r = [range(lo, hi+1) for lo, hi in (p["drive_time_s"], p["reference_time_s"])]
        admissible.intersection_update(x-y for x, y in product(d, r))
    return [str(min(admissible)), str(max(admissible))] if admissible else None


class TestLandmarkOffset(unittest.TestCase):
    def test_common_offset_preserves_binding_evidence_and_roster_order(self):
        p = fixture()
        p["landmarks"].reverse()
        out = audit(p)
        self.assertEqual(out["status"], "CONSISTENT")
        self.assertEqual(out["common_offset_s"], ["2", "3"])
        self.assertEqual(out["lower_binding_landmark_ids"], ["q"])
        self.assertEqual(out["upper_binding_landmark_ids"], ["p", "q"])
        self.assertEqual([x["landmark_id"] for x in out["landmarks"]], ["p", "q"])
        out = audit(fixture((2, 3)))
        self.assertTrue(out["lower_prior_binds"] and out["upper_prior_binds"])

    def test_each_event_feasible_but_not_one_translation(self):
        p = fixture()
        p["landmarks"][1]["reference_time_s"] = [10, 10]
        out = audit(p)
        self.assertEqual(out["status"], "HOLD")
        self.assertIsNone(out["common_offset_s"])
        self.assertEqual(out["tight_lower_s"], "1")
        self.assertEqual(out["tight_upper_s"], "-1")
        self.assertEqual([x["allowed_with_prior_s"] for x in out["landmarks"]],
                         [["1", "3"], ["-2", "-1"]])

    def test_exact_rational_single_point_boundary(self):
        p = fixture(("1/3000000", "1/1000000"))
        p["landmarks"][0]["drive_time_s"] = ["1/1000000", "1/500000"]
        p["landmarks"][0]["reference_time_s"] = ["0", "1/3000000"]
        p["landmarks"][1]["drive_time_s"] = ["3/1000000", "3/1000000"]
        p["landmarks"][1]["reference_time_s"] = ["2/1000000", "2/1000000"]
        self.assertEqual(audit(p)["common_offset_s"], ["1/1000000", "1/1000000"])

    def test_reject_outside_measured_support_and_roster_mutation(self):
        p = fixture()
        for edit in (
            lambda x: x["landmarks"].pop(),
            lambda x: x["landmark_ids"].__setitem__(0, "q"),
            lambda x: x["landmarks"][0].update(landmark_id="not-frozen"),
            lambda x: x["landmarks"][0].update(reference_time_s=[-21, 21]),
            lambda x: x["landmarks"][0].update(reference_time_s=[3, 2]),
            lambda x: x["landmarks"][0].update(reference_time_s=[1.0, 2]),
        ):
            new = deepcopy(p)
            edit(new)
            with self.assertRaises(ValueError):
                audit(new)

    def test_integer_lattice_against_exhaustive_time_choices(self):
        rng = Random(1415)
        for _ in range(550):
            doc = fixture(sorted((rng.randint(-7, 7), rng.randint(-7, 7))))
            for row in doc["landmarks"]:
                for key in ("drive_time_s", "reference_time_s"):
                    row[key] = sorted((rng.randint(-7, 7), rng.randint(-7, 7)))
            self.assertEqual(audit(doc)["common_offset_s"], brute(doc))

    def test_frozen_order_rejects_individually_matching_reversed_landmarks(self):
        p = fixture()
        p["landmark_ids"].reverse()
        self.assertEqual(audit(p)["status"], "CONSISTENT")
        p["minimum_landmark_separation_s"] = 0
        out = audit(p)
        self.assertIsNone(out["common_offset_s"])
        self.assertFalse(out["within_channel_order_compatible"])

    def test_ordered_offset_support_against_direct_enumeration(self):
        r = Random(2046)
        for _ in range(240):
            doc = fixture((-5, 5))
            doc["landmark_ids"] += ["z"]
            doc["landmarks"] += [{"landmark_id":"z"}]
            gap = r.randint(0, 2)
            doc["minimum_landmark_separation_s"] = gap
            ds, rs = [], []
            for row in doc["landmarks"]:
                for k, dest in (("drive_time_s", ds), ("reference_time_s", rs)):
                    lo, hi = sorted((r.randint(-5,5),r.randint(-5,5)))
                    row[k] = [lo,hi]
                    dest.append(range(lo,hi+1))
            admissible = sorted({delta for delta in range(-5,6) for d in product(*ds)
                                 if all(d[i+1]-d[i]>=gap for i in range(2))
                                 and all(d[i]-delta in rs[i] for i in range(3))})
            value = [str(admissible[0]),str(admissible[-1])] if admissible else None
            self.assertEqual(audit(doc)["common_offset_s"], value)

    def test_calibrated_pair_applies_the_frozen_separation_gate(self):
        from test_audit_wgfmu_calibrated_terminal_pair import fixture as pair_fixture, run
        p,c,t = pair_fixture()
        p["landmark_plan"]["minimum_landmark_separation_s"] = "7"
        out = run(p,c,t)
        self.assertEqual(out["status"], "HOLD")
        self.assertIsNone(out["clock"]["common_offset_s"])
        self.assertFalse(out["clock"]["within_channel_order_compatible"])
        self.assertNotIn("contrast_b_minus_a_v", out)

    def test_cli_verifies_both_receipts_and_holds_on_mutation(self):
        doc = fixture()
        data = {"landmarks": doc.pop("landmarks")}
        enc = lambda x: json.dumps(x).encode()
        digest = lambda x: sha256(x).hexdigest()
        with TemporaryDirectory() as t:
            plan, receipt = Path(t)/"plan.json", Path(t)/"receipt.json"
            plan.write_bytes(enc(doc))
            receipt.write_bytes(enc(data))
            cmd = [sys.executable, str(ROOT/"tools/audit_wgfmu_landmark_offset.py"),
                   str(plan), str(receipt), "--expected-plan-sha256", digest(enc(doc)),
                   "--expected-receipt-sha256", digest(enc(data))]
            ok = subprocess.run(cmd, check=False, capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["common_offset_s"], ["2", "3"])
            for f, original in ((receipt, enc(data)), (plan, enc(doc))):
                f.write_bytes(original+b" ")
                hold = subprocess.run(cmd, check=False, capture_output=True, text=True)
                self.assertEqual(hold.returncode, 2)
                self.assertEqual(json.loads(hold.stdout)["status"], "HOLD")
                f.write_bytes(original)
