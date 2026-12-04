from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_dwell_detector_identification import evaluate
from tools.build_zero_error_detector_boxes import ARMS, ERRORS, build


def fixture(n=3, *, target="2/5", delta="1/4", family="9/10"):
    protocols = {a: dict(acquisition_protocol_id=f"{a}-acq", detector_revision_id="flag-v1",
                         reference_protocol_id="truth-v1") for a in ARMS}
    thresholds = {a: {error: dict(delta=delta, target_upper=target, independent=True)
                      for error in ERRORS} for a in ARMS}
    frozen, returned = [], []
    for arm, protocol in protocols.items():
        for event in (False, True):
            for i in range(n):
                trace = f"{arm}-{int(event)}-{i}"
                frozen.append(dict(trace_id=trace, arm=arm, expected_event=event))
                returned.append(dict(trace_id=trace, arm=arm, **protocol,
                                     trace_sha256=sha256(trace.encode()).hexdigest(),
                                     reference_event=event, detected_event=event))
    return (dict(calibration_plan=dict(arms=protocols, roster=frozen),
                 family_delta=family, thresholds=thresholds), dict(rows=returned))


class ZeroErrorBoxes(unittest.TestCase):
    def test_complete_plans_emit_identification_ready_boxes(self):
        plan, receipt = fixture(8, delta="1/8", family="1/2")
        plan["thresholds"]["long"]["false_positive"]["target_upper"] = "3/10"
        out = build(plan, receipt)
        self.assertEqual(out["status"], "PASS")
        self.assertEqual(out["reasons"], [])
        self.assertEqual(out["zero_error_report"]["cells"]["short.false_positive"]["minimum_n"], 5)
        boxes = out["detector_boxes"]
        self.assertEqual(boxes["long"]["false_positive"], ["0", "3/10"])
        self.assertEqual(boxes["short"]["false_negative"], ["0", "2/5"])
        for arm in ARMS:
            for k, v in plan["calibration_plan"]["arms"][arm].items():
                self.assertEqual(boxes[arm][k], v)
        expected = {"short": ["1/10"] * 2, "long": ["4/5"] * 2}
        result = evaluate({arm: dict(observed_positive=expected[arm],
                                     **{k: boxes[arm][k] for k in ERRORS}) for arm in ARMS})
        self.assertEqual(result["sign"], "POSITIVE")

    def test_missing_wrong_labels_and_below_plan_keep_counts(self):
        plan, receipt = fixture(8, delta="1/8", family="1/2")
        for variant in ("omitted", "reference_null", "error"):
            d = deepcopy(receipt)
            if variant == "omitted":
                d["rows"].pop(0)
            elif variant == "reference_null":
                d["rows"][0]["reference_event"] = None
            else:
                d["rows"][0]["detected_event"] = True
            out = build(plan, d)
            self.assertEqual(out["status"], "HOLD")
            self.assertIsNone(out["detector_boxes"])
            cell = out["zero_error_report"]["cells"]["short.false_positive"]
            self.assertEqual(cell["qualified_n"], 8 if variant == "error" else 7)
            self.assertEqual(cell["errors"], int(variant == "error"))
            self.assertIn("short.false_positive:" + ("NONZERO_ERRORS" if variant == "error"
                                                      else "ROSTER_INCOMPLETE"), out["reasons"])
        low, labels = fixture(2, delta="1/8", family="1/2")
        self.assertIn("short.false_negative:PLAN_BELOW_MINIMUM", build(low, labels)["reasons"])

    def test_iid_allocation_and_nonstrict_orientation(self):
        plan, receipt = fixture(8, target="1/2", delta="1/8", family="1/3")
        plan["thresholds"]["short"]["false_positive"]["independent"] = None
        out = build(plan, receipt)
        self.assertEqual(out["status"], "HOLD")
        self.assertIsNone(out["detector_boxes"])
        self.assertIn("FAMILY_ALLOCATION_EXCEEDED", out["reasons"])
        self.assertIn("short.false_positive:INDEPENDENCE_NOT_DECLARED", out["reasons"])
        self.assertIn("long:BOX_NOT_STRICTLY_ORIENTED", out["reasons"])

    def test_reject_unregistered_arm_and_reference_or_scope_mismatch(self):
        plan, receipt = fixture()
        for field, bad in (("arm", "unregistered"), ("reference_event", True),
                           ("reference_protocol_id", "spoof")):
            altered = deepcopy(receipt)
            altered["rows"][0][field] = bad
            with self.assertRaises(ValueError):
                build(plan, altered)
        extra = deepcopy(plan)
        extra["thresholds"]["short"]["false_positive"]["qualified_n"] = 100
        with self.assertRaises(ValueError):
            build(extra, receipt)

    def test_cli_pins_and_hold_json(self):
        with TemporaryDirectory() as d:
            p, r = Path(d) / "p.json", Path(d) / "r.json"
            src = Path(__file__).resolve().parents[1] / "tools/build_zero_error_detector_boxes.py"
            plan, receipt = fixture(8, delta="1/8", family="1/2")
            p.write_text(json.dumps(plan))
            r.write_text(json.dumps(receipt))
            cmd = [sys.executable, str(src), str(p), str(r), "--expected-plan-sha256",
                   sha256(p.read_bytes()).hexdigest(), "--expected-receipt-sha256"]
            rec_hash = sha256(r.read_bytes()).hexdigest()
            run = subprocess.run(cmd + [rec_hash], text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["receipt_sha256"], rec_hash)
            receipt["rows"].pop()
            r.write_text(json.dumps(receipt))
            bad = subprocess.run(cmd + [rec_hash], text=True, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("SHA-256", bad.stderr)
            hold = subprocess.run(cmd + [sha256(r.read_bytes()).hexdigest()],
                                  text=True, capture_output=True)
            self.assertEqual(hold.returncode, 2)
            self.assertIsNone(json.loads(hold.stdout)["detector_boxes"])
