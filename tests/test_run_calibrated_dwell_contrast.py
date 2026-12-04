from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.build_zero_error_detector_boxes import build
from tools.run_calibrated_dwell_contrast import run
from tools.summarize_frozen_dwell_attempts import summarize


def sample(*, missing=False):
    arms = ("short", "long")
    scopes = {a:dict(acquisition_protocol_id=a+"-protocol",detector_revision_id="detector-v1",
                     reference_protocol_id="lab-sham-and-event") for a in arms}
    policy = dict(scope_by_arm=scopes, administrative_end_s=1, observed_radius=None,
                  transfer=dict(status="ACCEPTED", evidence_sha256="a"*64))
    plan = dict(administrative_end_s=1,
                arms={a:dict(protocol_id=scopes[a]["acquisition_protocol_id"],
                             reads=[dict(read_id="cut",aperture_s=[1,1])]) for a in arms},
                roster=[dict(attempt_id=f"{a}-{j}",device_id=f"d{j}",arm=a)
                        for a in arms for j in range(2)])
    observations = dict(attempts=[dict(attempt_id=f"{a}-{j}",protocol_id=scopes[a]["acquisition_protocol_id"],
                                       rows=[dict(read_id="cut",flag=a=="long")])
                                  for a in arms for j in range(2) if not (missing and a=="short" and j==0)])
    schedule, controls = [], []
    for a in arms:
        for true in (False, True):
            for i in range(8):
                key=f"{a}-{int(true)}-{i}"
                schedule.append(dict(trace_id=key,arm=a,expected_event=true))
                controls.append(dict(trace_id=key,arm=a,**scopes[a],trace_sha256=sha256(key.encode()).hexdigest(),
                                     reference_event=true,detected_event=true))
    cal_plan=dict(calibration_plan=dict(arms=scopes,roster=schedule),family_delta="1/2",
                  thresholds={a:{k:dict(delta="1/8",target_upper="1/4",independent=True)
                                 for k in ("false_positive","false_negative")} for a in arms})
    return policy,summarize(plan,observations),build(cal_plan,dict(rows=controls))


class CalibratedDwell(unittest.TestCase):
    def test_actual_three_stage_pipeline(self):
        p, o, b = sample()
        r = run(p,o,b)
        self.assertEqual(r["status"],"PASS")
        self.assertEqual(r["identification"]["latent_long_minus_short"],["1","1"])

    def test_missing_attempt_not_ignored_and_sampling_external(self):
        p,o,b = sample(missing=True)
        p["observed_radius"] = {"short":"1/10","long":"1/10"}
        r = run(p,o,b)
        self.assertEqual(r["sampling_margin_source"],"EXTERNAL_DECLARATION")
        self.assertEqual(r["identification"]["latent_long_minus_short"],["1/15","1"])

    def test_protocol_horizon_transfer_and_failed_calibration_hold(self):
        p,o,b = sample()
        for expected, altered in (
            ("ADMINISTRATIVE_HORIZON_MISMATCH",(dict(p,administrative_end_s=2),o,b)),
            ("NO_ACCEPTED_TRANSFER_EVIDENCE",(dict(p,transfer=dict(status="UNRESOLVED",evidence_sha256=None)),o,b)),
            ("CALIBRATION_NOT_QUALIFIED",(p,o,dict(b,status="HOLD",detector_boxes=None))),
        ):
            z = run(*altered)
            self.assertEqual(z["reason"],expected)
            self.assertIsNone(z["identification"])
        spoof=deepcopy(b)
        spoof["detector_boxes"]["long"]["reference_protocol_id"]="other-check"
        self.assertEqual(run(p,o,spoof)["reason"],"CALIBRATION_SCOPE_MISMATCH")
        spoof=deepcopy(o)
        spoof["arms"]["long"]["protocol_id"]="other-target"
        self.assertEqual(run(p,spoof,b)["reason"],"OBSERVED_PROTOCOL_MISMATCH")

    def test_recount_fails_closed(self):
        p,o,b = sample()
        for alteration in ("summary","state","reuse"):
            d=deepcopy(o)
            if alteration=="summary":
                d["arms"]["short"].update(events=1,non_events=1,observed_positive=["1/2"]*2)
            elif alteration=="state":
                d["attempts"][0]["label"]="EVENT"
            else:
                d["attempts"][-1]["attempt_id"]=d["attempts"][0]["attempt_id"]
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                run(p,d,b)

    def test_cli_pin_all_three(self):
        exe=Path(__file__).resolve().parents[1]/"tools/run_calibrated_dwell_contrast.py"
        with tempfile.TemporaryDirectory() as d:
            cli=[sys.executable,str(exe)]
            pins=[]
            for name,obj in zip(("plan","observed","calibration"),sample(),strict=True):
                path=Path(d,name+".json")
                raw=json.dumps(obj).encode()
                path.write_bytes(raw)
                cli.append(str(path))
                pins.extend(["--expected-"+name+"-sha256",sha256(raw).hexdigest()])
            result=subprocess.run(cli+pins,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn("input_sha256",json.loads(result.stdout))
            self.assertNotEqual(subprocess.run(cli+pins[:-1]+["0"*64],capture_output=True).returncode,0)
