from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_certificate_applicability import audit

T0 = "2026-12-01T03:00:00Z"
T1 = "2026-12-02T03:00:00Z"


def fixture():
    shape = dict(channel="ch1", mode="AVERAGED", quantity="current_A",
                 range_si=["-1/1000", "1/1000"], aperture_s=["1/100000000", "1/50000000"])
    cert = dict(certificate_id="c1", equipment_id="e1", valid_from_utc=T0, valid_until_utc=T1,
                scopes=[dict(scope_id="s1", **shape, uncertainty_si="1/100000000")])
    capture = dict(capture_id="r1", certificate_id="c1", equipment_id="e1", **shape,
                   start_utc=T0, end_utc="2026-12-02T02:59:59.999999999Z",
                   max_uncertainty_si="1/100000000")
    return {"certificates": [cert]}, {"captures": [capture]}


class CertificateApplicability(unittest.TestCase):
    def branch(self, change, expected):
        reg, plan = fixture()
        plan["captures"][0].update(change)
        r = audit(reg, plan)
        self.assertEqual(r["captures"][0]["status"], expected)
        self.assertEqual(r["planned"], 1)

    def test_exact_boundary_capture_and_closed_range(self):
        self.branch({}, "APPLICABLE")
        self.branch({"end_utc": T1}, "HOLD_OUTSIDE_VALIDITY")
        self.branch({"start_utc": "2026-12-01T02:59:59.999999999Z"}, "HOLD_OUTSIDE_VALIDITY")

    def test_scope_identity_and_uncertainty(self):
        for change, expected in [
                ({"certificate_id": "different"}, "HOLD_MISSING_CERTIFICATE"),
                ({"equipment_id": "different"}, "HOLD_EQUIPMENT_MISMATCH"),
                ({"channel": "other"}, "HOLD_OUT_OF_SCOPE"),
                ({"mode": "RAW"}, "HOLD_OUT_OF_SCOPE"),
                ({"quantity": "voltage_V"}, "HOLD_OUT_OF_SCOPE"),
                ({"range_si": ["-1/500", "1/1000"]}, "HOLD_OUT_OF_SCOPE"),
                ({"aperture_s": ["2e-8", "2.001e-8"]}, "HOLD_OUT_OF_SCOPE"),
                ({"max_uncertainty_si": "9e-9"}, "HOLD_UNCERTAINTY_TOO_LARGE")]:
            with self.subTest(change=change):
                self.branch(change, expected)

    def test_no_scope_cherry_picking_or_combining(self):
        reg, plan = fixture()
        a = reg["certificates"][0]["scopes"][0]
        b = dict(a, scope_id="s2", uncertainty_si="2e-8")
        reg["certificates"][0]["scopes"].append(b)
        self.assertEqual(audit(reg, plan)["captures"][0]["status"], "HOLD_AMBIGUOUS_SCOPE")
        a["range_si"], b["range_si"] = ["-1/1000", "0"], ["0", "1/1000"]
        self.assertEqual(audit(reg, plan)["captures"][0]["status"], "HOLD_OUT_OF_SCOPE")
        a.update(range_si=["-1/1000", "1/1000"], uncertainty_si=None)
        self.assertEqual(audit(reg, plan)["captures"][0]["status"], "HOLD_UNCERTAINTY_NOT_DECLARED")

    def test_reject_invalid_times_duplicates_and_numbers(self):
        for invalid in ["2026-02-29T03:00:00Z", "2026-12-01T03:00:00+00:00",
                        "2026-12-01T03:00:60Z", "2026-12-01T24:00:00Z",
                        "2026-12-01T03:00:00.0000000001Z"]:
            reg, plan = fixture()
            plan["captures"][0]["start_utc"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                audit(reg, plan)
        for container, key in [(0, "certificates"), (1, "captures")]:
            args = fixture()
            args[container][key] *= 2
            with self.assertRaises(ValueError):
                audit(*args)
        reg, plan = fixture()
        scopes = reg["certificates"][0]["scopes"]
        scopes.append(deepcopy(scopes[0]))
        with self.assertRaises(ValueError):
            audit(reg, plan)

    def test_dual_sha_and_hold_exit(self):
        reg, plan = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            p, q = [Path(tmp) / name for name in ("registry.json", "roster.json")]
            for path, value in [(p, reg), (q, plan)]:
                path.write_text(json.dumps(value))
            cmd = [sys.executable, "-m", "tools.audit_calibration_certificate_applicability", str(p), str(q),
                   "--expected-registry-sha256", sha256(p.read_bytes()).hexdigest(),
                   "--expected-roster-sha256", sha256(q.read_bytes()).hexdigest()]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            plan["captures"][0]["end_utc"] = T1
            q.write_text(json.dumps(plan))
            wrong = subprocess.run(cmd, capture_output=True)
            self.assertEqual((wrong.returncode, wrong.stdout), (2, b""))
            cmd[-1] = sha256(q.read_bytes()).hexdigest()
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)


if __name__ == "__main__":
    unittest.main()
