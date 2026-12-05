from copy import deepcopy
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_paired_run_provenance import audit

H = lambda c: c * 64


def fixture():
    base = {"split": "split-01", "fold": "fold-01", "replicate": "r1",
            "seed_protocol_sha256": H("a"), "layout_sha256": H("b"), "evidence_sha256": H("c")}
    runs, pairs = [], []
    for name, layout, fa, fb in (("p1", "b", "d", "e"), ("p2", "f", "a", "b")):
        row = {**base, "pair": name, "layout_sha256": H(layout)}
        fits = {"ridge": H(fa), "candidate": H(fb)}
        pairs.append({**row, "fit_artifacts": fits})
        runs.extend({**row, "arm": arm, "fit_artifact_sha256": fit} for arm, fit in fits.items())
    return {"pairs": pairs, "arms": ["ridge", "candidate"]}, {"runs": runs}


class PairedRunProvenanceTest(unittest.TestCase):
    def test_canonical_identity_does_not_require_same_artifact_across_arms(self):
        plan, receipt = fixture()
        for perm in itertools.permutations(receipt["runs"]):
            self.assertEqual(audit(plan, {"runs": list(perm)})["status"], "MATCH")

    def test_individually_valid_replay_spliced_from_other_layout_detected(self):
        plan, receipt = fixture()
        receipt["runs"][1] = {**receipt["runs"][3], "pair": "p1"}
        got = audit(plan, receipt)
        self.assertEqual(got["status"], "CONTRADICTED")
        self.assertEqual(got["conflicts"], [{
            "pair": "p1", "arm": "candidate", "differences": {
                "layout_sha256": {"expected": H("b"), "observed": H("f")},
                "fit_artifact_sha256": {"expected": H("e"), "observed": H("b")}}}])

    def test_distinct_missing_unknown_and_context(self):
        plan, receipt = fixture()
        del receipt["runs"][0]
        got = audit(plan, receipt)
        self.assertEqual(got["status"], "HOLD_MISSING")
        self.assertEqual(got["missing"], [{"pair": "p1", "arm": "ridge"}])
        receipt["runs"][0].update(fold="fold-02", replicate="r2", seed_protocol_sha256=H("f"))
        got = audit(plan, receipt)
        self.assertEqual(got["status"], "CONTRADICTED")
        self.assertEqual(set(got["conflicts"][0]["differences"]), {"fold", "replicate", "seed_protocol_sha256"})
        receipt["runs"][0]["arm"] = "unplanned"
        self.assertEqual(audit(plan, receipt)["unexpected"], [{"pair": "p1", "arm": "unplanned"}])

    def test_duplicates_and_predictions_rejected(self):
        plan, receipt = fixture()
        appended = deepcopy(plan)
        appended["pairs"].append({**plan["pairs"][0], "pair": "alias"})
        with self.assertRaisesRegex(ValueError, "duplicate planned"):
            audit(appended, receipt)
        with self.assertRaisesRegex(ValueError, "duplicate receipt"):
            audit(plan, {"runs": [*receipt["runs"], receipt["runs"][0]]})
        receipt["runs"][0]["prediction"] = "0"
        with self.assertRaises(ValueError):
            audit(plan, receipt)

    def test_pins_and_duplicate_json_fields_via_cli(self):
        with TemporaryDirectory() as d:
            plan, receipt = fixture()
            def write(name, raw):
                p = Path(d) / name
                p.write_bytes(raw)
                return (str(p), sha256(raw).hexdigest())
            p, ph = write("p.json", json.dumps(plan).encode())
            r, rh = write("r.json", json.dumps(receipt).encode())
            def call(rh):
                return subprocess.run(
                    [sys.executable, "-m", "tools.audit_paired_run_provenance", p, r,
                     "--expected-plan-sha256", ph, "--expected-receipt-sha256", rh],
                    capture_output=True)
            self.assertEqual(json.loads(call(rh).stdout)["status"], "MATCH")
            self.assertEqual(call(H("f")).returncode, 2)
            r, rh = write("r.json", b'{"runs":[],"runs":[]}')
            self.assertEqual(call(rh).returncode, 2)
            r, rh = write("r.json", b'{"runs":[]}')
            self.assertEqual(call(rh).returncode, 1)
            self.assertEqual(json.loads(call(rh).stdout)["status"], "HOLD_MISSING")
