import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_frozen_transform_artifact_chain import audit


def fixture():
    edges = {"raw": [], "scale": ["raw"], "fixed": [], "output": ["scale", "fixed"]}
    digests = {k: str(i) * 64 for i, k in enumerate(edges)}
    p = {"clock": "c", "origin": 5, "outputs": ["output", "fixed"],
         "stages": [{"id": k, "inputs": v} for k, v in reversed(edges.items())]}
    r = {"clock": "c", "stages": [
        {"id": k, "sha256": digests[k], "ready": 5,
         "inputs": [{"id": j, "sha256": digests[j]} for j in v]} for k, v in edges.items()]}
    return p, r


class ArtifactChainTest(unittest.TestCase):
    def test_transitive_unknown_late_and_missing(self):
        for state, status in ((None, "HOLD"), (6, "CONTRADICTED"), (5, "PASS"), (4, "PASS")):
            p, r = fixture()
            r["stages"][0]["ready"] = state
            v = audit(p, r)
            self.assertEqual(v["output_status"], {"fixed": "PASS", "output": status})
        p, r = fixture()
        r["stages"].pop(0)
        self.assertEqual(audit(p, r)["output_status"]["output"], "HOLD")

    def test_equivalent_reordering(self):
        p, r = fixture()
        expected = audit(p, r)
        for stages in itertools.permutations(r["stages"]):
            self.assertEqual(audit(p, {**r, "stages": list(stages)}), expected)

    def test_unplanned_and_wrong_edge(self):
        p, r = fixture()
        r["stages"][1]["inputs"][0]["sha256"] = "f" * 64
        v = audit(p, r)
        self.assertEqual(v["output_status"]["output"], "CONTRADICTED")
        self.assertEqual(v["issues"][0]["reason"], "INPUT_DIGEST_MISMATCH")
        r["stages"][1]["inputs"][0]["id"] = "fixed"
        v = audit(p, r)
        self.assertEqual({j["reason"] for j in v["issues"]}, {"MISSING_INPUT_RECEIPT", "UNPLANNED_INPUT"})

    def test_cycles_unknown_nodes_and_clock_refused(self):
        for dep in ("output", "nobody"):
            p, r = fixture()
            p["stages"][-1]["inputs"].append(dep)
            with self.assertRaises(ValueError):
                audit(p, r)
        p, r = fixture()
        r["clock"] = "d"
        with self.assertRaises(ValueError):
            audit(p, r)

    def test_pinned_cli(self):
        p, r = fixture()
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d, name) for name in ("plan", "receipt")]
            raw = [json.dumps(data).encode() for data in (p, r)]
            for path, data in zip(paths, raw):
                path.write_bytes(data)
            cmd = [sys.executable, "-m", "tools.audit_frozen_transform_artifact_chain", *map(str, paths),
                   "--expected-plan-sha256", hashlib.sha256(raw[0]).hexdigest(),
                   "--expected-receipt-sha256", hashlib.sha256(raw[1]).hexdigest()]
            self.assertEqual(json.loads(subprocess.run(cmd, capture_output=True, check=True).stdout)["status"], "PASS")
            paths[1].write_bytes(raw[1] + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
