import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


TOOLS = Path(__file__).resolve().parents[1] / "tools"
SCRIPT = TOOLS / "audit_rram_anchor_observability.py"
SPEC = importlib.util.spec_from_file_location("anchor_observability", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
with patch.object(sys, "path", [str(TOOLS), *sys.path]):
    SPEC.loader.exec_module(MODULE)


def plan(seq, anchors):
    return {"schema": "rram-initial-observability-v1",
            "sequence": {"schema": "rram-saturating-prefix-v1",
                         "rails": [-2, 2], "increments": seq}, "anchors": anchors}


def raw_trajectory(initial, seq):
    path = [initial]
    for step in seq:
        path.append(min(2, max(-2, path[-1] + step)))
    return path


class AnchorObservability(unittest.TestCase):
    def test_exhaustive_witness_and_each_outage(self):
        seeds = range(-2, 3)
        for seq in itertools.product(range(-3, 4), repeat=3):
            for bits in range(16):
                anchors = [i for i in range(4) if bits & (1 << i)]
                result = MODULE.audit(plan(list(seq), anchors))
                all_maps = [raw_trajectory(z, seq) for z in seeds]
                cases = [(anchors, result["complete"])] + [
                    ([i for i in anchors if i != outage["omitted_prefix"]], outage)
                    for outage in result["single_read_outages"]]
                for obs, receipt in cases:
                    bucket = {}
                    for z, path in zip(seeds, all_maps):
                        key = tuple(path[i] for i in obs)
                        bucket.setdefault(key, []).append(z)
                    expected = max((max(v)-min(v), -min(v)) for v in bucket.values())
                    w = receipt["max_unresolved_initial_width"]
                    lo, hi = receipt["earliest_witness"]
                    self.assertEqual(w, expected[0])
                    if w:
                        self.assertEqual(lo, -expected[1])
                    self.assertEqual(hi-lo, w)
                    self.assertEqual([raw_trajectory(lo, seq)[i] for i in obs],
                                     [raw_trajectory(hi, seq)[i] for i in obs])

    def test_no_observations_full_ambiguity_and_initial_read(self):
        self.assertEqual(MODULE.audit(plan([4, -4], []))["complete"],
                         {"max_unresolved_initial_width": 4, "earliest_witness": [-2, 2]})
        observed = MODULE.audit(plan([4, -4], [2, 0, 1]))
        self.assertEqual(observed["complete"]["max_unresolved_initial_width"], 0)
        self.assertEqual([x["max_unresolved_initial_width"] for x in observed["single_read_outages"]],
                         [4, 0, 0])

    def test_duplicate_and_boolean_anchors_rejected(self):
        for anchors in ([0, 0], [True], [-1], [3], "0"):
            with self.subTest(anchors=anchors), self.assertRaises(ValueError):
                MODULE.audit(plan([4, -4], anchors))

    def test_cli_hash_and_duplicate_input_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            data = json.dumps(plan([1, -1], [1, 2])).encode()
            path.write_bytes(data)
            command = [sys.executable, str(SCRIPT), str(path)]
            result = subprocess.run(command, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)["plan_sha256"], hashlib.sha256(data).hexdigest())
            path.write_bytes(b'{"schema":0,"schema":1}')
            result = subprocess.run(command, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertIn(b"duplicate JSON key", result.stderr)
