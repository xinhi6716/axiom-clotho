"""Linkage manifest provenance at the paired affine MAE entry point."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class AffineLinkageCliTests(unittest.TestCase):
    def test_frozen_reference_matches_numeric_mode_and_rejects_invalid_manifests(self):
        script = Path(__file__).resolve().parents[1] / "tools/paired_affine_offset_mae.py"
        with tempfile.TemporaryDirectory() as folder:
            roster, readings, epochs, links = (Path(folder, name) for name in ("r", "y", "e", "l"))
            roster.write_bytes(b"device,slot,prediction_a,prediction_b,offset_loading,residual_bound\n"
                               b"A,0,1,-1,1,0\nA,1,-1,1,1,0\nB,0,0,3,0,0.25\n")
            readings.write_bytes(b"device,slot,reading\nA,0,0\nA,1,0\nB,0,0\n")
            epochs.write_bytes(b"device,slot,epoch,offset_lower,offset_upper\n"
                               b"A,0,x,-1,1\nA,1,y,-1,1\nB,0,x,-1,1\n")
            header = b"epoch_a,epoch_b,max_difference\n"
            links.write_bytes(header + b"y,x,0.5\n")

            def digest(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()

            base = [sys.executable, str(script), str(roster), str(readings),
                    "--roster-sha256", digest(roster), "--bounded-residuals"]
            epoch_args = ["--epochs", str(epochs), "--epochs-sha256", digest(epochs)]
            legacy = base + epoch_args + ["--max-epoch-difference", "0.5"]
            pin = ["--links", str(links)]
            frozen = base + epoch_args + pin + ["--links-sha256", digest(links)]
            expected = json.loads(subprocess.run(legacy, capture_output=True, check=True).stdout)
            got = json.loads(subprocess.run(frozen, capture_output=True, check=True).stdout)
            self.assertEqual(got.pop("links_sha256"), digest(links))
            self.assertEqual(got.pop("linked_epochs"), ["y", "x"])
            self.assertEqual(got, expected)
            self.assertEqual(got["epoch_offset_bounds_exact"], ["-7/4", "-1"])

            def reject(cmd, error):
                result = subprocess.run(cmd, capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(result.stdout)
                self.assertIn(error, result.stderr)

            reject(frozen + ["--max-epoch-difference", "0.5"], b"not allowed")
            reject(frozen[:-2], b"both links")
            reject(base + epoch_args + frozen[-2:], b"both links")
            reject(base + frozen[-4:] + ["--offset-low", "-1", "--offset-high", "1"],
                   b"requires frozen epochs")
            links.write_bytes(header + b"y,x,0.6\n")
            reject(frozen, b"SHA-256 mismatch")
            for rows, message in [(b"x,z,1\n", b"distinct roster epochs"),
                                  (b"x,y,1\ny,x,1\n", b"one row"),
                                  (b"x,y,-1\n", b"nonnegative")]:
                links.write_bytes(header + rows)
                reject(frozen[:-1] + [digest(links)], message)

            links.write_bytes(header + b"x,y,0.5\n")
            epochs.write_bytes(b"device,slot,epoch,offset_lower,offset_upper\n"
                               b"A,0,x,-1,0\nA,1,y,1,2\nB,0,x,-1,0\n")
            reject(base + epoch_args[:-1] + [digest(epochs)] + pin
                   + ["--links-sha256", digest(links)], b"support is empty")
