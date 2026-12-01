import hashlib
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.calibrate_device_max import calibrate

BASE = "device,slot,prediction\nd1,s0,0\nd1,s1,0\nd2,s0,0\n"
OBS = "device,slot,status,value\nd2,s0,observed,2\nd1,s1,observed,-6\nd1,s0,observed,0\n"
SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "calibrate_device_max.py"


def run(roster=BASE, outcomes=OBS, alpha="0.5"):
    raw = roster.encode()
    return calibrate(raw, hashlib.sha256(raw).hexdigest(), io.StringIO(outcomes), alpha)


class DeviceCalibrationTests(unittest.TestCase):
    def test_exact_corrected_rank_and_count(self):
        result = run()
        self.assertEqual((result["device_count"], result["slot_count"]), (2, 3))
        self.assertEqual((result["corrected_rank"], result["radius_exact"]), (2, "6"))
        self.assertEqual(run(alpha="0.2")["status"], "NO_FINITE_RADIUS")
        self.assertIsNone(run(alpha="0.2")["radius_exact"])
        self.assertEqual(run(outcomes=OBS.replace("-6", "-0.3").replace(",2\n", ",0.1\n"))
                         ["radius_exact"], "3/10")

    def test_replication_changes_slot_count_not_device_rank(self):
        r = run(BASE + "d1,s2,0\nd1,s3,0\n", OBS + "d1,s2,observed,0\nd1,s3,observed,0\n")
        self.assertEqual((r["slot_count"], r["device_count"], r["radius_exact"]), (5, 2, "6"))

    def test_reordered_exact_keys_and_empty_or_bad_alpha(self):
        head, *rows = OBS.splitlines()
        for order in itertools.permutations(rows):
            self.assertEqual(run(outcomes="\n".join([head, *order]) + "\n"), run())
        for alpha in ("0", "1", "-0.1", "inf", "nan", "1/5"):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                run(alpha=alpha)
        with self.assertRaisesRegex(ValueError, "no calibration slots"):
            run(roster=BASE.splitlines()[0] + "\n")

    def test_invalid_receipts_are_not_silently_filtered(self):
        for bad, expected in (
            (OBS.replace("d1,s1,observed,-6\n", ""), "missing 1 frozen slots"),
            (OBS.replace("observed,-6", "missing,"), "requires observed"),
            (OBS.replace("observed,-6", "undefined,"), "requires observed"),
            (OBS + "d1,s1,observed,-6\n", "duplicate key"),
            (OBS + "d8,s0,observed,0\n", "not in frozen roster"),
            (OBS.replace("-6", "NaN"), "finite decimal"),
        ):
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                run(outcomes=bad)
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            run(roster=BASE + "d1,s1,0\n")
        with self.assertRaisesRegex(ValueError, "finite decimal"):
            run(roster=BASE.replace(",0\n", ",Infinity\n"))

    def test_calibration_rank_exchangeable_assignments(self):
        misses = 0
        for values in itertools.permutations(range(6)):
            fit = list(values[:5])
            roster = "device,slot,prediction\n" + "".join(f"{i},s,0\n" for i in range(5))
            obs = "device,slot,status,value\n" + "".join(
                f"{i},s,observed,{x}\n" for i, x in enumerate(fit))
            rv = run(roster, obs, "0.2")
            self.assertEqual(rv["corrected_rank"], 5)
            misses += values[-1] > int(rv["radius_exact"])
        self.assertEqual(misses, 120)

    def test_cli_pinned_plan_and_no_finite_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            filenames = [Path(tmp) / fn for fn in ("r.csv", "o.csv")]
            for filename, data in zip(filenames, (BASE, OBS)):
                filename.write_bytes(data.encode())
            h = hashlib.sha256(BASE.encode()).hexdigest()
            cmd = [sys.executable, str(SCRIPT), *map(str, filenames), "--alpha", "0.2",
                   "--roster-sha256", h]
            good = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIsNone(json.loads(good.stdout)["radius_exact"])
            filenames[0].write_bytes(BASE.replace(",0\n", ",1\n", 1).encode())
            bad = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, "")
            self.assertIn("SHA-256 mismatch", bad.stderr)


if __name__ == "__main__":
    unittest.main()
