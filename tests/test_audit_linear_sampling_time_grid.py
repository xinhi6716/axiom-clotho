import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_linear_sampling_time_grid import audit


def receipt(times, lag=("0", "0")):
    return {"mode": "LINEAR", "hold_s": "0.01", "interval_s": "0.005",
            "integration_delay_s": list(lag),
            "points": [{"index": i, "time_s": t} for i, t in enumerate(times, 1)]}


class SamplingAudit(unittest.TestCase):
    def cli(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.json"
            path.write_text(json.dumps(data))
            return subprocess.run([sys.executable, "tools/audit_linear_sampling_time_grid.py", str(path)],
                                  capture_output=True, text=True, check=False)

    def test_manual_examples_and_order_conflict(self):
        for ts, lag, code, expected in [
            (["0.01", "0.03"], ("0", "0"), 0, [[0, 0], [3, 3]]),
            (["0.015", "0.025"], ("0", "0.005"), 0, [[0, 1], [1, 2]]),
            (["0.015", "0.0151"], ("0", "0.001"), 1, 2),
        ]:
            p = self.cli(receipt(ts, lag))
            self.assertEqual(p.returncode, code, p.stderr)
            data = json.loads(p.stdout)
            self.assertEqual(data.get("hidden_slot_ranges", data.get("first_incompatible_index")), expected)
        p = self.cli(receipt(["0.01000000000000000000001"], ("0", "0")))
        self.assertEqual(p.returncode, 1)

    def test_refuse_malformed_or_other_time_basis(self):
        d = receipt(["0.01"])
        d["points"][0]["index"] = 2
        self.assertEqual(self.cli(d).returncode, 2)
        d = receipt(["0.01"])
        d["mode"] = "LOG10"
        self.assertEqual(self.cli(d).returncode, 2)
        d = receipt(["0.01"], ("0", "-0.001"))
        self.assertEqual(self.cli(d).returncode, 2)

    def test_attested_completion_rejects_valid_truncated_prefix(self):
        for times, cap, acquired, termination, code, status in [
            (["0.01", "0.03"], 5, 2, "EARLY_OR_UNKNOWN", 0, "MATCHES_ATTESTED_SHORT_COUNT"),
            (["0.01"], 5, 2, "EARLY_OR_UNKNOWN", 1, "COUNT_MISMATCH"),
            (["0.01", "0.03"], 5, 2, "SAMPLE_LIMIT", 1, "COUNT_MISMATCH"),
            (["0.01", "0.03"], 2, 2, "SAMPLE_LIMIT", 0, "MATCHES_CONFIGURED_COUNT"),
            (["0.01", "0.03"], 1, 2, "EARLY_OR_UNKNOWN", 1, "COUNT_MISMATCH"),
        ]:
            d = receipt(times)
            d["completion"] = dict(configured_samples=cap, attested_acquired_samples=acquired,
                                   termination=termination)
            result = self.cli(d)
            self.assertEqual(result.returncode, code, result.stderr)
            out = json.loads(result.stdout)
            self.assertEqual(out["completion"]["status"], status)
            self.assertEqual(out["hidden_slots_between_first_and_last"], [3, 3] if len(times) == 2 else [0, 0])
        d["completion"]["attested_acquired_samples"] = True
        self.assertEqual(self.cli(d).returncode, 2)

    def test_sub_two_ms_time_cap_is_not_last_timestamp(self):
        for interval, termination, code, budget in [
            ("0.0019", "LINEAR_TIME_LIMIT", 0, "19/1000"),
            ("0.0019999999999999999", "LINEAR_TIME_LIMIT", 0, "19999999999999999/1000000000000000000"),
            ("0.002", "LINEAR_TIME_LIMIT", 1, None),
            ("0.0020000000000000001", "LINEAR_TIME_LIMIT", 1, None),
            ("0.002", "EARLY_OR_UNKNOWN", 0, None),
            ("0.0019", "SAMPLE_LIMIT", 1, "19/1000"),
        ]:
            with self.subTest(interval=interval, termination=termination):
                # Time 0.9 s is valid with hold 0.9 s. Do not compare it
                # to the configured measurement-time budget of 0.019 s.
                d = receipt(["0.9"])
                d.update(hold_s="0.9", interval_s=interval)
                d["completion"] = dict(configured_samples=10, attested_acquired_samples=1,
                                       termination=termination)
                result = self.cli(d)
                self.assertEqual(result.returncode, code, result.stderr)
                output = json.loads(result.stdout)["completion"]
                self.assertEqual(output["linear_time_limit_s"], budget)
                self.assertEqual(output["linear_time_limit_applicable"], budget is not None)
                not_applicable = termination == "LINEAR_TIME_LIMIT" and budget is None
                self.assertEqual("LINEAR_TIME_LIMIT_NOT_APPLICABLE" in output["issues"], not_applicable)
                if not_applicable:
                    self.assertEqual(output["status"], "TERMINATION_INCOMPATIBLE")

        d = receipt(["0.01"])
        d["completion"] = dict(configured_samples=1, attested_acquired_samples=1,
                               termination="LINEAR_TIME_LIMIT")
        p = self.cli(d)
        self.assertEqual(p.returncode, 1)
        self.assertEqual(json.loads(p.stdout)["completion"]["status"], "TERMINATION_INCOMPATIBLE")

    def test_independent_small_grid_enumeration(self):
        for ts in itertools.combinations(range(10, 40), 3):
            plausible = [[n for n in range(7) if 1 <= t - (10 + 5 * (i+n)) <= 6] for i,t in enumerate(ts)]
            paths = [p for p in itertools.product(*plausible) if p[0] <= p[1] <= p[2]]
            actual = audit(receipt([f"0.{t:03d}" for t in ts], ("0.001", "0.006")))
            if not paths:
                self.assertEqual(actual["status"], "INCOMPATIBLE")
            else:
                expected = [[min(p), max(p)] for p in zip(*paths)]
                self.assertEqual(actual["hidden_slot_ranges"], expected)
                self.assertEqual(actual["unique_hidden_slot_path"], len(paths) == 1)
                skipped = [p[-1] - p[0] for p in paths]
                self.assertEqual(actual["hidden_slots_between_first_and_last"], [min(skipped), max(skipped)])
