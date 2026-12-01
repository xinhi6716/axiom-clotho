"""Synthetic whole-device coverage controls; no source currents."""

import importlib.util
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_rram_path_coverage.py"
SPEC = importlib.util.spec_from_file_location("rram_path_coverage", TOOL)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def encode(value):
    return json.dumps(value, ensure_ascii=True).encode("ascii")


def packets(plan, rows):
    roster = encode({"schema_version": 1, "attempted": plan})
    digest = sha256(roster).hexdigest()
    return roster, encode({"schema_version": 1, "roster_sha256": digest, "results": rows}), digest


def point(device, step, branch="out", voltage="0.1"):
    return dict(device=device, step=step, branch=branch, voltage_v=voltage)


def result(q, observed="0", lower="0", upper="0"):
    return dict(q, observed_a=observed, lower_a=lower, upper_a=upper)


class PathCoverageTest(unittest.TestCase):
    def test_high_marginal_coverage_is_no_simultaneous_coverage(self):
        plan = [point(f"D{i}", j) for i in range(10) for j in range(10)]
        rows = [result(q, "1" if q["device"] == f"D{q['step']}" else "0")
                for q in plan]
        report = MOD.audit(*packets(plan, rows[::-1]))
        self.assertEqual(report["points"]["covered"], 90)
        self.assertEqual(report["device_paths"], {
            "all_covered": 0, "known_miss": 10, "indeterminate": 0,
        })
        self.assertEqual(report["device_coverage_bound_counts"],
                         dict(lower_successes=0, upper_successes=0, denominator=10))

    def test_missing_queries_and_exact_closed_boundaries(self):
        plan = [point("a", 0), point("a", 0, "back"), point("b", 0), point("b", 1),
                point("c", 0), point("c", 1), point("d", 0), point("d", 1)]
        edge = "1.000000000000000000000001"
        rows = [result(dict(plan[0], voltage_v="+0.10"), edge, "1", edge),
                result(plan[1]),
                result(plan[2], edge, "0", "1"),
                result(plan[4], None),
                result(plan[5], "0", None, None),
                result(plan[6], None, None, None)]
        report = MOD.audit(*packets(plan, rows))
        self.assertEqual(report["attempted_points"], 8)
        self.assertEqual(report["scored_points"], 3)
        self.assertEqual(report["points"], {
            "covered": 2, "miss": 1, "missing_row": 2, "missing_observation": 1,
            "missing_interval": 1, "missing_observation_and_interval": 1,
        })
        self.assertEqual(report["device_paths"], {
            "all_covered": 1, "known_miss": 1, "indeterminate": 2,
        })
        self.assertEqual(report["device_coverage_bound_counts"],
                         dict(lower_successes=1, upper_successes=3, denominator=4))

    def test_invalid_provenance_and_rows_fail_closed(self):
        q = point("a", 1)
        for name, plan, rows in [
            ("duplicate plan", [q, q], []),
            ("unplanned result", [q], [result(point("b", 1))]),
            ("duplicate results", [q], [result(q), result(q)]),
            ("voltage mismatch", [q], [result(dict(q, voltage_v="0.100000000000000000000001"))]),
            ("inverted interval", [q], [result(q, "0", "1", "0")]),
            ("half interval", [q], [result(q, "0", "1", None)]),
            ("numerical row label", [dict(q, step=True)], []),
            ("wrong device type", [dict(q, device=1)], []),
            ("numeric current", [q], [result(q, 0)]),
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                MOD.audit(*packets(plan, rows))
        raw, records, digest = packets([q], [])
        for a, b, c in [(raw + b" ", records, digest),
                        (raw, records.replace(digest.encode(), b"f" * 64), digest),
                        (raw, records, digest.upper()),
                        (raw, records.replace(b'"schema_version": 1', b'"schema_version": 1, "schema_version": 1'), digest),
                        (raw, records.replace(b'"schema_version": 1', b'"schema_version": NaN'), digest),
                        (raw, records.replace(b'"schema_version": 1', b'"schema_version": 1.0'), digest)]:
            with self.assertRaises(ValueError):
                MOD.audit(a, b, c)

    def test_exact_partition_against_independent_state_oracle(self):
        rng = Random(1985)
        for _ in range(512):
            plan, rows, labels = [], [], []
            for index in range(rng.randrange(1, 9)):
                states = [rng.choice("CMP") for _ in range(rng.randrange(1, 8))]
                labels.append(states)
                for j, state in enumerate(states):
                    q = point(f"D{index}", j, "back" if j % 2 else "out")
                    plan.append(q)
                    if state != "P":
                        rows.append(result(q, "1" if state == "M" else "0"))
            rng.shuffle(rows)
            report = MOD.audit(*packets(plan, rows))
            lower = sum(all(s == "C" for s in states) for states in labels)
            upper = sum(all(s != "M" for s in states) for states in labels)
            self.assertEqual(report["device_coverage_bound_counts"],
                             dict(lower_successes=lower, upper_successes=upper,
                                  denominator=len(labels)))

    def test_cli_empty_results_keep_devices_and_validate_hash(self):
        roster, results, digest = packets([point("d", 0)], [])
        with TemporaryDirectory() as folder:
            p = Path(folder) / "plan"
            r = Path(folder) / "results"
            p.write_bytes(roster)
            r.write_bytes(results)
            cmd = [sys.executable, str(TOOL), str(p), str(r), "--expected-roster-sha256"]
            ok = subprocess.run(cmd + [digest], capture_output=True, check=True)
            self.assertEqual(json.loads(ok.stdout)["device_paths"]["indeterminate"], 1)
            bad = subprocess.run(cmd + ["0" * 64], capture_output=True, check=False)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, b"")


if __name__ == "__main__":
    unittest.main()
