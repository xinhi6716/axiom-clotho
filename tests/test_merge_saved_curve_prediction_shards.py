from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.merge_saved_curve_prediction_shards import (
    MAX_BYTES, merge, serialize_receipt, verify_aggregate_replay_budget, verify_query_roster,
)
from tools.predict_curve_from_saved_ridge import FORMAT, predict_saved
from tools.verify_saved_ridge_shard_replay import verify

TOOLS = Path(__file__).resolve().parents[1] / "tools"
ARTIFACT = {
    "format": FORMAT,
    "features": [{"name": "power", "scale": "2"}],
    "grid": [{"branch": "UP", "voltage": "0"}, {"branch": "UP", "voltage": "1"}],
    "weights": [{"intercept": "1/2", "coefficients": ["3/2"]}, None],
}


def raw(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def digest(b):
    return sha256(b).hexdigest()


def fixture():
    a = digest(raw(ARTIFACT))
    qs = [
        {"features": ["power"], "rows": [{"device_id": "C", "x": [4]},
                                         {"device_id": "A", "x": [2]}]},
        {"features": ["power"], "rows": [{"device_id": "B", "x": [1]}]},
    ]
    plan = {"artifact_sha256": a, "shards": [
        {"queries_sha256": digest(raw(q)), "device_ids": [r["device_id"] for r in q["rows"]]}
        for q in qs
    ]}
    return plan, qs


def reports(plan, qs):
    out = [
        {**predict_saved(ARTIFACT, q),
         "artifact_sha256": plan["artifact_sha256"],
         "queries_sha256": digest(raw(q))}
        for q in qs
    ]
    return [(digest(raw(r)), r) for r in out]


class MergeSavedCurvePredictionShards(unittest.TestCase):
    def test_every_arrival_subset_retains_roster_and_masks(self):
        plan, qs = fixture()
        incoming = reports(plan, qs)
        expected = {"A": ["2", None], "B": ["5/4", None], "C": ["7/2", None]}
        # The partition and branch masks must not change prediction values.
        for n in range(3):
            for subset in combinations(incoming, n):
                found = {r["device_id"] for _, report in subset for r in report["curves"]}
                r = merge(plan, ARTIFACT, subset)
                self.assertEqual(r, merge(plan, ARTIFACT, subset[::-1]))
                self.assertEqual(r["status"], "COMPLETE" if n == 2 else "HOLD")
                self.assertEqual(r["expected_devices"], 3)
                self.assertEqual(r["received_devices"], len(found))
                self.assertEqual([v["device_id"] for v in r["curves"]], ["A", "B", "C"])
                self.assertEqual({v["device_id"]: v["curve"] for v in r["curves"]},
                                 {k: v if k in found else None for k, v in expected.items()})
                self.assertEqual(set().union(*(set(s["missing_device_ids"]) for s in r["shards"])),
                                 set(expected) - found)

    def test_partial_report_keeps_absent_device_distinct_from_null_coordinate(self):
        plan, qs = fixture()
        _, first = reports(plan, qs)[0]
        partial = {**first, "curves": first["curves"][:1]}
        merged = merge(plan, ARTIFACT, [(digest(raw(partial)), partial)])
        self.assertEqual(merged["status"], "HOLD")
        self.assertEqual([(r["status"], r["curve"]) for r in merged["curves"]],
                         [("PREDICTED", ["2", None]), ("MISSING_PREDICTION", None),
                          ("MISSING_PREDICTION", None)])
        self.assertEqual(next(s["missing_device_ids"] for s in merged["shards"] if s["report_sha256"]),
                         ["C"])

    def test_strict_receipt_roster_and_curve_shape(self):
        plan, qs = fixture()
        pairs = reports(plan, qs)
        first = pairs[0][1]
        bad_reports = [
            ({**first, "scope": "unfitted"}, "scope"),
            ({**first, "artifact_sha256": "a" * 64}, "artifact"),
            ({**first, "queries_sha256": "b" * 64}, "query shard"),
            ({**first, "grid": first["grid"][::-1]}, "grid"),
            ({**first, "curves": [{"device_id": "B", "curve": ["1", None]}]}, "misplaced"),
            ({**first, "curves": [first["curves"][0]] * 2}, "duplicate"),
            ({**first, "curves": [{"device_id": "A", "curve": ["1", "0"]}]}, "support"),
            ({**first, "curves": [{"device_id": "A", "curve": [None, None]}]}, "support"),
            ({**first, "curves": [{"device_id": "A", "curve": ["2/4", None]}]}, "noncanonical"),
        ]
        for bad, reason in bad_reports:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                merge(plan, ARTIFACT, [(digest(raw(bad)), bad)])
        with self.assertRaisesRegex(ValueError, "repeated prediction report"):
            merge(plan, ARTIFACT, pairs + pairs[:1])
        same_query = {**first, "curves": first["curves"][::-1]}
        with self.assertRaisesRegex(ValueError, "repeated prediction query"):
            merge(plan, ARTIFACT, pairs + [(digest(raw(same_query)), same_query)])
        corrupt = deepcopy(plan)
        corrupt["shards"][1]["device_ids"].append("A")
        with self.assertRaisesRegex(ValueError, "duplicate device"):
            merge(corrupt, ARTIFACT, [])

    def test_query_preflight_checks_denominator_of_absent_shard(self):
        plan, qs = fixture()
        incoming = reports(plan, qs)
        docs = [(digest(raw(q)), q) for q in qs]
        verify_query_roster(plan, ARTIFACT, docs[::-1])
        misleading = deepcopy(plan)
        misleading["shards"][1]["device_ids"] = ["unrelated-device"]
        # Reconciliation alone can only see the roster's claim, because the
        # report for that shard has not arrived.
        legacy = merge(misleading, ARTIFACT, incoming[:1])
        self.assertEqual(legacy["status"], "HOLD")
        self.assertEqual(legacy["curves"][-1]["device_id"], "unrelated-device")
        with self.assertRaisesRegex(ValueError, "query devices"):
            verify_query_roster(misleading, ARTIFACT, docs)
        with self.assertRaisesRegex(ValueError, "every frozen query shard"):
            verify_query_roster(plan, ARTIFACT, docs[:1])
        with self.assertRaisesRegex(ValueError, "repeated query"):
            verify_query_roster(plan, ARTIFACT, docs + docs[:1])
        bad_features = {**docs[0][1], "features": ["different"]}
        with self.assertRaisesRegex(ValueError, "feature order"):
            verify_query_roster(plan, ARTIFACT, [(docs[0][0], bad_features), docs[1]])
        bad_value = deepcopy(docs[0][1])
        bad_value["rows"][0]["x"] = [False]
        with self.assertRaises(ValueError):
            verify_query_roster(plan, ARTIFACT, [(docs[0][0], bad_value), docs[1]])

    def test_frozen_aggregate_replay_budget_counts_missing_owners(self):
        # 1250 owners x 125 coordinates x 8 features = exact replay boundary;
        # one additional owner remains within the merge coordinate/byte caps.
        artifact = {**ARTIFACT,
                    "features": [{"name": f"x{i}", "scale": "1"} for i in range(8)],
                    "grid": [{"branch": "UP", "voltage": str(i)} for i in range(125)],
                    "weights": [{"intercept": "0", "coefficients": ["1"] * 8}] * 125}
        artifact_raw = raw(artifact)
        plan = {"artifact_sha256": digest(artifact_raw), "shards": [
            {"queries_sha256": digest(str(shard).encode()),
             "device_ids": [f"d{shard}-{i}" for i in range(625)]}
            for shard in range(2)
        ]}
        verify_aggregate_replay_budget(plan, artifact)
        plan["shards"][1]["device_ids"].append("extra")
        with self.assertRaisesRegex(ValueError, "aggregate replay work limit"):
            verify_aggregate_replay_budget(plan, artifact)
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "artifact").write_bytes(artifact_raw)
            (home / "roster").write_bytes(raw(plan))
            args = [sys.executable, str(TOOLS / "merge_saved_curve_prediction_shards.py"),
                    "roster", "artifact", "--expected-roster-sha256", digest(raw(plan))]
            legacy = subprocess.run(args, cwd=tmp, capture_output=True)
            self.assertEqual(legacy.returncode, 1, legacy.stderr)
            self.assertEqual(json.loads(legacy.stdout)["expected_devices"], 1251)
            self.assertEqual(json.loads(legacy.stdout)["received_devices"], 0)
            strict = subprocess.run([*args, "--require-aggregate-replay-budget",
                                     "--report", "not-present", "0" * 64],
                                    cwd=tmp, capture_output=True)
            self.assertEqual(strict.returncode, 2, strict.stderr)
            self.assertFalse(strict.stdout)
            self.assertIn(b"aggregate replay work limit", strict.stderr)

    def test_sparse_aggregate_preflight_matches_exact_full_replay(self):
        names = [f"x{i}" for i in range(12)]
        grid = [{"branch": "UP", "voltage": str(i)} for i in range(300)]
        # Dense dimensions suggest 1,440,000 products, but only 400
        # nonzero products exist. This also includes an intercept-only model.
        artifact = {"format": FORMAT, "features": [{"name": n, "scale": "2"} for n in names],
                    "grid": grid, "weights": [
                        None, {"intercept": "1", "coefficients": ["0"] * 12},
                        {"intercept": "1/3", "coefficients": ["0"] * 11 + ["-3/2"]},
                        *([None] * 297),
                    ]}
        artifact_raw = raw(artifact)
        plan = {"artifact_sha256": digest(artifact_raw), "shards": []}
        replay_inputs = []
        for split in range(2):
            ids = [f"S{split}-{i}" for i in range(200)]
            query = {"features": names, "rows": [{"device_id": k, "x": [2] * 12} for k in ids]}
            query_pin = digest(raw(query))
            plan["shards"].append({"device_ids": ids, "queries_sha256": query_pin})
            pred = predict_saved(artifact, query, receipt_pins={
                "artifact_sha256": plan["artifact_sha256"], "queries_sha256": query_pin})
            replay_inputs.append((query_pin, query, digest(raw(pred)), pred))
        verify_aggregate_replay_budget(plan, artifact)
        with patch("tools.merge_saved_curve_prediction_shards.MAX_REPLAY_WORK", 400), \
                patch("tools.verify_saved_ridge_shard_replay.MAX_REPLAY_WORK", 400):
            verify_aggregate_replay_budget(plan, artifact)
            out = verify(plan, artifact, replay_inputs)
        self.assertEqual(out["status"], "COMPLETE")
        self.assertEqual(out["expected_devices"], 400)
        for row in out["curves"]:
            self.assertEqual(row["curve"][:4], [None, "1", "-7/6", None])
        with patch("tools.merge_saved_curve_prediction_shards.MAX_REPLAY_WORK", 399), \
                patch("tools.verify_saved_ridge_shard_replay.MAX_REPLAY_WORK", 399):
            with self.assertRaisesRegex(ValueError, "aggregate replay work limit"):
                verify_aggregate_replay_budget(plan, artifact)
            with self.assertRaisesRegex(ValueError, "aggregate replay work limit"):
                verify(plan, artifact, replay_inputs)
            # Excluding an undelivered shard would admit this receipt; full
            # preflight above must still count every frozen owner.
            self.assertEqual(verify(plan, artifact, replay_inputs[:1])["status"], "HOLD")
        with patch("tools.merge_saved_curve_prediction_shards.MAX_CELLS", 119_999):
            with self.assertRaisesRegex(ValueError, "coordinate limit"):
                verify_aggregate_replay_budget(plan, artifact)
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "artifact").write_bytes(artifact_raw)
            (home / "roster").write_bytes(raw(plan))
            args = [sys.executable, str(TOOLS / "merge_saved_curve_prediction_shards.py"),
                    "roster", "artifact", "--expected-roster-sha256", digest(raw(plan))]
            ordinary = subprocess.run(args, cwd=tmp, capture_output=True)
            guarded = subprocess.run([*args, "--require-aggregate-replay-budget"],
                                     cwd=tmp, capture_output=True)
            self.assertEqual((guarded.returncode, guarded.stdout), (1, ordinary.stdout),
                             guarded.stderr)
            self.assertEqual(json.loads(guarded.stdout)["expected_devices"], 400)

    def test_receipt_budget_counts_escaped_bytes_and_final_newline(self):
        obj = {"metadata": "±"}
        expected = raw(obj)
        limit = len(expected) + 1
        target = "tools.merge_saved_curve_prediction_shards.MAX_BYTES"
        with patch(target, limit):
            self.assertEqual(serialize_receipt(obj), expected + b"\n")
        with patch(target, limit - 1), self.assertRaisesRegex(ValueError, "downstream pinned byte limit"):
            serialize_receipt(obj)

    def test_two_pinned_reports_cannot_emit_oversized_downstream_receipt(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            grid = [{"branch": "UP", "voltage": str(i)} for i in range(64)]
            artifact = {**ARTIFACT, "grid": grid, "weights": [
                {"intercept": "0", "coefficients": ["1"]}
            ] * len(grid)}
            (home / "artifact").write_bytes(raw(artifact))
            a = digest(raw(artifact))
            plan = {"artifact_sha256": a, "shards": []}
            chosen = []
            for n in range(2):
                ids = [f"d{n}-{i}" for i in range(60)]
                query_pin = digest(str(n).encode())
                plan["shards"].append({"device_ids": ids, "queries_sha256": query_pin})
                data = raw({"scope": "PORTABLE_MASKED_RIDGE_PREDICTION_NO_REFIT",
                            "artifact_sha256": a, "queries_sha256": query_pin, "grid": grid,
                            "curves": [{"device_id": k, "curve": ["9" * 600] * len(grid)}
                                       for k in ids]})
                self.assertLess(len(data), MAX_BYTES)
                name = f"report-{n}"
                (home / name).write_bytes(data)
                chosen.extend(("--report", name, digest(data)))
            plan_raw = raw(plan)
            (home / "roster").write_bytes(plan_raw)
            args = [sys.executable, str(TOOLS / "merge_saved_curve_prediction_shards.py"),
                    "roster", "artifact", "--expected-roster-sha256", digest(plan_raw)]
            one = subprocess.run([*args, *chosen[:3]], cwd=tmp, capture_output=True)
            self.assertEqual(one.returncode, 1, one.stderr)
            self.assertEqual(json.loads(one.stdout)["received_devices"], 60)
            result = subprocess.run([*args, *chosen], cwd=tmp, capture_output=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, b"")
            self.assertIn(b"downstream pinned byte limit", result.stderr)

    def test_actual_cli_reports_exact_bytes_order_and_hold(self):
        plan, qs = fixture()
        with TemporaryDirectory() as tmp:
            home = Path(tmp)

            def cli(tool, *args):
                return subprocess.run([sys.executable, str(TOOLS / tool), *args], cwd=tmp,
                                      capture_output=True, text=True, check=False)

            (home / "artifact").write_bytes(raw(ARTIFACT))
            (home / "roster").write_bytes(raw(plan))
            args = ["roster", "artifact", "--expected-roster-sha256", digest(raw(plan))]
            chosen = []
            for i, q in enumerate(qs):
                qpath, rpath = f"query-{i}", f"report-{i}"
                (home / qpath).write_bytes(raw(q))
                r = cli("predict_curve_from_saved_ridge.py", "predict", "artifact", qpath,
                        "--expected-artifact-sha256", plan["artifact_sha256"],
                        "--expected-queries-sha256", digest(raw(q)))
                self.assertEqual(r.returncode, 0, r.stderr)
                (home / rpath).write_bytes(r.stdout.encode())
                chosen.append(("--report", rpath, digest(r.stdout.encode())))
            tool = "merge_saved_curve_prediction_shards.py"
            first = cli(tool, *args, *chosen[0], *chosen[1])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(json.loads(first.stdout)["status"], "COMPLETE")
            self.assertEqual(first.stdout, cli(tool, *args, *chosen[1], *chosen[0]).stdout)
            strict = cli(tool, *args, "--require-aggregate-replay-budget", *chosen[0], *chosen[1])
            self.assertEqual((strict.returncode, strict.stdout), (first.returncode, first.stdout))
            hold = cli(tool, *args, *chosen[1])
            self.assertEqual(hold.returncode, 1, hold.stderr)
            self.assertEqual(json.loads(hold.stdout)["status"], "HOLD")
            verification = [part for i, q in enumerate(qs)
                            for part in ("--query", f"query-{i}", digest(raw(q)))]
            for prefix in ([], chosen[0], chosen[0] + chosen[1]):
                verified = cli(tool, *args, *prefix, *verification)
                legacy = cli(tool, *args, *prefix)
                self.assertEqual((verified.returncode, verified.stdout),
                                 (legacy.returncode, legacy.stdout), verified.stderr)
            omitted = cli(tool, *args, *chosen[0], *verification[:3])
            self.assertEqual(omitted.returncode, 2)
            self.assertEqual(omitted.stdout, "")
            self.assertIn("every frozen query shard", omitted.stderr)
            (home / "query-1").write_bytes(raw(qs[1]) + b" ")
            bad_query = cli(tool, *args, *chosen[0], *verification)
            self.assertEqual(bad_query.returncode, 2)
            self.assertEqual(bad_query.stdout, "")
            self.assertIn("SHA-256 mismatch", bad_query.stderr)
            bad = cli(tool, *args, *chosen[1][:-1], "f" * 64)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, "")
            self.assertIn("SHA-256 mismatch", bad.stderr)
            (home / "report-1").write_bytes((home / "report-1").read_bytes() + b" ")
            changed = cli(tool, *args, *chosen[1])
            self.assertEqual(changed.returncode, 2)
            self.assertIn("SHA-256 mismatch", changed.stderr)
            no_reports = cli(tool, *args)
            self.assertEqual(no_reports.returncode, 1)
            self.assertEqual(json.loads(no_reports.stdout)["received_devices"], 0)
            wrong_roster = cli(tool, *args[:-1], "a" * 64)
            self.assertEqual(wrong_roster.returncode, 2)
            self.assertIn("SHA-256 mismatch", wrong_roster.stderr)
            (home / "artifact").write_bytes(raw(ARTIFACT) + b" ")
            wrong_artifact = cli(tool, *args)
            self.assertEqual(wrong_artifact.returncode, 2)
            self.assertIn("SHA-256 mismatch", wrong_artifact.stderr)


if __name__ == "__main__":
    unittest.main()
