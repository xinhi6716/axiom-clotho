from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_frozen_ridge_delivery_coverage import MERGE_SCOPE, REPLAY_SCOPE, audit
from tools.merge_saved_curve_prediction_shards import merge
from tools.predict_curve_from_saved_ridge import FORMAT, predict_saved

TOOLS = Path(__file__).resolve().parents[1] / "tools"
GRID = [{"branch": "UP", "voltage": "0"}, {"branch": "DOWN", "voltage": "1/2"}]
ARTIFACT = {"format": FORMAT, "features": [{"name": "power", "scale": "2"}],
            "grid": GRID, "weights": [{"intercept": "0", "coefficients": ["2"]}, None]}


def raw(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return sha256(data).hexdigest()


def inputs():
    aid = sha(raw(ARTIFACT))
    queries = [{"features": ["power"], "rows": [{"device_id": k, "x": [i]}]}
               for i, k in enumerate(("001", "01", "B"), 1)]
    roster = {"artifact_sha256": aid, "shards": [
        {"queries_sha256": sha(raw(q)), "device_ids": [q["rows"][0]["device_id"]]}
        for q in queries]}
    plan = {"roster_sha256": sha(raw(roster)),
            "required": [{"device_id": "001", "grid": GRID},
                         {"device_id": "01", "grid": [GRID[0]]},
                         {"device_id": "B", "grid": [GRID[1]]}]}
    return roster, plan, queries


def receipts(queries, roster):
    out = []
    for q in queries:
        report = {**predict_saved(ARTIFACT, q), "artifact_sha256": roster["artifact_sha256"],
                  "queries_sha256": sha(raw(q))}
        out.append((sha(raw(report)), report))
    return out


class FrozenRidgeDeliveryCoverage(unittest.TestCase):
    def test_all_arrival_subsets_keep_denominators(self):
        roster, plan, queries = inputs()
        reports = receipts(queries, roster)
        for n in range(4):
            for selected in combinations(range(3), n):
                m = merge(roster, ARTIFACT, [reports[i] for i in selected])
                m["roster_sha256"] = plan["roster_sha256"]
                a = audit(m, plan)
                self.assertEqual(audit(m, plan, roster=roster), a)
                usable = sum(i in selected for i in (0, 1))
                unsupported = sum(i in selected for i in (0, 2))
                self.assertEqual(a["coverage"]["usable"], usable)
                self.assertEqual(a["coverage"]["unsupported_coordinate"], unsupported)
                self.assertEqual(a["coverage"]["missing_device"], 4 - usable - unsupported)
                self.assertEqual(a["coverage"]["planned"], 4)
                self.assertEqual(a["input_verification_scope"], MERGE_SCOPE)
                self.assertEqual(a["status"], "HOLD")  # Even a complete transport lacks DOWN.
                self.assertEqual(a["fully_usable_devices"], int(1 in selected))
                self.assertEqual(a["branches"][0]["branch"], "DOWN")
                self.assertEqual(a["branches"][0]["usable_fraction"], "0")
                self.assertEqual(a["branches"][1]["planned"], 2)

    def test_only_required_cells_matter(self):
        r, p, q = inputs()
        m = {**merge(r, ARTIFACT, receipts(q, r)), "roster_sha256": p["roster_sha256"]}
        for row in p["required"]:
            row["grid"] = [GRID[0]]
        result = audit(m, p)
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["coverage"]["usable_fraction"], "1")
        self.assertEqual(result["fully_usable_devices"], 3)

    def test_strict_missing_grid_and_inputs(self):
        r, p, q = inputs()
        m = {**merge(r, ARTIFACT, receipts(q, r)[:-1]), "roster_sha256": p["roster_sha256"]}
        for kind in ("different roster", "dropped device", "duplicate device", "unknown grid",
                     "duplicate grid", "forged total", "forged status", "forged shard", "mixed mask"):
            with self.subTest(kind=kind):
                merge_copy, plan = deepcopy(m), deepcopy(p)
                if kind == "different roster":
                    plan["roster_sha256"] = "a" * 64
                elif kind == "dropped device":
                    plan["required"].pop()
                elif kind == "duplicate device":
                    plan["required"][1] = plan["required"][0]
                elif kind == "unknown grid":
                    plan["required"][0]["grid"] = [{"branch": "UP", "voltage": "1"}]
                elif kind == "duplicate grid":
                    plan["required"][0]["grid"] = [GRID[0], GRID[0]]
                elif kind == "forged total":
                    merge_copy["received_devices"] += 1
                elif kind == "forged status":
                    merge_copy["status"] = "COMPLETE"
                elif kind == "forged shard":
                    next(s for s in merge_copy["shards"] if s["report_sha256"] is None)[
                        "missing_device_ids"] = ["01"]
                elif kind == "mixed mask":
                    merge_copy["curves"][0]["curve"][1] = "1"
                with self.assertRaises(ValueError):
                    audit(merge_copy, plan)

    def test_frozen_roster_rejects_globally_consistent_shard_mutations(self):
        r, p, q = inputs()
        m = {**merge(r, ARTIFACT, receipts(q, r)[:1]), "roster_sha256": p["roster_sha256"]}
        reference = audit(m, p, roster=r)
        for case in ("swap missing", "wrong query pin", "wrong artifact", "foreign device"):
            with self.subTest(case=case):
                forged, plan = deepcopy(m), deepcopy(p)
                if case == "swap missing":
                    a, b = [s for s in forged["shards"] if s["report_sha256"] is None]
                    a["missing_device_ids"], b["missing_device_ids"] = (
                        b["missing_device_ids"], a["missing_device_ids"])
                elif case == "wrong query pin":
                    forged["shards"][0]["queries_sha256"] = "d" * 64
                elif case == "wrong artifact":
                    forged["artifact_sha256"] = "d" * 64
                else:
                    forged["curves"][0]["device_id"] = "elsewhere"
                    plan["required"][0]["device_id"] = "elsewhere"
                self.assertEqual(audit(forged, plan)["coverage"], reference["coverage"])
                with self.assertRaisesRegex(ValueError, "frozen (shard membership|roster)"):
                    audit(forged, plan, roster=r)

    def test_frozen_roster_requires_report_to_have_a_delivered_member(self):
        _, p, singles = inputs()
        q = [{**singles[0], "rows": singles[0]["rows"] + singles[1]["rows"]}, singles[2]]
        r = {"artifact_sha256": sha(raw(ARTIFACT)), "shards": [
            {"queries_sha256": sha(raw(shard)),
             "device_ids": [row["device_id"] for row in shard["rows"]]}
            for shard in q]}
        p["roster_sha256"] = sha(raw(r))
        m = {**merge(r, ARTIFACT, receipts(q, r)[:1]), "roster_sha256": p["roster_sha256"]}
        self.assertEqual(audit(m, p, roster=r), audit(m, p))
        missing = next(s for s in m["shards"] if s["report_sha256"] is None)
        # Report count still equals received devices (two), but both delivered
        # devices belong to the other shard. The merge producer forbids empty reports.
        missing["report_sha256"] = "d" * 64
        self.assertEqual(audit(m, p)["coverage"]["planned"], 4)
        with self.assertRaisesRegex(ValueError, "report presence disagrees"):
            audit(m, p, roster=r)

    def test_frozen_artifact_detects_false_complete_from_uniform_support_fabrication(self):
        r, p, q = inputs()
        m = {**merge(r, ARTIFACT, receipts(q, r)), "roster_sha256": p["roster_sha256"]}
        self.assertEqual(audit(m, p, roster=r, artifact=ARTIFACT)["status"], "HOLD")
        for row in (fabricated := deepcopy(m))["curves"]:
            row["curve"][1] = "0"
        self.assertEqual(audit(fabricated, p, roster=r)["status"], "COMPLETE")
        with self.assertRaisesRegex(ValueError, "support mask differs from frozen artifact"):
            audit(fabricated, p, roster=r, artifact=ARTIFACT)
        with self.assertRaisesRegex(ValueError, "requires frozen roster"):
            audit(m, p, artifact=ARTIFACT)
        arbitrary_values = deepcopy(m)
        arbitrary_values["curves"][0]["curve"][0] = "47"
        self.assertEqual(audit(arbitrary_values, p, roster=r, artifact=ARTIFACT),
                         audit(m, p, roster=r, artifact=ARTIFACT))

    def test_frozen_artifact_binds_literal_grid_even_when_every_delivery_is_missing(self):
        r, p, q = inputs()
        m = {**merge(r, ARTIFACT, []), "roster_sha256": p["roster_sha256"]}
        expected = audit(m, p, roster=r, artifact=ARTIFACT)
        mutated = {**m, "grid": list(reversed(m["grid"]))}
        self.assertEqual(audit(mutated, p, roster=r), expected)
        with self.assertRaisesRegex(ValueError, "grid differs from frozen artifact"):
            audit(mutated, p, roster=r, artifact=ARTIFACT)

    def test_exact_replay_rejects_forged_values_and_missing_shards(self):
        r, p, q = inputs()
        reports = receipts(q, r)
        received = reports[:2]
        m = {**merge(r, ARTIFACT, received), "roster_sha256": p["roster_sha256"]}
        replay = [(sha(raw(qq)), qq, pin, report)
                  for qq, (pin, report) in zip(q, received)]
        baseline = audit(m, p, roster=r, artifact=ARTIFACT)
        self.assertEqual(audit(m, p, roster=r, artifact=ARTIFACT, replay_shards=replay), baseline)
        advertised = {**m, "scope": REPLAY_SCOPE, "replayed_shards": 2}
        self.assertEqual(audit(advertised, p, roster=r, artifact=ARTIFACT, replay_shards=replay)
                         ["coverage"], baseline["coverage"])
        forged = deepcopy(advertised)
        forged["curves"][0]["curve"][0] = "99"
        self.assertEqual(audit(forged, p, roster=r, artifact=ARTIFACT)["coverage"],
                         baseline["coverage"])
        for receipt, shards in [(forged, replay), (m, replay[:1]), (m, [])]:
            with self.subTest(shards=len(shards), scope=receipt["scope"]), self.assertRaisesRegex(
                    ValueError, "receipt differs from exact shard replay"):
                audit(receipt, p, roster=r, artifact=ARTIFACT, replay_shards=shards)
        substituted = deepcopy(replay)
        substituted[0][3]["curves"][0]["curve"][0] = "99"
        with self.assertRaisesRegex(ValueError, "exact prediction mismatch"):
            audit(forged, p, roster=r, artifact=ARTIFACT, replay_shards=substituted)
        empty = {**merge(r, ARTIFACT, []), "roster_sha256": p["roster_sha256"]}
        self.assertEqual(audit(empty, p, roster=r, artifact=ARTIFACT, replay_shards=[])
                         ["coverage"]["missing_device"], 4)

    def test_cli_actual_predict_merge_and_coverage(self):
        r, p, q = inputs()
        with TemporaryDirectory() as tmp:
            home = Path(tmp)

            def call(tool, *args):
                return subprocess.run([sys.executable, str(TOOLS / tool), *args], cwd=tmp,
                                      capture_output=True, check=False)

            for name, content in (("artifact", ARTIFACT), ("roster", r), ("query", q[0]), ("plan", p)):
                (home / name).write_bytes(raw(content))
            pred = call("predict_curve_from_saved_ridge.py", "predict", "artifact", "query",
                        "--expected-artifact-sha256", r["artifact_sha256"],
                        "--expected-queries-sha256", sha(raw(q[0])))
            self.assertEqual(pred.returncode, 0, pred.stderr)
            (home / "pred").write_bytes(pred.stdout)
            m = call("merge_saved_curve_prediction_shards.py", "roster", "artifact",
                     "--expected-roster-sha256", p["roster_sha256"], "--report", "pred", sha(pred.stdout))
            self.assertEqual(m.returncode, 1, m.stderr)
            (home / "merge").write_bytes(m.stdout)
            args = ["merge", "plan", "--expected-merge-sha256", sha(m.stdout),
                    "--expected-plan-sha256", sha(raw(p))]
            got = call("audit_frozen_ridge_delivery_coverage.py", *args)
            self.assertEqual(got.returncode, 1, got.stderr)
            self.assertEqual(json.loads(got.stdout)["coverage"],
                             {"planned": 4, "usable": 1, "missing_device": 2,
                              "unsupported_coordinate": 1, "usable_fraction": "1/4"})
            replay = call("verify_saved_ridge_shard_replay.py", "roster", "artifact",
                          "--expected-roster-sha256", p["roster_sha256"],
                          "--shard", "query", sha(raw(q[0])), "pred", sha(pred.stdout))
            self.assertEqual(replay.returncode, 1, replay.stderr)
            (home / "merge").write_bytes(replay.stdout)
            args[3] = sha(replay.stdout)
            checked = call("audit_frozen_ridge_delivery_coverage.py", *args, "--roster", "roster")
            self.assertEqual(checked.returncode, 1, checked.stderr)
            coverage = json.loads(checked.stdout)
            self.assertEqual(coverage["coverage"], json.loads(got.stdout)["coverage"])
            self.assertEqual(coverage["input_verification_scope"], REPLAY_SCOPE)
            self.assertIs(coverage["frozen_roster_membership_verified"], True)
            strict = call("audit_frozen_ridge_delivery_coverage.py", *args,
                          "--roster", "roster", "--artifact", "artifact")
            self.assertEqual(strict.returncode, 1, strict.stderr)
            self.assertTrue(json.loads(strict.stdout)["frozen_artifact_grid_support_verified"])
            self.assertNotIn("frozen_artifact_grid_support_verified", coverage)
            replay_args = ["--roster", "roster", "--artifact", "artifact",
                           "--require-exact-replay", "--replay-shard", "query",
                           sha(raw(q[0])), "pred", sha(pred.stdout)]
            exact = call("audit_frozen_ridge_delivery_coverage.py", *args, *replay_args)
            self.assertEqual(exact.returncode, 1, exact.stderr)
            self.assertTrue(json.loads(exact.stdout)["delivered_values_replayed_no_refit"])
            wrong_report_pin = call("audit_frozen_ridge_delivery_coverage.py", *args,
                                    *replay_args[:-1], "0" * 64)
            self.assertEqual(wrong_report_pin.returncode, 2)
            self.assertIn(b"SHA-256 mismatch", wrong_report_pin.stderr)
            self.assertEqual(wrong_report_pin.stdout, b"")
            fake_receipt = json.loads(replay.stdout)
            fake_receipt["curves"][0]["curve"][0] = "99"
            (home / "fake").write_bytes(raw(fake_receipt))
            forged = call("audit_frozen_ridge_delivery_coverage.py", "fake", "plan",
                          "--expected-merge-sha256", sha(raw(fake_receipt)),
                          "--expected-plan-sha256", sha(raw(p)), *replay_args)
            self.assertEqual(forged.returncode, 2)
            self.assertIn(b"receipt differs from exact shard replay", forged.stderr)
            self.assertEqual(forged.stdout, b"")
            unbound = call("audit_frozen_ridge_delivery_coverage.py", *args, "--artifact", "artifact")
            self.assertEqual(unbound.returncode, 2)
            self.assertIn(b"requires --roster", unbound.stderr)
            (home / "artifact").write_bytes(raw(ARTIFACT) + b"\n")
            bad_artifact = call("audit_frozen_ridge_delivery_coverage.py", *args,
                                "--roster", "roster", "--artifact", "artifact")
            self.assertEqual(bad_artifact.returncode, 2)
            self.assertIn(b"SHA-256 mismatch", bad_artifact.stderr)
            self.assertEqual(bad_artifact.stdout, b"")
            (home / "roster").write_bytes(raw(r) + b"\n")
            invalid_roster = call("audit_frozen_ridge_delivery_coverage.py", *args, "--roster", "roster")
            self.assertEqual(invalid_roster.returncode, 2)
            self.assertIn(b"SHA-256 mismatch", invalid_roster.stderr)
            self.assertEqual(invalid_roster.stdout, b"")
            receipt = json.loads(replay.stdout)
            for count in (True, 0, 2):
                mutated = {**receipt, "replayed_shards": count}
                with self.assertRaisesRegex(ValueError, "replayed shard count"):
                    audit(mutated, p)
            with self.assertRaises(ValueError):
                audit({**receipt, "scope": MERGE_SCOPE}, p)
            (home / "plan").write_bytes(raw(p) + b"\n")
            bad = call("audit_frozen_ridge_delivery_coverage.py", *args)
            self.assertEqual(bad.returncode, 2)
            self.assertIn(b"SHA-256 mismatch", bad.stderr)
            self.assertEqual(bad.stdout, b"")


if __name__ == "__main__":
    unittest.main()
