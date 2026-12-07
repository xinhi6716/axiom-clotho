import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import verify_saved_ridge_shard_replay as replay
from tools.prepare_portable_ridge_queries import compile_queries
from tools.predict_curve_from_saved_ridge import MAX_BYTES


class ShardReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.artifact = {
            "format": "MASKED_RIDGE_BRANCH_WEIGHTS_V1", "features": [{"name": "x", "scale": "2"}],
            "grid": [{"branch": "up", "voltage": "0"}, {"branch": "up", "voltage": "1/2"}],
            "weights": [{"intercept": "1/3", "coefficients": ["3/2"]}, None],
        }
        self.a_path, self.a_pin = self.save("artifact", self.artifact)
        self.q1 = {"features": ["x"], "rows": [{"device_id": "A", "x": ["1/2"]},
                                              {"device_id": "01", "x": ["3/4"]}]}
        self.q2 = {"features": ["x"], "rows": [{"device_id": "B", "x": [-1]}]}
        self.q1_path, self.q1_pin = self.save("q1", self.q1)
        self.q2_path, self.q2_pin = self.save("q2", self.q2)
        self.plan = {"artifact_sha256": self.a_pin, "shards": [
            {"queries_sha256": self.q1_pin, "device_ids": ["A", "01"]},
            {"queries_sha256": self.q2_pin, "device_ids": ["B"]},
        ]}
        self.roster_path, self.roster_pin = self.save("roster", self.plan)
        self.r1 = self.report(self.q1_path, self.q1_pin)
        self.r2 = self.report(self.q2_path, self.q2_pin)

    def save(self, name, doc):
        path = self.path / (name + ".json")
        raw = json.dumps(doc, indent=1).encode()
        path.write_bytes(raw)
        return str(path), hashlib.sha256(raw).hexdigest()

    def report(self, path, pin):
        out = subprocess.check_output([
            sys.executable, "-m", "tools.predict_curve_from_saved_ridge", "predict", self.a_path,
            path, "--expected-artifact-sha256", self.a_pin, "--expected-queries-sha256", pin,
        ])
        return json.loads(out)

    def call(self, *shards, queries=(), sources=(), eligible=None, layouts=(),
             require_order=False, require_spelling=False, require_compiler_bytes=False,
             require_compiler_replayable=False, require_complete_merge=False,
             require_any_merge=False):
        cmd = [sys.executable, "-m", "tools.verify_saved_ridge_shard_replay", self.roster_path,
               self.a_path, "--expected-roster-sha256", self.roster_pin]
        for sh in shards:
            cmd.extend(("--shard", *sh))
        for query in queries:
            cmd.extend(("--query", *query))
        for source in sources:
            cmd.extend(("--source-csv", *source))
        for layout in layouts:
            cmd.extend(("--source-csv-layout", *layout))
        if require_order:
            cmd.append("--require-source-record-order")
        if require_spelling:
            cmd.append("--require-source-feature-spelling")
        if require_compiler_bytes:
            cmd.append("--require-compiler-query-bytes")
        if require_compiler_replayable:
            cmd.append("--require-compiler-replayable")
        if require_complete_merge:
            cmd.append("--require-complete-merged-receipt")
        if require_any_merge:
            cmd.append("--require-any-merged-receipt")
        if eligible is not None:
            cmd.extend(("--eligible-roster", *eligible))
        return subprocess.run(cmd, text=True, capture_output=True, check=False)

    def shard(self, i):
        if i == 1:
            return self.q1_path, self.q1_pin, *self.save("r1", self.r1)
        return self.q2_path, self.q2_pin, *self.save("r2", self.r2)

    def test_compiler_byte_provenance_replays_real_cli_and_rejects_semantic_repin(self):
        raw = b"\xef\xbb\xbfx,chip\r\n2/4,A\r\n3/4,01\r\n"
        path = self.path / "original.csv"
        path.write_bytes(raw)
        csv_pin = hashlib.sha256(raw).hexdigest()
        cmd = [sys.executable, "-m", "tools.prepare_portable_ridge_queries",
               self.a_path, str(path), "--expected-artifact-sha256", self.a_pin,
               "--expected-csv-sha256", csv_pin, "--id-column", "chip", "--allow-utf8-bom"]
        canonical = subprocess.check_output(cmd)
        query_path = self.path / "frozen-query.json"
        for index, content in enumerate((canonical, canonical.rstrip(b"\n"), b" " + canonical)):
            with self.subTest(index=index):
                query_path.write_bytes(content)
                pin = hashlib.sha256(content).hexdigest()
                self.plan["shards"] = [{"queries_sha256": pin, "device_ids": ["A", "01"]}]
                self.roster_path, self.roster_pin = self.save("single-plan", self.plan)
                options = dict(queries=((str(query_path), pin),),
                               sources=((pin, str(path), csv_pin),),
                               layouts=((pin, "chip", "utf-8-sig"),),
                               require_order=True, require_spelling=True)
                regular = self.call(**options)
                self.assertEqual(regular.returncode, 1, regular.stderr)
                strict = self.call(**options, require_compiler_bytes=True)
                self.assertEqual(strict.returncode, 1 if index == 0 else 2, strict.stderr)
                if index:
                    self.assertEqual(strict.stdout, "")
                    self.assertIn("differ from canonical compiler output", strict.stderr)
                else:
                    report = self.report(str(query_path), pin)
                    args = (str(query_path), pin, *self.save("replayed-report", report))
                    complete = self.call(args, **options, require_compiler_bytes=True)
                    self.assertEqual(complete.returncode, 0, complete.stderr)
        missing = self.call(require_compiler_bytes=True)
        self.assertEqual((missing.returncode, missing.stdout), (2, ""))
        self.assertIn("requires --source-csv", missing.stderr)

    def test_compiler_byte_provenance_checks_budget_even_when_no_report_is_available(self):
        names = [f"x{i}" for i in range(12)]
        artifact = {
            "format": self.artifact["format"],
            "features": [{"name": n, "scale": "1"} for n in names],
            "grid": [{"branch": "up", "voltage": str(i)} for i in range(512)],
            "weights": [{"intercept": "0", "coefficients": ["1"] * 12}] * 512,
        }
        rows = [dict(device_id=f"d{i}", x=["1"] * 12) for i in range(204)]
        a, pin_a = self.save("dense-artifact", artifact)
        data = replay.serialize_receipt(dict(features=names, rows=rows))
        query = self.path / "oversize-compiler-input.json"
        query.write_bytes(data)
        pin = hashlib.sha256(data).hexdigest()
        plan = dict(artifact_sha256=pin_a, shards=[
            dict(queries_sha256=pin, device_ids=[row["device_id"] for row in rows])
        ])
        self.a_path = a
        self.roster_path, self.roster_pin = self.save("dense-roster", plan)
        raw = ("device_id," + ",".join(names) + "\n").encode()
        raw += b"".join((r["device_id"] + ",1" * 12 + "\n").encode() for r in rows)
        options = dict(queries=((str(query), pin),), sources=(self.source(pin, "dense-csv", raw),),
                       require_order=True, require_spelling=True)
        regular = self.call(**options)
        self.assertEqual(regular.returncode, 1, regular.stderr)
        strict = self.call(**options, require_compiler_bytes=True)
        self.assertEqual((strict.returncode, strict.stdout), (2, ""))
        self.assertIn("predictor row or work limit", strict.stderr)

    def test_full_compiler_replayability_distinguishes_unreported_arithmetic_failure(self):
        self.artifact["features"][0]["scale"] = "1"
        self.artifact["weights"][0] = {"intercept": "0", "coefficients": [str(2**2047)]}
        self.a_path, self.a_pin = self.save("full-preflight-artifact", self.artifact)
        source = self.path / "preflight.csv"
        query = self.path / "preflight.json"
        self.plan["artifact_sha256"] = self.a_pin
        self.plan["shards"] = self.plan["shards"][:1]
        for bad in (False, True):
            with self.subTest(bad=bad):
                raw = b"device_id,x\nA,1\n01," + (b"2" if bad else b"1") + b"\n"
                source.write_bytes(raw)
                source_pin = hashlib.sha256(raw).hexdigest()
                argv = [sys.executable, "-m", "tools.prepare_portable_ridge_queries",
                        self.a_path, str(source), "--expected-artifact-sha256", self.a_pin,
                        "--expected-csv-sha256", source_pin]
                compiled = subprocess.check_output(argv)
                compiler_preflight = subprocess.run(
                    [*argv, "--require-replayable"], capture_output=True, check=False)
                self.assertEqual(compiler_preflight.returncode, 2 if bad else 0)
                query.write_bytes(compiled)
                query_pin = hashlib.sha256(compiled).hexdigest()
                self.plan["shards"][0]["queries_sha256"] = query_pin
                self.roster_path, self.roster_pin = self.save("full-preflight-roster", self.plan)
                options = {"queries": [(str(query), query_pin)],
                           "sources": [(query_pin, str(source), source_pin)]}
                byte_only = self.call(**options, require_compiler_bytes=True)
                self.assertEqual(byte_only.returncode, 1, byte_only.stderr)
                exact = self.call(**options, require_compiler_replayable=True)
                if bad:
                    self.assertEqual(exact.returncode, 2, exact.stderr)
                    self.assertIn("arithmetic budget", exact.stderr)
                    self.assertEqual(exact.stdout, "")
                else:
                    self.assertEqual(exact.returncode, 1, exact.stderr)
                    self.assertEqual(exact.stdout, byte_only.stdout)
                    self.assertEqual(json.loads(exact.stdout)["received_devices"], 0)

        missing = self.call(require_compiler_replayable=True)
        self.assertEqual(missing.returncode, 2)
        self.assertIn("requires --source-csv", missing.stderr)

    def test_merged_size_preflight_distinguishes_individually_replayable_shards(self):
        self.artifact["grid"] = [{"branch": "up", "voltage": str(i)} for i in range(512)]
        self.artifact["weights"] = [{"intercept": str(2**2047), "coefficients": ["0"]}] * 512
        self.a_path, self.a_pin = self.save("large-curve-artifact", self.artifact)
        self.plan = {"artifact_sha256": self.a_pin, "shards": []}
        queries, sources = [], []
        for prefix in ("left", "right"):
            ids = [f"{prefix}{i}" for i in range(8)]
            raw = ("device_id,x\n"+"".join(f"{key},1\n" for key in ids)).encode()
            query_raw = replay.serialize_receipt(compile_queries(self.artifact, raw))
            query = self.path / (prefix + ".json")
            query.write_bytes(query_raw)
            pin = hashlib.sha256(query_raw).hexdigest()
            self.plan["shards"].append({"queries_sha256": pin, "device_ids": ids})
            queries.append((str(query), pin))
            sources.append(self.source(pin, prefix, raw))
        self.roster_path, self.roster_pin = self.save("large-curve-roster", self.plan)
        opts = dict(queries=queries, sources=sources)
        individually = self.call(**opts, require_compiler_replayable=True)
        self.assertEqual(individually.returncode, 1, individually.stderr)
        self.assertEqual(json.loads(individually.stdout)["received_devices"], 0)
        joint = self.call(**opts, require_complete_merge=True)
        self.assertEqual((joint.returncode, joint.stdout), (2, ""))
        self.assertIn("complete merged replay receipt exceeds", joint.stderr)

    def test_partial_merge_size_can_exceed_complete_even_with_exact_predictions(self):
        docs, sources, queries, inputs = [], [], [], []
        self.plan["shards"] = []
        for i, ids in enumerate((["retained-A", "x"*80, "z"*80, "a", "b"],
                                 ["retained-B", "y"*80, "c", "d", "e"])):
            raw = ("device_id,x\n"+"".join(f"{x},{j}\n" for j,x in enumerate(ids))).encode()
            q = compile_queries(self.artifact, raw)
            content = replay.serialize_receipt(q)
            pin = hashlib.sha256(content).hexdigest()
            path = self.path / f"partial-merge{i}.json"
            path.write_bytes(content)
            self.plan["shards"].append({"queries_sha256": pin, "device_ids": ids})
            docs.append((pin, q))
            queries.append((str(path), pin))
            sources.append(self.source(pin, f"partial-merge{i}", raw))
            prediction = replay.predict_saved(self.artifact, q, receipt_pins={
                "artifact_sha256": self.a_pin, "queries_sha256": pin})
            inputs.append((pin, q, str(i)*64, prediction))
        self.roster_path, self.roster_pin = self.save("partial-merge-roster", self.plan)

        def size(received):
            shown = []
            for p, q, report_pin, report in inputs:
                curves = [r for r in report["curves"] if r["device_id"] in received]
                if curves:
                    shown.append((p, q, report_pin, dict(report, curves=curves)))
            receipt = replay.verify(self.plan, self.artifact, shown)
            receipt["roster_sha256"] = self.roster_pin
            return len(replay.serialize_receipt(receipt))

        ids = [x for shard in self.plan["shards"] for x in shard["device_ids"]]
        full_size = size(set(ids))
        largest = max(size({x for x, delivered in zip(ids, mask, strict=True) if delivered})
                      for mask in product((False, True), repeat=len(ids)))
        self.assertGreater(largest, full_size)
        # Every partial receipt has a one-digit owner count; the previous
        # upper bound based on the fixed two-digit header rejected this rail.
        summaries = [replay.shard_partial_options([
            (row["device_id"], len(json.dumps(row["curve"], separators=(",", ":"))))
            for row in prediction["curves"]]) for _, _, _, prediction in inputs]
        self.assertEqual(full_size+sum(best for best, _ in summaries)-4, largest+1)
        self.assertEqual(full_size+replay.exact_partial_growth(summaries, len(ids)), largest)
        for cap in (largest-1, largest):
            with self.subTest(cap=cap), patch.object(replay, "MAX_BYTES", cap):
                replay.verify_query_sources(self.plan, self.artifact, docs, sources,
                                            require_complete_merged_receipt=True)
                if cap < largest:
                    with self.assertRaisesRegex(ValueError, "every partial merged replay receipt"):
                        replay.verify_query_sources(self.plan, self.artifact, docs, sources,
                                                    require_any_merged_receipt=True)
                else:
                    replay.verify_query_sources(self.plan, self.artifact, docs, sources,
                                                require_any_merged_receipt=True)
        ordinary = self.call(queries=queries, sources=sources)
        verified = self.call(queries=queries, sources=sources, require_any_merge=True)
        self.assertEqual((verified.returncode, verified.stdout), (1, ordinary.stdout), verified.stderr)
        self.assertEqual(json.loads(verified.stdout)["received_devices"], 0)
        missing = self.call(require_any_merge=True)
        self.assertEqual((missing.returncode, missing.stdout), (2, ""))
        self.assertIn("requires --source-csv", missing.stderr)

    def test_complete_merge_preflight_measures_exact_boundary_without_credit(self):
        docs, sources, queries = [], [], []
        for index, raw in enumerate((b"device_id,x\nA,1/2\n01,3/4\n", b"device_id,x\nB,-1\n")):
            compiled = compile_queries(self.artifact, raw)
            query_raw = replay.serialize_receipt(compiled)
            pin = hashlib.sha256(query_raw).hexdigest()
            docs.append((pin, compiled))
            query_path = self.path / f"merge-boundary{index}.json"
            query_path.write_bytes(query_raw)
            queries.append((str(query_path), pin))
            sources.append(self.source(pin, f"merge-boundary{index}", raw))
            self.plan["shards"][index]["queries_sha256"] = pin
        reports = [replay.predict_saved(self.artifact, q, receipt_pins={
            "artifact_sha256": self.a_pin, "queries_sha256": p}) for p, q in docs]
        true_receipt = replay.verify(self.plan, self.artifact, (
            (p, q, str(i)*64, report)
            for i, ((p, q), report) in enumerate(zip(docs, reports, strict=True))))
        true_receipt["roster_sha256"] = self.roster_pin
        actual = len(replay.serialize_receipt(true_receipt))
        for cap in (actual, actual-1):
            with self.subTest(cap=cap), patch.object(replay, "MAX_BYTES", cap):
                if cap < actual:
                    with self.assertRaisesRegex(ValueError, "complete merged replay receipt exceeds"):
                        replay.verify_query_sources(self.plan, self.artifact, docs, sources,
                                                    require_complete_merged_receipt=True)
                else:
                    replay.verify_query_sources(self.plan, self.artifact, docs, sources,
                                                require_complete_merged_receipt=True)
        self.roster_path, self.roster_pin = self.save("exact-merge-boundary", self.plan)
        ordinary = self.call(queries=queries, sources=sources)
        qualified = self.call(queries=queries, sources=sources, require_complete_merge=True)
        self.assertEqual((qualified.returncode, qualified.stdout), (1, ordinary.stdout), qualified.stderr)
        self.assertEqual(json.loads(qualified.stdout)["received_devices"], 0)
        missing = self.call(require_complete_merge=True)
        self.assertEqual((missing.returncode, missing.stdout), (2, ""))
        self.assertIn("requires --source-csv", missing.stderr)

    def test_source_layout_replays_compiler_bom_and_custom_identity_only_when_declared(self):
        first = b"\xef\xbb\xbfx,chip\r\n0.75,01\r\n0.5,A\r\n"
        second = b"device_id,x\nB,-1\n"
        compiled = compile_queries(self.artifact, first, "chip", allow_utf8_bom=True)
        self.assertEqual([r["device_id"] for r in compiled["rows"]], ["01", "A"])
        self.q1_path, self.q1_pin = self.save("compiler-query", compiled)
        self.plan["shards"][0]["queries_sha256"] = self.q1_pin
        self.roster_path, self.roster_pin = self.save("compiler-roster", self.plan)
        self.r1 = self.report(self.q1_path, self.q1_pin)
        p1, p2 = self.path / "one.csv", self.path / "two.csv"
        p1.write_bytes(first)
        p2.write_bytes(second)
        def attach(p, pin):
            return pin, str(p), hashlib.sha256(p.read_bytes()).hexdigest()
        queries = ((self.q1_path, self.q1_pin), (self.q2_path, self.q2_pin))
        sources = (attach(p1, self.q1_pin), attach(p2, self.q2_pin))
        good = (self.q1_pin, "chip", "utf-8-sig")
        for layouts in ((), ((self.q1_pin, "chip", "utf-8"),),
                        ((self.q1_pin, "device_id", "utf-8-sig"),),
                        (good, good), ((self.q1_pin, "x", "utf-8-sig"),),
                        ((self.q1_pin, "chip", "utf-16"),),
                        ((self.q2_pin, "chip", "utf-8-sig"),)):
            result = self.call(queries=queries, sources=sources, layouts=layouts)
            self.assertEqual((result.returncode, result.stdout), (2, ""), (layouts, result.stderr))
        result = self.call(self.shard(1), self.shard(2), queries=queries, sources=sources, layouts=(good,))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["received_devices"], 3)
        self.assertEqual(self.call(queries=queries, layouts=(good,)).returncode, 2)
        p1.write_bytes(first.replace(b"0.75", b"0.25"))
        result = self.call(queries=queries, sources=sources, layouts=(good,))
        self.assertIn("independently pinned SHA-256", result.stderr)
        result = self.call(queries=queries, sources=(attach(p1, self.q1_pin), sources[1]),
                           layouts=(good,))
        self.assertIn("owner/feature assignment differs", result.stderr)

    def test_matches_existing_cli_and_exact_independent_oracle(self):
        self.r1["curves"].reverse()
        s1, s2 = self.shard(1), self.shard(2)
        result = self.call(s2, s1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, self.call(s1, s2).stdout)
        doc = json.loads(result.stdout)
        self.assertEqual((doc["status"], doc["replayed_shards"]), ("COMPLETE", 2))
        self.assertEqual([(r["device_id"], r["curve"]) for r in doc["curves"]],
                         [("01", ["43/48", None]), ("A", ["17/24", None]), ("B", ["-5/12", None])])

    def test_partial_and_missing_preserve_roster(self):
        self.r1["curves"] = self.r1["curves"][:1]
        result = self.call(self.shard(1))
        self.assertEqual(result.returncode, 1, result.stderr)
        doc = json.loads(result.stdout)
        self.assertEqual(doc["status"], "HOLD")
        self.assertEqual(doc["received_devices"], 1)
        self.assertEqual([r["status"] for r in doc["curves"]],
                         ["PREDICTED", "MISSING_PREDICTION", "MISSING_PREDICTION"])
        empty = self.call()
        self.assertEqual(empty.returncode, 1, empty.stderr)
        self.assertEqual(json.loads(empty.stdout)["received_devices"], 0)

    def test_full_pinned_query_roster_checks_unreported_shards_without_refitting(self):
        q1 = (self.q1_path, self.q1_pin)
        q2 = (self.q2_path, self.q2_pin)
        s1 = self.shard(1)
        baseline = self.call(s1)
        full = self.call(s1, queries=[q2, q1])
        self.assertEqual((full.returncode, full.stdout), (1, baseline.stdout), full.stderr)
        result = json.loads(full.stdout)
        self.assertEqual(result["expected_devices"], 3)
        self.assertEqual(result["received_devices"], 2)
        self.assertEqual(result["replayed_shards"], 1)
        self.assertEqual(self.call(queries=[q1, q2]).returncode, 1)

        incomplete = self.call(s1, queries=[q1])
        self.assertEqual((incomplete.returncode, incomplete.stdout), (2, ""))
        self.assertIn("requires every frozen query shard", incomplete.stderr)

        self.plan["shards"][1]["device_ids"] = ["UNRELATED"]
        self.roster_path, self.roster_pin = self.save("wrong-roster", self.plan)
        self.assertEqual(self.call(s1).returncode, 1)  # No independent query evidence for shard 2.
        wrong = self.call(s1, queries=[q1, q2])
        self.assertEqual((wrong.returncode, wrong.stdout), (2, ""))
        self.assertIn("query devices do not match frozen shard roster", wrong.stderr)

        Path(self.q2_path).write_bytes(Path(self.q2_path).read_bytes() + b"\n")
        badpin = self.call(s1, queries=[q1, q2])
        self.assertEqual((badpin.returncode, badpin.stdout), (2, ""))
        self.assertIn("external SHA-256 mismatch", badpin.stderr)

    def source(self, pin, name, raw):
        path = self.path / (name + ".csv")
        path.write_bytes(raw)
        return pin, str(path), hashlib.sha256(raw).hexdigest()

    def test_source_check_detects_pre_freeze_owner_vector_swap(self):
        # All pins and exact predictions are internally consistent after a
        # pre-freeze owner/vector transposition. Only source replay catches it.
        first, second = self.q1["rows"]
        first["x"], second["x"] = second["x"], first["x"]
        self.q1_path, self.q1_pin = self.save("swapped-query", self.q1)
        self.plan["shards"][0]["queries_sha256"] = self.q1_pin
        self.roster_path, self.roster_pin = self.save("swapped-roster", self.plan)
        self.r1 = self.report(self.q1_path, self.q1_pin)
        queries = [(self.q1_path, self.q1_pin), (self.q2_path, self.q2_pin)]
        sources = [
            self.source(self.q1_pin, "q1-original", b"device_id,x\nA,0.5\n01,0.75\n"),
            self.source(self.q2_pin, "q2-original", b"device_id,x\nB,-1\n"),
        ]
        shards = (self.shard(1), self.shard(2))
        self.assertEqual(self.call(*shards, queries=queries).returncode, 0)
        out = self.call(*shards, queries=queries, sources=sources)
        self.assertEqual((out.returncode, out.stdout), (2, ""))
        self.assertIn("owner/feature assignment differs", out.stderr)

    def test_source_replay_covers_every_frozen_query_and_respects_exact_semantics(self):
        queries = [(self.q1_path, self.q1_pin), (self.q2_path, self.q2_pin)]
        sources = [
            self.source(self.q1_pin, "q1-input", b"x,device_id\n0.75,01\n0.5,A\n"),
            self.source(self.q2_pin, "q2-input", b"device_id,x\nB,-1.00\n"),
        ]
        s = self.shard(1)
        baseline = self.call(s)
        self.assertEqual(baseline.returncode, 1)
        checked = self.call(s, queries=queries[::-1], sources=sources)
        self.assertEqual((checked.returncode, checked.stdout), (1, baseline.stdout), checked.stderr)
        malformed = self.source(self.q2_pin, "bad-csv", b'device_id,x\n"B,-1\n')
        controls = [
            ([], sources, "requires --query"),
            (queries[:1], sources, "requires every frozen query shard"),
            (queries, sources[:1], "CSV for every frozen query shard"),
            (queries, [*sources, sources[0]], "duplicate source binding"),
            (queries, [sources[0], malformed], "unexpected end of data"),
        ]
        for qs, src, error in controls:
            with self.subTest(error=error):
                out = self.call(s, queries=qs, sources=src)
                self.assertEqual((out.returncode, out.stdout), (2, ""))
                self.assertIn(error, out.stderr)
        Path(sources[1][1]).write_bytes(b"device_id,x\nB,-1.0\n")
        bad = self.call(s, queries=queries, sources=sources)
        self.assertEqual((bad.returncode, bad.stdout), (2, ""))
        self.assertIn("independently pinned SHA-256", bad.stderr)

    def test_pinned_source_can_require_compiler_order_without_requiring_numeric_spelling(self):
        raw = b"\xef\xbb\xbfx,chip\r\n0.75,01\r\n0.5,A\r\n"
        compiled = compile_queries(self.artifact, raw, "chip", allow_utf8_bom=True)
        expected = [row["device_id"] for row in compiled["rows"]]
        self.assertEqual(expected, ["01", "A"])
        # Existing query has exact A and 01 values with distinct numeric
        # spellings in a different order. Recomputed reports still agree.
        q2 = (self.q2_path, self.q2_pin)
        q1 = (self.q1_path, self.q1_pin)
        s2 = self.source(self.q2_pin, "ordered-second", b"device_id,x\nB,-1.0\n")
        s1 = self.source(self.q1_pin, "pinned-first", raw)
        layout = ((self.q1_pin, "chip", "utf-8-sig"),)
        out = self.call(self.shard(1), self.shard(2), queries=[q1, q2], sources=[s1, s2],
                        layouts=layout)
        self.assertEqual(out.returncode, 0, out.stderr)
        rejected = self.call(self.shard(1), self.shard(2), queries=[q2, q1], sources=[s1, s2],
                             layouts=layout, require_order=True)
        self.assertEqual((rejected.returncode, rejected.stdout), (2, ""))
        self.assertIn("record order differs", rejected.stderr)
        missing = self.call(queries=[q1, q2], require_order=True)
        self.assertEqual((missing.returncode, missing.stdout), (2, ""))
        self.assertIn("requires --source-csv", missing.stderr)

        self.q1["rows"].reverse()
        self.q1_path, self.q1_pin = q1 = self.save("ordered-query", self.q1)
        self.plan["shards"][0]["queries_sha256"] = self.q1_pin
        self.roster_path, self.roster_pin = self.save("ordered-roster", self.plan)
        self.r1 = self.report(*q1)
        s1 = self.source(self.q1_pin, "pinned-first", raw)
        accepted = self.call(self.shard(2), self.shard(1), queries=[q2, q1], sources=[s2, s1],
                             layouts=[(self.q1_pin, "chip", "utf-8-sig")], require_order=True)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        for receipt in (out, accepted):
            self.assertEqual(json.loads(receipt.stdout)["received_devices"], 3)

    def test_opt_in_feature_spelling_requires_decoded_csv_text_even_without_predictions(self):
        raw = b'\xef\xbb\xbfx,chip\r\n"2/4",A\r\n0075e-2,01\r\n'
        other = b"device_id,x\nB,-01\n"
        compiled = compile_queries(self.artifact, raw, "chip", allow_utf8_bom=True)
        full_second = compile_queries(self.artifact, other)
        q2 = self.save("spelling-second", full_second)
        self.plan["shards"][1]["queries_sha256"] = q2[1]
        for change in ("0.5", 0.5, "1/2", "2/4", "0.51"):
            with self.subTest(change=change):
                queries = {**compiled, "rows": [{**compiled["rows"][0], "x": [change]},
                                               compiled["rows"][1]]}
                q1 = self.save("spelling-first", queries)
                self.plan["shards"][0]["queries_sha256"] = q1[1]
                self.roster_path, self.roster_pin = self.save("spelling-plan", self.plan)
                src = (self.source(q1[1], "spelling-first-source", raw),
                       self.source(q2[1], "spelling-second-source", other))
                options = dict(queries=[q1, q2], sources=src,
                               layouts=[(q1[1], "chip", "utf-8-sig")], require_order=True)
                old = self.call(**options)
                strict = self.call(**options, require_spelling=True)
                if change == "0.51":
                    self.assertEqual(old.returncode, 2)
                    self.assertEqual(strict.returncode, 2)
                    self.assertIn("owner/feature assignment differs", strict.stderr)
                else:
                    self.assertEqual(old.returncode, 1, old.stderr)
                    self.assertEqual(strict.returncode, 1 if change == "2/4" else 2, strict.stderr)
                    if change != "2/4":
                        self.assertEqual(strict.stdout, "")
                        self.assertIn("feature spelling differs", strict.stderr)
                    else:
                        self.assertEqual(json.loads(strict.stdout)["received_devices"], 0)
        missing = self.call(require_spelling=True)
        self.assertEqual((missing.returncode, missing.stdout), (2, ""))
        self.assertIn("requires --source-csv", missing.stderr)

    def test_large_source_shard_validates_without_charging_omitted_prediction_work(self):
        ids = [f"device-{i}" for i in range(900)]
        names = [f"x{i}" for i in range(12)]
        grid = [{"branch": "up", "voltage": str(i)} for i in range(128)]
        self.assertGreater(len(ids) * len(names) * len(grid), replay.MAX_REPLAY_WORK)
        self.assertLess(len(ids) * len(grid), replay.MAX_CELLS)
        self.a_path, self.a_pin = self.save("wide-artifact", {
            "format": "MASKED_RIDGE_BRANCH_WEIGHTS_V1",
            "features": [{"name": name, "scale": "1"} for name in names],
            "grid": grid,
            "weights": [{"intercept": "1", "coefficients": ["0"] * len(names)}] * len(grid),
        })
        qp, qpin = self.save("large-query", {
            "features": names, "rows": [{"device_id": k, "x": [0] * len(names)} for k in ids],
        })
        self.roster_path, self.roster_pin = self.save("large-roster", {
            "artifact_sha256": self.a_pin, "shards": [{"device_ids": ids, "queries_sha256": qpin}],
        })
        eligible = self.save("large-eligible", {"device_ids": ids[::-1]})
        rows = [",".join(["device_id", *names])]
        rows.extend(k + ",0" * len(names) for k in ids[::-1])
        source = self.source(qpin, "large-source", ("\n".join(rows) + "\n").encode())
        rp, rpin = self.save("single-delivered", {
            "scope": self.r1["scope"], "artifact_sha256": self.a_pin, "queries_sha256": qpin,
            "grid": grid, "curves": [{"device_id": ids[0], "curve": ["1"] * len(grid)}],
        })
        for shards, received in [((), 0), (((qp, qpin, rp, rpin),), 1)]:
            with self.subTest(received=received):
                result = self.call(*shards, queries=[(qp, qpin)], sources=[source], eligible=eligible)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual((json.loads(result.stdout)["expected_devices"],
                                  json.loads(result.stdout)["received_devices"]), (900, received))
        # A bad omitted owner still fails source validation, not merely
        # arithmetic for claimed rows.
        rows[1] = ids[-1] + ",1" + ",0" * (len(names) - 1)
        corrupt = self.source(qpin, "large-corrupt", ("\n".join(rows) + "\n").encode())
        rejected = self.call((qp, qpin, rp, rpin), queries=[(qp, qpin)], sources=[corrupt],
                             eligible=eligible)
        self.assertEqual((rejected.returncode, rejected.stdout), (2, ""))
        self.assertIn("owner/feature assignment differs", rejected.stderr)

    def test_independent_eligible_roster_catches_coherent_shard_and_source_omission(self):
        eligible = self.save("independent-cohort", {"device_ids": ["B", "01", "A"]})
        q1, q2 = (self.q1_path, self.q1_pin), (self.q2_path, self.q2_pin)
        src1 = self.source(self.q1_pin, "src1", b"device_id,x\nA,0.5\n01,0.75\n")
        src2 = self.source(self.q2_pin, "src2", b"device_id,x\nB,-1\n")
        s1, s2 = self.shard(1), self.shard(2)
        complete = self.call(s2, s1, queries=[q2, q1], sources=[src2, src1],
                             eligible=eligible)
        self.assertEqual(complete.returncode, 0, complete.stderr)
        self.assertEqual(json.loads(complete.stdout)["expected_devices"], 3)
        partial = self.call(s1, queries=[q2, q1], sources=[src2, src1], eligible=eligible)
        self.assertEqual(partial.returncode, 1, partial.stderr)
        self.assertEqual(json.loads(partial.stdout)["expected_devices"], 3)
        self.plan["shards"].pop()
        self.roster_path, self.roster_pin = self.save("coherently-omitted", self.plan)
        self.assertEqual(json.loads(self.call(s1, queries=[q1], sources=[src1]).stdout)
                         ["expected_devices"], 2)
        out = self.call(s1, queries=[q1], sources=[src1], eligible=eligible)
        self.assertEqual((out.returncode, out.stdout), (2, ""))
        self.assertIn("differs from independently pinned eligible cohort", out.stderr)

    def test_eligible_membership_is_exact_and_pin_checked_even_without_reports(self):
        q1, q2 = (self.q1_path, self.q1_pin), (self.q2_path, self.q2_pin)
        ok = self.save("independent", {"device_ids": ["01", "A", "B"]})
        self.assertEqual(self.call(queries=[q1, q2], eligible=ok).returncode, 1)
        for qs, doc, error in [
            ([], {"device_ids": ["01", "A", "B"]}, "requires --query"),
            ([q1], {"device_ids": ["01", "A", "B"]}, "requires every frozen query shard"),
            ([q1, q2], {"device_ids": ["01", "A"]}, "differs from independently pinned"),
            ([q1, q2], {"device_ids": ["1", "A", "B"]}, "differs from independently pinned"),
            ([q1, q2], {"device_ids": ["01", "A", "B", "A"]}, "duplicate ID"),
        ]:
            with self.subTest(error=error):
                out = self.call(queries=qs, eligible=self.save("case", doc))
                self.assertEqual((out.returncode, out.stdout), (2, ""))
                self.assertIn(error, out.stderr)
        Path(ok[0]).write_bytes(Path(ok[0]).read_bytes() + b"\n")
        out = self.call(queries=[q1, q2], eligible=ok)
        self.assertEqual((out.returncode, out.stdout), (2, ""))
        self.assertIn("external SHA-256 mismatch", out.stderr)

    def test_exact_replay_only_emits_receipts_the_coverage_cli_can_read(self):
        grid = [{"branch": "up", "voltage": str(i)} for i in range(64)]
        weight = {"intercept": "9" * 600, "coefficients": ["0"]}
        self.a_path, self.a_pin = self.save(
            "big-artifact", {**self.artifact, "grid": grid, "weights": [weight] * len(grid)}
        )
        declarations, all_ids, inputs = [], [], []
        for n in range(2):
            ids = [f"d{n}-{i}" for i in range(60)]
            all_ids.extend(ids)
            qp, qpin = self.save(f"big-q{n}", {
                "features": ["x"], "rows": [{"device_id": k, "x": [0]} for k in ids],
            })
            rp, rpin = self.save(f"big-r{n}", self.report(qp, qpin))
            self.assertLess(Path(rp).stat().st_size, MAX_BYTES)
            declarations.append({"device_ids": ids, "queries_sha256": qpin})
            inputs.append((qp, qpin, rp, rpin))

        self.roster_path, self.roster_pin = self.save(
            "big-roster", {"artifact_sha256": self.a_pin, "shards": declarations}
        )
        partial = self.call(*inputs[:1])
        self.assertEqual(partial.returncode, 1, partial.stderr)
        self.assertEqual(json.loads(partial.stdout)["received_devices"], 60)
        # Read exact subprocess bytes (no universal-newline transform).
        replay_path = self.path / "partial.json"
        replay_cmd = [sys.executable, "-m", "tools.verify_saved_ridge_shard_replay",
                      self.roster_path, self.a_path, "--expected-roster-sha256", self.roster_pin]
        partial_bytes = subprocess.run(
            [*replay_cmd, "--shard", *inputs[0]], capture_output=True, check=False
        ).stdout
        self.assertEqual(partial_bytes, partial.stdout.encode("ascii"))
        replay_path.write_bytes(partial_bytes)
        plan_path, plan_pin = self.save("required-use", {
            "roster_sha256": self.roster_pin,
            "required": [{"device_id": k, "grid": grid[:1]} for k in all_ids],
        })
        audit = subprocess.run([
            sys.executable, "-m", "tools.audit_frozen_ridge_delivery_coverage",
            str(replay_path), plan_path, "--expected-merge-sha256",
            hashlib.sha256(partial_bytes).hexdigest(), "--expected-plan-sha256", plan_pin,
        ], capture_output=True, check=False)
        self.assertEqual(audit.returncode, 1, audit.stderr)
        self.assertEqual(json.loads(audit.stdout)["coverage"]["usable"], 60)

        oversized = self.call(*inputs)
        self.assertEqual((oversized.returncode, len(oversized.stdout)), (2, 0), oversized.stderr)
        self.assertIn("downstream pinned byte limit", oversized.stderr)

    def test_self_consistent_report_digest_does_not_prove_arithmetic(self):
        self.r1["curves"][0]["curve"][0] = "11/12"  # Canonical, plausible, but wrong.
        result = self.call(self.shard(1), self.shard(2))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("exact prediction mismatch", result.stderr)

    def test_checks_actual_query_and_report_byte_pins(self):
        qpath, qpin, rpath, rpin = self.shard(1)
        for path in (qpath, rpath):
            with self.subTest(path=path):
                p = Path(path)
                before = p.read_bytes()
                p.write_bytes(before + b"\n")
                result = self.call((qpath, qpin, rpath, rpin))
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("external SHA-256 mismatch", result.stderr)
                p.write_bytes(before)

    def test_wrong_null_and_duplicate_prediction_rows_are_invalid(self):
        self.r1["curves"][0]["curve"][1] = "0"
        got = self.call(self.shard(1))
        self.assertEqual(got.returncode, 2, got.stderr)
        self.assertIn("coordinate 1", got.stderr)
        self.r1["curves"][0]["curve"][1] = None
        self.r1["curves"][1] = self.r1["curves"][0]
        got = self.call(self.shard(1))
        self.assertEqual(got.returncode, 2, got.stderr)
        self.assertIn("duplicate prediction ID", got.stderr)

    def test_actual_artifact_and_roster_are_pinned_even_when_all_shards_missing(self):
        for path in (self.a_path, self.roster_path):
            with self.subTest(path=path):
                p = Path(path)
                before = p.read_bytes()
                p.write_bytes(before + b"\n")
                got = self.call()
                self.assertEqual(got.returncode, 2, got.stderr)
                self.assertIn("external SHA-256 mismatch", got.stderr)
                p.write_bytes(before)

    def test_wrong_query_citation_and_duplicate_shards(self):
        s1 = self.shard(1)
        result = self.call(s1, s1)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("duplicate frozen query shard", result.stderr)
        self.r1["queries_sha256"] = self.q2_pin
        result = self.call(self.shard(1))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("supplied frozen query SHA-256", result.stderr)

    def test_frozen_roster_must_agree_with_the_actual_query_ids(self):
        self.plan["shards"][0]["device_ids"] = ["X", "01"]
        self.roster_path, self.roster_pin = self.save("new-roster", self.plan)
        result = self.call(self.shard(1))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("frozen shard owners", result.stderr)

    def test_omitted_row_arithmetic_failure_does_not_invalidate_partial_receipt(self):
        # A worker can successfully export some rows even when a remaining row
        # exceeds the portable predictor's exact arithmetic bound.
        weight = str(2**2047)
        self.artifact["features"][0]["scale"] = "1"
        self.artifact["weights"][0] = {"intercept": "0", "coefficients": [weight]}
        self.a_path, self.a_pin = self.save("wide-artifact", self.artifact)
        self.q1["rows"][0]["x"] = [1]
        self.q1["rows"][1]["x"] = [2]
        self.q1_path, self.q1_pin = self.save("wide-query", self.q1)
        self.plan["artifact_sha256"] = self.a_pin
        self.plan["shards"][0]["queries_sha256"] = self.q1_pin
        self.roster_path, self.roster_pin = self.save("wide-roster", self.plan)
        self.r1["artifact_sha256"] = self.a_pin
        self.r1["queries_sha256"] = self.q1_pin
        self.r1["curves"] = [{"device_id": "A", "curve": [weight, None]}]
        result = self.call(self.shard(1))
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report["status"], report["expected_devices"],
                          report["received_devices"]), ("HOLD", 3, 1))
        self.assertEqual(report["curves"][0],
                         {"device_id": "01", "curve": None, "status": "MISSING_PREDICTION"})
        self.assertEqual(report["curves"][1]["curve"], [weight, None])

        # A claim for the out-of-budget row is still an invalid replay.
        self.r1["curves"].append({"device_id": "01", "curve": [weight, None]})
        result = self.call(self.shard(1))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("arithmetic budget", result.stderr)

    def test_omitted_query_must_still_have_a_well_formed_vector(self):
        self.q1["rows"][1]["x"] = ["unknown"]
        self.q1_path, self.q1_pin = self.save("bad-query", self.q1)
        self.plan["shards"][0]["queries_sha256"] = self.q1_pin
        self.roster_path, self.roster_pin = self.save("bad-roster", self.plan)
        self.r1["queries_sha256"] = self.q1_pin
        self.r1["curves"] = self.r1["curves"][:1]
        result = self.call(self.shard(1))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("bounded exact query number", result.stderr)

    def test_first_mismatch_does_not_evaluate_out_of_budget_later_coordinate(self):
        # The first claimed value is wrong, while the later model is legal to
        # store but exceeds the arithmetic budget when multiplied by this x.
        self.artifact["weights"][1] = {
            "intercept": "0", "coefficients": [str(2**2047)]}
        self.q1["rows"][0]["x"] = [16]
        self.r1["curves"] = [{"device_id": "A", "curve": ["0", "0"]}]
        with self.assertRaisesRegex(ValueError, "mismatch for 'A' at coordinate 0"):
            replay.verify(self.plan, self.artifact, [
                (self.q1_pin, self.q1, "c" * 64, self.r1)])
        self.r1["curves"][0]["curve"][0] = "37/3"
        with self.assertRaisesRegex(ValueError, "arithmetic budget"):
            replay.verify(self.plan, self.artifact, [
                (self.q1_pin, self.q1, "c" * 64, self.r1)])

    def test_bad_report_envelope_is_rejected_before_prediction_arithmetic(self):
        for field, value, error in (
            ("scope", "mislabeled", "scope"),
            ("artifact_sha256", "0" * 64, "artifact"),
            ("grid", [], "grid"),
        ):
            bad = {**self.r1, field: value}
            with self.subTest(field=field), patch.object(replay, "exact", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, error):
                    replay.verify(self.plan, self.artifact, [
                        (self.q1_pin, self.q1, "c" * 64, bad)])

    def test_wide_masked_grid_only_charges_supported_arithmetic(self):
        # Two real-budget shards, each individually within the producer limit.
        # 400 * 300 cells still fit the independent cell cap, but charging all
        # null coordinates as 12-term dot products would falsely reject replay.
        names = [f"x{i}" for i in range(12)]
        artifact = {
            "format": self.artifact["format"],
            "features": [{"name": name, "scale": "2"} for name in names],
            "grid": [{"branch": "up", "voltage": str(i)} for i in range(300)],
            "weights": [None] * 149 + [{"intercept": "1", "coefficients": ["1/3"] * 12}]
                       + [None] * 150,
        }
        plan = {"artifact_sha256": self.a_pin, "shards": []}
        inputs = []
        for batch in (1, 2):
            query_pin = str(batch) * 64
            ids = [f"D{(batch-1)*200+i:03}" for i in range(200)]
            plan["shards"].append({"queries_sha256": query_pin, "device_ids": ids})
            queries = {"features": names, "rows": [{"device_id": k, "x": ["1/2"] * 12} for k in ids]}
            # 1 + 12*(1/2)/2*(1/3) = 2 exactly.
            report = {"scope": replay.SOURCE, "artifact_sha256": self.a_pin,
                      "queries_sha256": query_pin, "grid": artifact["grid"],
                      "curves": [{"device_id": k, "curve": [None] * 149 + ["2"] + [None] * 150}
                                 for k in ids]}
            inputs.append((query_pin, queries, ("a" if batch == 1 else "b") * 64, report))
        out = replay.verify(plan, artifact, inputs)
        self.assertEqual((out["status"], out["received_devices"], out["expected_devices"]),
                         ("COMPLETE", 400, 400))
        self.assertEqual(out["curves"][-1]["curve"][149], "2")
        with patch.object(replay, "MAX_CELLS", 119_999):
            with self.assertRaisesRegex(ValueError, "coordinate limit"):
                replay.verify(plan, artifact, inputs)
        with patch.object(replay, "MAX_REPLAY_WORK", 4_799):
            with self.assertRaisesRegex(ValueError, "aggregate replay work"):
                replay.verify(plan, artifact, inputs)
        with patch.object(replay, "MAX_REPLAY_WORK", 4_800):
            self.assertEqual(replay.verify(plan, artifact, inputs)["status"], "COMPLETE")
        inputs[-1][-1]["curves"][-1]["curve"][150] = "0"
        with self.assertRaisesRegex(ValueError, "exact prediction mismatch.*coordinate 150"):
            replay.verify(plan, artifact, inputs)

    def test_sparse_coefficients_charge_only_nonzero_terms_and_keep_exact_claims(self):
        names = ["first", "second", "third"]
        artifact = {
            "format": self.artifact["format"],
            "features": [{"name": name, "scale": scale}
                         for name, scale in zip(names, ["3", "2", "5"], strict=True)],
            "grid": self.artifact["grid"],
            "weights": [
                {"intercept": "3/2", "coefficients": ["0", "-2", "0"]},
                {"intercept": "1/7", "coefficients": ["0", "0", "0"]},
            ],
        }
        queries = {"features": names, "rows": [
            {"device_id": "A", "x": ["17/19", 2, 97]},
            {"device_id": "01", "x": [99, "1/3", "-4/7"]},
        ]}
        report = {**self.r1, "curves": [
            {"device_id": "A", "curve": ["-1/2", "1/7"]},
            {"device_id": "01", "curve": ["7/6", "1/7"]},
        ]}
        inputs = [(self.q1_pin, queries, "c" * 64, report)]
        with patch.object(replay, "MAX_REPLAY_WORK", 2):
            self.assertEqual(replay.verify(self.plan, artifact, inputs)["received_devices"], 2)
            report["curves"][0]["curve"][1] = "0"
            with self.assertRaisesRegex(ValueError, "mismatch.*coordinate 1"):
                replay.verify(self.plan, artifact, inputs)
        with patch.object(replay, "MAX_REPLAY_WORK", 1):
            with self.assertRaisesRegex(ValueError, "aggregate replay work"):
                replay.verify(self.plan, artifact, inputs)

    def test_zero_elision_preserves_failure_before_later_cancellation(self):
        names = ["a", "b", "c"]
        weight = str(2**2047)
        artifact = {**self.artifact, "features": [{"name": n, "scale": "1"} for n in names],
                    "weights": [{"intercept": "0", "coefficients": [weight, "0", "-" + weight]},
                                None]}
        queries = {"features": names, "rows": [{"device_id": k, "x": [2, 5, 2]}
                                                for k in ("A", "01")]}
        report = {**self.r1, "curves": [{"device_id": "A", "curve": ["0", None]}]}
        with self.assertRaisesRegex(ValueError, "arithmetic budget"):
            replay.verify(self.plan, artifact, [(self.q1_pin, queries, "c" * 64, report)])

    def test_enforces_global_replay_budget_not_just_per_shard(self):
        with patch.object(replay, "MAX_REPLAY_WORK", 2):
            with self.assertRaisesRegex(ValueError, "aggregate replay work"):
                replay.verify(self.plan, self.artifact, [
                    (self.q1_pin, self.q1, "a" * 64, self.r1),
                    (self.q2_pin, self.q2, "b" * 64, self.r2),
                ])


if __name__ == "__main__":
    unittest.main()
