import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import verify_local_export_payloads as module


TOOL = Path(__file__).resolve().parents[1] / "tools/verify_local_export_payloads.py"


@unittest.skipUnless(hasattr(os, "O_NOFOLLOW") and os.stat in os.supports_dir_fd,
                     "directory-relative no-follow requires POSIX")
class PayloadTests(unittest.TestCase):
    def setUp(self):
        db = tempfile.TemporaryDirectory()
        self.addCleanup(db.cleanup)
        self.root = Path(db.name)
        self.payload = self.root / "payload"
        self.payload.mkdir()
        self.manifest = self.root / "report.json"
        self.data = {
            "planned": [{"attempt_id": "a", "mode": "classic", "expected_result_count": 1}],
            "observed": [{"attempt_id": "a", "status": "completed"}],
            "results": [{"attempt_id": "a", "result_id": "r", "record_id": "w"}],
            "exports": [],
        }
        for kind, name, binary in (("native", "record.bin", b"N\0" * 800001),
                                   ("csv", "record.csv", b"V,I\r\n0,1\r\n")):
            (self.payload / name).write_bytes(binary)
            self.data["exports"].append({"result_id": "r", "kind": kind, "file_name": name,
                                         "sha256": hashlib.sha256(binary).hexdigest()})

    def run_tool(self, code, directory=None, raw=None, strict=False, distinct=False, plan_hash=None,
                 manifest_hash=None, max_hash_bytes=None, distinct_content=False,
                 minimum_native=None, minimum_csv=None, different_paired=False):
        if isinstance(raw, bytes):
            self.manifest.write_bytes(raw)
        else:
            self.manifest.write_text(raw if raw is not None else json.dumps(self.data))
        cmd = [sys.executable, str(TOOL), str(self.manifest), str(directory or self.payload)]
        if strict:
            cmd.append("--strict-inventory")
        if distinct:
            cmd.append("--distinct-files")
        if distinct_content:
            cmd.append("--distinct-content")
        if different_paired:
            cmd.append("--different-paired-formats")
        if plan_hash is not None:
            cmd.extend(("--expected-result-plan-sha256", plan_hash))
        if manifest_hash is not None:
            cmd.extend(("--expected-manifest-sha256", manifest_hash))
        if max_hash_bytes is not None:
            cmd.extend(("--max-hash-bytes", str(max_hash_bytes)))
        if minimum_native is not None:
            cmd.extend(("--minimum-native-bytes", str(minimum_native)))
        if minimum_csv is not None:
            cmd.extend(("--minimum-csv-bytes", str(minimum_csv)))
        process = subprocess.run(
            cmd,
            capture_output=True, text=True, timeout=4,
        )
        self.assertEqual(process.returncode, code, process.stderr)
        return json.loads(process.stdout) if process.stdout else process.stderr

    def test_path_receipt_uses_same_bounded_snapshot_as_receipt_audit(self):
        raw = b"\xef\xbb\xbf" + json.dumps(self.data).encode("utf-8")
        raw += b" " * (module.CAP - len(raw))
        self.assertTrue(self.run_tool(0, raw=raw, manifest_hash=hashlib.sha256(raw).hexdigest())["complete"])
        self.assertIn("64 KiB", self.run_tool(2, raw=raw + b" "))

    def test_manifest_path_special_files_reject_before_payload_open(self):
        self.manifest.write_text(json.dumps(self.data))
        link, fifo = self.root / "linked.json", self.root / "feed.json"
        link.symlink_to(self.manifest)
        os.mkfifo(fifo)
        for path in (link, fifo, self.root):
            with self.subTest(path=path):
                out = subprocess.run(
                    [sys.executable, str(TOOL), str(path), str(self.root / "absent")],
                    capture_output=True, text=True, timeout=3,
                )
                self.assertEqual(out.returncode, 2, out.stderr)
                self.assertIn("regular file", out.stderr)

    def test_manifest_path_recheck_does_not_reuse_initial_digest(self):
        original = module.verify
        raw = json.dumps(self.data).encode()
        expected = hashlib.sha256(raw).hexdigest()
        for action, state in [
            ("same", "unchanged_bytes"),
            ("changed", "changed_bytes"),
            ("missing", "unavailable_at_recheck"),
        ]:
            with self.subTest(action=action):
                self.manifest.write_bytes(raw)

                def verify_then_replace(*args, **options):
                    report = original(*args, **options)
                    if action == "missing":
                        self.manifest.unlink()
                    else:
                        replacement = self.root / "next.json"
                        replacement.write_bytes(raw + (b" " if action == "changed" else b""))
                        replacement.replace(self.manifest)
                    return report

                with patch.object(module, "verify", side_effect=verify_then_replace):
                    report = module.verify_manifest_path(
                        self.manifest, self.payload, recheck_manifest_path=True,
                        expected_manifest_sha256=expected,
                    )
                self.assertTrue(report["receipt_manifest_hash_compared"])
                self.assertTrue(report["all_declared_payloads_verified"])
                self.assertEqual(report["receipt_manifest_path_recheck"]["status"], state)
                self.assertEqual(report["complete"], action == "same")

    def test_manifest_path_recheck_cli(self):
        self.manifest.write_text(json.dumps(self.data))
        proc = subprocess.run([sys.executable, str(TOOL), str(self.manifest), str(self.payload),
                               "--recheck-manifest-path"], capture_output=True, text=True, timeout=4)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(json.loads(proc.stdout)["receipt_manifest_path_recheck"]["complete"])

    def test_minimum_sizes_reject_hash_verified_empty_placeholder(self):
        path = self.payload / "record.bin"
        path.write_bytes(b"")
        self.data["exports"][0]["sha256"] = hashlib.sha256(b"").hexdigest()
        default = self.run_tool(0, strict=True)
        self.assertNotIn("minimum_payload_sizes", default)
        report = self.run_tool(1, strict=True, minimum_native=1, minimum_csv=10)
        self.assertTrue(report["all_declared_payloads_verified"])
        self.assertEqual(report["minimum_payload_sizes"],
                         {"requirement_bytes_by_kind": {"native": 1, "csv": 10},
                          "below_minimum": [{"file_name": "record.bin", "kind": "native", "actual_bytes": 0}],
                          "unverified_basenames": [], "complete": False})
        path.write_bytes(b"x")
        self.data["exports"][0]["sha256"] = hashlib.sha256(b"x").hexdigest()
        self.assertTrue(self.run_tool(0, minimum_native=1, minimum_csv=10)["minimum_payload_sizes"]["complete"])
        self.assertIn("positive", self.run_tool(2, minimum_csv=0))

    def test_minimum_sizes_do_not_credit_unverified_size(self):
        (self.payload / "record.csv").write_bytes(b"x" * 11)
        out = self.run_tool(1, minimum_csv=1)["minimum_payload_sizes"]
        self.assertEqual(out["unverified_basenames"], ["record.csv"])
        self.assertEqual(out["below_minimum"], [])
        self.assertFalse(out["complete"])
        out = self.run_tool(1, minimum_csv=1, max_hash_bytes=0)["minimum_payload_sizes"]
        self.assertEqual(out["unverified_basenames"], ["record.csv"])

    def test_size_and_content_options_recheck_a_name_after_later_hash(self):
        original_verify = module.verify_file

        def replace_after_later_hash(fd, receipt, **options):
            result = original_verify(fd, receipt, **options)
            if receipt["kind"] == "csv":
                temp = self.payload / "temporary.bin"
                temp.write_bytes(b"")
                temp.replace(self.payload / "record.bin")
            return result

        for option, section in [
            ({"distinct_content": True}, "distinct_payload_content"),
            ({"minimum_payload_bytes": {"native": 1}}, "minimum_payload_sizes"),
        ]:
            with self.subTest(section=section):
                content = b"N\0" * 800001
                (self.payload / "record.bin").write_bytes(content)
                control = module.verify(self.data, self.payload, **option)
                self.assertTrue(control["complete"])
                self.assertEqual(control["payload_post_hash_binding"]["changed_after_hashing"], [])
                with patch.object(module, "verify_file", side_effect=replace_after_later_hash):
                    report = module.verify(self.data, self.payload, **option)
                self.assertTrue(report["all_declared_payloads_verified"])  # historical hash results
                self.assertFalse(report["complete"])
                self.assertEqual(report["payload_post_hash_binding"]["changed_after_hashing"], ["record.bin"])
                self.assertEqual(report[section]["unverified_basenames"], ["record.bin"])

    def test_distinct_content_detects_same_kind_copies_across_results(self):
        self.data["planned"].append(dict(attempt_id="b", mode="classic", expected_result_count=1))
        self.data["observed"].append(dict(attempt_id="b", status="completed"))
        self.data["results"].append({"attempt_id": "b", "result_id": "r2", "record_id": "w2"})
        for export in self.data["exports"][:]:
            name = "second-" + export["file_name"]
            original = (self.payload / export["file_name"]).read_bytes()
            binary = original if export["kind"] == "csv" else b"m" * len(original)
            (self.payload / name).write_bytes(binary)
            self.data["exports"].append(dict(export, result_id="r2", file_name=name,
                                             sha256=hashlib.sha256(binary).hexdigest()))
        normal = self.run_tool(0, strict=True, distinct=True)
        self.assertNotIn("distinct_payload_content", normal)
        out = self.run_tool(1, strict=True, distinct=True, distinct_content=True)
        self.assertTrue(out["distinct_declared_files"]["complete"])
        self.assertTrue(out["all_declared_payloads_verified"])
        self.assertEqual(out["distinct_payload_content"],
                         {"complete": False, "same_kind_duplicate_basenames": [["record.csv", "second-record.csv"]],
                          "unverified_basenames": []})
        updated = b"V,I\r\n0,2\r\n"
        (self.payload / "second-record.csv").write_bytes(updated)
        mismatched = self.run_tool(1, distinct_content=True)["distinct_payload_content"]
        self.assertEqual(mismatched, {"complete": False, "same_kind_duplicate_basenames": [],
                                     "unverified_basenames": ["second-record.csv"]})
        self.data["exports"][-1]["sha256"] = hashlib.sha256(updated).hexdigest()
        self.assertTrue(self.run_tool(0, distinct_content=True)["distinct_payload_content"]["complete"])

    def test_distinct_content_compares_only_within_kind(self):
        binary = (self.payload / "record.csv").read_bytes()
        (self.payload / "record.bin").write_bytes(binary)
        self.data["exports"][0]["sha256"] = hashlib.sha256(binary).hexdigest()
        self.assertTrue(self.run_tool(0, distinct_content=True)["distinct_payload_content"]["complete"])

    def test_different_paired_formats_rejects_separate_inodes_with_same_verified_bytes(self):
        normal = self.run_tool(0, different_paired=True)["different_paired_formats"]
        self.assertTrue(normal["complete"])
        self.assertEqual(normal["result_pairs_examined"], 1)
        csv_bytes = (self.payload / "record.csv").read_bytes()
        (self.payload / "record.bin").write_bytes(csv_bytes)
        self.data["exports"][0]["sha256"] = hashlib.sha256(csv_bytes).hexdigest()
        old = self.run_tool(0, strict=True, distinct=True, distinct_content=True)
        self.assertNotIn("different_paired_formats", old)
        out = self.run_tool(1, strict=True, distinct=True, distinct_content=True, different_paired=True)
        self.assertTrue(out["all_declared_payloads_verified"])
        self.assertTrue(out["distinct_declared_files"]["complete"])
        self.assertEqual(out["different_paired_formats"]["identical_digest_pairs"],
                         [{"result_id": "r", "native_file_name": "record.bin", "csv_file_name": "record.csv"}])
        self.assertEqual(out["different_paired_formats"]["unverified_pairs"], [])

    def test_different_paired_formats_does_not_accept_missing_or_budget_skipped_sibling(self):
        budget = self.run_tool(1, max_hash_bytes=1600002, different_paired=True)
        self.assertEqual(budget["different_paired_formats"]["unverified_pairs"],
                         [{"result_id": "r", "unverified_kinds": ["csv"]}])
        self.data["exports"].pop()
        missing = self.run_tool(1, different_paired=True)
        self.assertEqual(missing["different_paired_formats"]["unverified_pairs"],
                         [{"result_id": "r", "unverified_kinds": ["csv"]}])
        self.assertEqual(missing["different_paired_formats"]["identical_digest_pairs"], [])

    def test_different_paired_formats_rejects_post_hash_substitution_even_on_own(self):
        original = module.verify_file

        def verify_with_substitution(folder_fd, item, **options):
            result = original(folder_fd, item, **options)
            if item["kind"] == "csv":
                native = self.payload / "record.bin"
                native.rename(self.root / "moved.bin")
                native.write_bytes((self.payload / "record.csv").read_bytes())
            return result

        with patch.object(module, "verify_file", side_effect=verify_with_substitution):
            out = module.verify(self.data, self.payload, different_paired_formats=True)
        self.assertTrue(out["all_declared_payloads_verified"])
        self.assertFalse(out["complete"])
        pair = out["different_paired_formats"]
        self.assertEqual(pair["changed_after_hashing"], ["record.bin"])
        self.assertEqual(pair["unverified_pairs"], [{"result_id": "r", "unverified_kinds": ["native"]}])

    def test_exact_streamed_bytes_and_scope(self):
        (self.payload / "ignored.txt").write_text("other")
        result = self.run_tool(0)
        self.assertEqual(result["verified_payloads"], 2)
        self.assertTrue(result["receipt_ledger_complete"])
        self.assertTrue(result["all_declared_payloads_verified"])
        self.assertEqual(result["payloads"][0]["size_bytes"], 1600002)

    def test_pin_checks_frozen_plan_before_touching_staged_payloads(self):
        self.data["planned"][0]["expected_result_ids"] = ["r"]
        frozen_plan = (b'[{"attempt_id":"a","expected_result_count":1,'
                       b'"expected_result_ids":["r"],"mode":"classic"}]')
        pinned = hashlib.sha256(frozen_plan).hexdigest()
        unpinned = self.run_tool(0)
        self.assertEqual(unpinned["result_plan_sha256"], pinned)
        self.assertFalse(unpinned["result_plan_hash_compared"])
        original = self.run_tool(0, distinct=True, plan_hash=pinned)
        self.assertTrue(original["result_plan_hash_compared"])
        self.assertEqual(original["result_plan_sha256"], pinned)
        self.assertEqual(original["verified_payloads"], 2)
        self.data["planned"][0]["expected_result_ids"] = ["substitute"]
        self.data["results"][0]["result_id"] = "substitute"
        for row in self.data["exports"]:
            row["result_id"] = "substitute"
        self.assertEqual(self.run_tool(0)["verified_payloads"], 2)
        for directory in (self.payload, self.root / "missing-directory"):
            self.assertIn("predeclared result plan SHA-256 does not match",
                          self.run_tool(2, directory=directory, plan_hash=pinned))
        with patch.object(module.os, "open", side_effect=AssertionError("opened payload directory")):
            with self.assertRaisesRegex(ValueError, "predeclared result plan SHA-256 does not match"):
                module.verify(self.data, self.payload, expected_plan_sha256=pinned)

    def test_pin_requires_an_explicit_result_plan_and_a_valid_digest(self):
        self.assertNotIn("result_plan_hash_compared", self.run_tool(0))
        self.assertIn("predeclared result plan SHA-256 does not match",
                      self.run_tool(2, plan_hash="0" * 64))
        self.data["planned"][0]["expected_result_ids"] = ["r"]
        self.assertIn("predeclared result plan SHA-256 does not match",
                      self.run_tool(2, plan_hash="not-a-sha256"))

    def test_manifest_pin_binds_raw_bytes_before_parsing_or_directory_open(self):
        raw = b"\xef\xbb\xbf" + json.dumps(self.data).encode("utf-8") + b"\r\n"
        pinned = hashlib.sha256(raw).hexdigest()
        result = self.run_tool(0, raw=raw, manifest_hash=pinned)
        self.assertEqual(result["receipt_manifest_sha256"], pinned)
        self.assertTrue(result["receipt_manifest_hash_compared"])
        self.assertNotIn("receipt_manifest_hash_compared", self.run_tool(0, raw=raw))
        self.assertEqual(self.run_tool(0, raw=raw[3:-2])["verified_payloads"], 2)
        for candidate in (raw[3:-2], b"not JSON"):
            self.assertIn("receipt manifest byte SHA-256 does not match",
                          self.run_tool(2, raw=candidate, manifest_hash=pinned,
                                        directory=self.root / "missing-directory"))
        self.assertIn("64 lowercase hex digits",
                      self.run_tool(2, raw=raw, manifest_hash="not-a-digest"))
        invalid = b'{"planned":[],"planned":[]}'
        self.assertIn("duplicate", self.run_tool(
            2, raw=invalid, manifest_hash=hashlib.sha256(invalid).hexdigest()))

    def test_manifest_pin_distinguishes_rewritten_payload_with_same_result_plan(self):
        self.data["planned"][0]["expected_result_ids"] = ["r"]
        raw = json.dumps(self.data).encode("utf-8")
        plan = self.run_tool(0, raw=raw)["result_plan_sha256"]
        pinned = hashlib.sha256(raw).hexdigest()
        original = self.run_tool(0, raw=raw, plan_hash=plan, manifest_hash=pinned, strict=True)
        self.assertTrue(original["result_plan_hash_compared"])
        updated = b"V,I\r\n0,2\r\n"
        (self.payload / "record.csv").write_bytes(updated)
        self.data["exports"][1]["sha256"] = hashlib.sha256(updated).hexdigest()
        self.assertEqual(self.run_tool(0, plan_hash=plan)["verified_payloads"], 2)
        self.assertIn("receipt manifest byte SHA-256 does not match",
                      self.run_tool(2, plan_hash=plan, manifest_hash=pinned))

    def test_hash_byte_budget_cli_includes_exact_boundary_and_partial_report(self):
        native = 1600002
        csv_size = (self.payload / "record.csv").stat().st_size
        for cap, code, reserved, expected in [
            (native + csv_size, 0, native + csv_size, ["verified", "verified"]),
            (native + csv_size - 1, 1, native, ["verified", "not_hashed_byte_budget"]),
            (csv_size, 1, csv_size, ["not_hashed_byte_budget", "verified"]),
            (0, 1, 0, ["not_hashed_byte_budget", "not_hashed_byte_budget"]),
        ]:
            out = self.run_tool(code, max_hash_bytes=cap, strict=True)
            self.assertEqual([item["status"] for item in out["payloads"]], expected)
            self.assertEqual(out["hash_byte_budget"], dict(limit_bytes=cap, reserved_bytes=reserved,
                             skipped_payloads=expected.count("not_hashed_byte_budget")))
            for item in out["payloads"]:
                if item["status"] == "not_hashed_byte_budget":
                    self.assertIsNone(item["actual_sha256"])
        self.assertNotIn("hash_byte_budget", self.run_tool(0))
        self.assertIn("nonnegative integer", self.run_tool(2, max_hash_bytes=-1))

    def test_hash_byte_budget_charges_invalid_digest_and_skips_byte_reads(self):
        native = self.payload / "record.bin"
        native.write_bytes(b"x" * native.stat().st_size)
        checked = self.run_tool(1, max_hash_bytes=native.stat().st_size)
        self.assertEqual([x["status"] for x in checked["payloads"]],
                         ["sha256_mismatch", "not_hashed_byte_budget"])
        real_fdopen = module.os.fdopen

        class StatOnly:
            def __init__(self, *args, **kwargs):
                self.stream = real_fdopen(*args, **kwargs)

            def __enter__(self):
                return self

            def __exit__(self, *details):
                self.stream.close()

            def fileno(self):
                return self.stream.fileno()

            def read(self, *args):
                raise AssertionError("read an oversized file")

        with patch.object(module.os, "fdopen", side_effect=StatOnly):
            out = module.verify(self.data, self.payload, max_hash_bytes=0)
        self.assertEqual(out["hash_byte_budget"]["reserved_bytes"], 0)
        self.assertFalse(out["complete"])

    def test_same_length_change_and_missing_payload(self):
        (self.payload / "record.csv").write_bytes(b"V,I\r\n0,2\r\n")
        (self.payload / "record.bin").unlink()
        result = self.run_tool(1)
        self.assertEqual(result["verified_payloads"], 0)
        self.assertEqual([r["status"] for r in result["payloads"]],
                         ["missing_file", "sha256_mismatch"])
        self.assertIsNotNone(result["payloads"][1]["actual_sha256"])

    def test_nonregular_payloads_never_follow_or_block(self):
        (self.payload / "record.csv").rename(self.root / "original.csv")
        (self.payload / "record.csv").symlink_to(self.root / "original.csv")
        (self.payload / "record.bin").unlink()
        os.mkfifo(self.payload / "record.bin")
        self.assertEqual([r["status"] for r in self.run_tool(1)["payloads"]],
                         ["not_regular_file", "not_regular_file"])

    def test_ledger_incomplete_even_if_declared_bytes_match(self):
        self.data["exports"].pop()
        result = self.run_tool(1)
        self.assertTrue(result["all_declared_payloads_verified"])
        self.assertFalse(result["receipt_ledger_complete"])

    def test_no_vacuous_success(self):
        self.data["exports"] = []
        self.assertFalse(self.run_tool(1)["all_declared_payloads_verified"])

    def test_invalid_input_and_directory(self):
        self.assertIn("duplicate JSON key", self.run_tool(2, raw='{"a":1,"a":2}'))
        link = self.root / "dirlink"
        link.symlink_to(self.payload, target_is_directory=True)
        self.assertIn("unavailable", self.run_tool(2, directory=link))
        self.data["exports"][0]["file_name"] = "../record.bin"
        self.assertIn("unsafe or colliding", self.run_tool(2))

    def test_filename_replacement_while_hashing_is_not_verified(self):
        target = self.payload / "record.bin"
        moved = self.root / "moved"
        original = module.hashlib.sha256

        class Swap:
            def __init__(self):
                self.hash = original()

            def update(self, data):
                if target.exists():
                    target.rename(moved)
                self.hash.update(data)

            def hexdigest(self):
                return self.hash.hexdigest()

        with patch.object(module.hashlib, "sha256", side_effect=Swap):
            result = module.verify(self.data, self.payload)
        self.assertEqual(result["payloads"][0]["status"], "changed_during_read")
        self.assertFalse(result["complete"])


    @unittest.skipUnless(os.scandir in os.supports_fd, "requires descriptor scanning")
    def test_strict_inventory_accepts_exact_flat_set_only(self):
        good = self.run_tool(0, strict=True)
        self.assertTrue(good["strict_inventory"]["complete"])
        self.assertEqual(good["strict_inventory"]["listed_entries"], 2)
        self.assertEqual(good["strict_inventory"]["changed_after_hashing"], [])
        self.assertEqual(good["strict_inventory"]["unreadable_after_hashing"], [])
        self.assertFalse(good["strict_inventory"]["selected_path_rebound"])
        self.assertIsNone(good["strict_inventory"]["selected_path_stat_error"])
        (self.payload / "RECORD.CSV").write_bytes((self.payload / "record.csv").read_bytes())
        (self.payload / ".hidden").write_text("undeclared")
        (self.payload / "nested").mkdir()
        (self.payload / "dangling").symlink_to(self.root / "absent")
        os.mkfifo(self.payload / "pipe")
        self.assertNotIn("strict_inventory", self.run_tool(0))
        bad = self.run_tool(1, strict=True)
        self.assertTrue(bad["all_declared_payloads_verified"])
        self.assertFalse(bad["strict_inventory"]["complete"])
        self.assertEqual(bad["strict_inventory"]["casefold_collisions"],
                         [["RECORD.CSV", "record.csv"]])
        self.assertEqual(bad["strict_inventory"]["undeclared_entries"],
                         [".hidden", "RECORD.CSV", "dangling", "nested", "pipe"])
        self.assertEqual(bad["strict_inventory"]["non_regular_entries"],
                         ["dangling", "nested", "pipe"])

    @unittest.skipUnless(os.scandir in os.supports_fd, "requires descriptor scanning")
    def test_strict_inventory_does_not_use_case_alias_to_repair_missing(self):
        (self.payload / "record.csv").rename(self.payload / "RECORD.CSV")
        bad = self.run_tool(1, strict=True)
        self.assertEqual(bad["strict_inventory"]["missing_declared_entries"], ["record.csv"])
        self.assertEqual(bad["strict_inventory"]["casefold_collisions"],
                         [["RECORD.CSV", "record.csv"]])
        self.assertEqual(bad["payloads"][1]["status"], "missing_file")

    @unittest.skipUnless(os.scandir in os.supports_fd, "requires descriptor scanning")
    def test_strict_inventory_detects_directory_change_while_hashing(self):
        verify_file = module.verify_file

        def add_extra(fd, receipt, **kwargs):
            (self.payload / "new").write_text("extra")
            return verify_file(fd, receipt, **kwargs)

        with patch.object(module, "verify_file", side_effect=add_extra):
            bad = module.verify(self.data, self.payload, strict_inventory=True)
        self.assertTrue(bad["all_declared_payloads_verified"])
        self.assertTrue(bad["strict_inventory"]["changed_during_verification"])
        self.assertFalse(bad["complete"])

    @unittest.skipUnless(os.scandir in os.supports_fd, "requires descriptor scanning")
    def test_strict_inventory_rechecks_earlier_hashed_file(self):
        verify_file = module.verify_file
        target = self.payload / "record.bin"
        original_size = target.stat().st_size

        def edit_previous(fd, receipt, **kwargs):
            if receipt["file_name"] == "record.csv":
                with target.open("r+b") as stream:
                    stream.write(b"X")
                # Make metadata difference deterministic even if consecutive
                # operations occur during one filesystem clock tick.
                status = target.stat()
                os.utime(target, ns=(status.st_atime_ns, status.st_mtime_ns - 2_000_000_000))
            return verify_file(fd, receipt, **kwargs)

        before = self.payload.stat()
        with patch.object(module, "verify_file", side_effect=edit_previous):
            report = module.verify(self.data, self.payload, strict_inventory=True, distinct_files=True)
        self.assertEqual(target.stat().st_size, original_size)
        self.assertEqual(module.signature(before), module.signature(self.payload.stat()))
        self.assertTrue(report["all_declared_payloads_verified"])
        self.assertFalse(report["distinct_declared_files"]["complete"])
        self.assertEqual(report["distinct_declared_files"]["changed_after_hashing"], ["record.bin"])
        self.assertFalse(report["strict_inventory"]["changed_during_verification"])
        self.assertEqual(report["strict_inventory"]["changed_after_hashing"], ["record.bin"])
        self.assertFalse(report["complete"])

    @unittest.skipUnless(os.scandir in os.supports_fd, "requires descriptor scanning")
    def test_strict_inventory_rechecks_path_after_ancestor_move(self):
        container = self.root / "selection"
        container.mkdir()
        requested = container / "payload"
        self.payload.rename(requested)
        saved = self.root / "relocated"
        old_directory = requested.stat()
        original = module.verify_file

        def move_ancestor(fd, receipt, **options):
            if not saved.exists():
                container.rename(saved)
                # Preserve the original opened stage, but put a different
                # directory at the originally selected pathname.
                requested.mkdir(parents=True)
            return original(fd, receipt, **options)

        with patch.object(module, "verify_file", side_effect=move_ancestor):
            report = module.verify(self.data, requested, strict_inventory=True)

        self.assertEqual(module.signature(old_directory), module.signature((saved / "payload").stat()))
        self.assertTrue(report["all_declared_payloads_verified"])
        self.assertFalse(report["complete"])
        self.assertFalse(report["strict_inventory"]["changed_during_verification"])
        self.assertEqual(report["strict_inventory"]["changed_after_hashing"], [])
        self.assertTrue(report["strict_inventory"]["selected_path_rebound"])

    def test_payload_rules_cannot_attest_to_an_ancestor_replacement(self):
        original = module.verify_file
        options_list = [
            {"distinct_files": True},
            {"different_paired_formats": True},
            {"distinct_content": True},
            {"minimum_payload_bytes": {"native": 1}},
        ]
        for n, opts in enumerate(options_list):
            with self.subTest(options=opts):
                container = self.root / f"selected-{n}"
                requested = container / "payload"
                requested.mkdir(parents=True)
                for row in self.data["exports"]:
                    name = row["file_name"]
                    (requested / name).write_bytes((self.payload / name).read_bytes())
                original_status = requested.stat()
                self.assertTrue(module.verify(self.data, requested, **opts)["complete"])
                relocated = self.root / f"relocated-{n}"

                def move_ancestor(fd, receipt, **options):
                    if not relocated.exists():
                        container.rename(relocated)
                        requested.mkdir(parents=True)
                    return original(fd, receipt, **options)

                with patch.object(module, "verify_file", side_effect=move_ancestor):
                    report = module.verify(self.data, requested, **opts)
                self.assertTrue(report["all_declared_payloads_verified"])
                self.assertEqual(module.signature(original_status),
                                 module.signature((relocated / "payload").stat()))
                self.assertEqual(report["payload_directory_binding"], {
                    "selected_path_rebound": True, "selected_path_stat_error": None, "complete": False,
                })
                self.assertFalse(report["complete"])

    def test_strict_inventory_refuses_partial_census(self):
        with patch.object(module, "INVENTORY_ENTRY_CAP", 1):
            with self.assertRaisesRegex(ValueError, "strict inventory exceeds"):
                module.verify(self.data, self.payload, strict_inventory=True)

    @unittest.skipUnless(os.scandir in os.supports_fd, "requires descriptor scanning")
    def test_distinct_files_identifies_shared_inodes_not_matching_bytes(self):
        csv = self.payload / "record.csv"
        binary = self.payload / "record.bin"
        binary.unlink()
        os.link(csv, binary)
        self.data["exports"][0]["sha256"] = self.data["exports"][1]["sha256"]

        old = self.run_tool(0, strict=True)
        self.assertNotIn("distinct_declared_files", old)
        aliased = self.run_tool(1, strict=True, distinct=True)
        self.assertTrue(aliased["strict_inventory"]["complete"])
        self.assertTrue(aliased["all_declared_payloads_verified"])
        self.assertEqual(aliased["distinct_declared_files"], {
            "aliased_basenames": [["record.bin", "record.csv"]],
            "unknown_identity_basenames": [],
            "changed_after_hashing": [],
            "unreadable_after_hashing": [],
            "complete": False,
        })

        binary.unlink()
        binary.write_bytes(csv.read_bytes())
        copied = self.run_tool(0, strict=True, distinct=True)
        self.assertTrue(copied["distinct_declared_files"]["complete"])
        self.assertEqual(copied["distinct_declared_files"]["aliased_basenames"], [])

    def test_distinct_only_rechecks_an_earlier_name_after_hashing_later_file(self):
        binary = self.payload / "record.bin"
        csv = self.payload / "record.csv"
        original = module.verify_file
        # Use byte-identical but initially distinct files, so content alone
        # cannot decide either the earlier or the final identity relation.
        binary.write_bytes(csv.read_bytes())
        self.data["exports"][0]["sha256"] = self.data["exports"][1]["sha256"]
        control = self.run_tool(0, distinct=True)
        self.assertTrue(control["distinct_declared_files"]["complete"])
        self.assertEqual(control["distinct_declared_files"]["changed_after_hashing"], [])

        def replace_after_hashing(fd, receipt, **options):
            row = original(fd, receipt, **options)
            if receipt["file_name"] == "record.csv":
                binary.unlink()
                os.link(csv, binary)
            return row

        with patch.object(module, "verify_file", side_effect=replace_after_hashing):
            report = module.verify(self.data, self.payload, distinct_files=True)
        self.assertNotIn("strict_inventory", report)
        self.assertTrue(report["all_declared_payloads_verified"])
        self.assertEqual(binary.stat().st_ino, csv.stat().st_ino)
        self.assertEqual(report["distinct_declared_files"]["aliased_basenames"], [])
        self.assertIn("record.bin", report["distinct_declared_files"]["changed_after_hashing"])
        self.assertFalse(report["distinct_declared_files"]["complete"])
        self.assertFalse(report["complete"])

    def test_distinct_files_reports_unknown_identity_on_missing_or_nonregular_entry(self):
        csv = self.payload / "record.csv"
        csv.unlink()
        unknown = self.run_tool(1, distinct=True)
        self.assertEqual(unknown["distinct_declared_files"]["unknown_identity_basenames"],
                         ["record.csv"])
        self.assertFalse(unknown["distinct_declared_files"]["complete"])

        csv.symlink_to(self.payload / "record.bin")
        unknown = self.run_tool(1, distinct=True)
        self.assertEqual(unknown["distinct_declared_files"]["unknown_identity_basenames"],
                         ["record.csv"])
        self.assertEqual(unknown["distinct_declared_files"]["aliased_basenames"], [])

    def test_distinct_files_checks_aliases_even_if_checksum_mismatches(self):
        binary = self.payload / "record.bin"
        binary.unlink()
        os.link(self.payload / "record.csv", binary)
        report = self.run_tool(1, distinct=True)
        self.assertEqual(report["payloads"][0]["status"], "sha256_mismatch")
        self.assertEqual(report["distinct_declared_files"]["aliased_basenames"],
                         [["record.bin", "record.csv"]])
