import contextlib
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import audit_trace_split_digests as tool


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def manifest(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(tool.HEADER)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def audit(rows):
    raw = manifest(rows)
    return tool.audit(raw, sha(raw))


class TraceSplitTests(unittest.TestCase):
    def test_aliases_follow_content_not_filename(self):
        a, b, c = (sha(x) for x in (b"shared", b"same inside train", b"other"))
        result = audit([("train", "panel 1/sweep.csv", a),
                        ("test", "second/copied.csv", a),
                        ("validation", "other folder/short.csv", a),
                        ("train", "name 1.csv", b),
                        ("train", "name 2.csv", b),
                        ("test", "panel 2/sweep.csv", c)])
        self.assertEqual(result["cross_split_digest_groups"], [{
            "trace_sha256": a,
            "trace_ids_by_split": {"test": ["second/copied.csv"],
                                   "train": ["panel 1/sweep.csv"],
                                   "validation": ["other folder/short.csv"]},
        }])
        self.assertEqual(result["distinct_declared_digests"], 3)
        self.assertFalse(result["declared_digests_disjoint_across_splits"])

    def test_exhaustive_alias_sets_and_ordering(self):
        digests = [sha(str(i).encode()) for i in range(3)]
        splits = ["train", "val", "test"]
        for member_count in (2, 3, 4):
            for choices in itertools.product(range(9), repeat=member_count):
                rows = [(splits[i // 3], f"sample-{j}.csv", digests[i % 3])
                        for j, i in enumerate(choices)]
                if len({r[0] for r in rows}) < 2:
                    continue
                expected = sorted({a[2] for a, b in itertools.combinations(rows, 2)
                                   if a[0] != b[0] and a[2] == b[2]})
                out = audit(rows)
                self.assertEqual([r["trace_sha256"] for r in out["cross_split_digest_groups"]],
                                 expected)
                self.assertEqual(out["declared_digests_disjoint_across_splits"], not expected)
                self.assertEqual(out["cross_split_digest_groups"],
                                 audit(rows[::-1])["cross_split_digest_groups"])

    def test_rejects_tampered_manifest_and_invalid_entries(self):
        a, b = sha(b"a"), sha(b"b")
        rows = [("train", "a.csv", a), ("test", "b.csv", b)]
        raw = manifest(rows)
        self.assertTrue(tool.audit(raw, sha(raw))["declared_digests_disjoint_across_splits"])
        with self.assertRaisesRegex(ValueError, "external pin"):
            tool.audit(raw.replace(b"train", b"other"), sha(raw))
        for candidate in (
            [rows[0]], rows + [rows[0]], rows + [("test", "a.csv", b)],
            rows + [("test", "../sweep.csv", a)],
            rows + [("test", "folder//sweep.csv", a)],
            rows + [("test", "C:/sweep.csv", a)],
            rows + [("test", " trailing.csv", a)],
            rows + [("test", "new.csv", a.upper())],
            rows + [(" ", "new.csv", a)],
        ):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                audit(candidate)
        with patch.object(tool, "MAX_ROWS", 1), self.assertRaisesRegex(ValueError, "row cap"):
            audit(rows)
        with patch.object(tool, "MAX_BYTES", 1), self.assertRaisesRegex(ValueError, "size cap"):
            audit(rows)

    def test_cli_status_and_output(self):
        a, b = sha(b"a"), sha(b"b")
        clean = manifest([("train", "a.csv", a), ("test", "b.csv", b)])
        leak = manifest([("train", "a.csv", a), ("test", "a.csv", a)])
        for raw, rc in ((clean, 0), (leak, 1)):
            with patch.object(tool, "read_bounded", return_value=raw) as reader:
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    status = tool.main(["manifest.csv", "--expected-manifest-sha256", sha(raw)])
            self.assertEqual(status, rc)
            reader.assert_called_once_with(Path("manifest.csv"))
            self.assertEqual(json.loads(output.getvalue())["cross_split_digest_group_count"], rc)
        with patch.object(tool, "read_bounded", return_value=leak):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                tool.main(["manifest.csv", "--expected-manifest-sha256", sha(clean)])
        self.assertEqual(err.exception.code, 2)
