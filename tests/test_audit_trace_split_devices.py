import contextlib
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import audit_trace_split_devices as tool


def manifest(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(tool.HEADER)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def pin(raw):
    return hashlib.sha256(raw).hexdigest()


def audit(rows):
    raw = manifest(rows)
    return tool.audit(raw, pin(raw))


class TraceSplitDeviceTests(unittest.TestCase):
    def test_distinct_traces_can_claim_the_same_device(self):
        result = audit([
            ("train", "first/cycle.csv", "wafer-A", "cell7"),
            ("train", "first/cycle2.csv", "wafer-A", "cell7"),
            ("test", "other/new-sweep.csv", "wafer-A", "cell7"),
            ("test", "other/another-cell.csv", "wafer-B", "cell7"),
            ("test", "other/case.csv", "wafer-A", "Cell7"),
        ])
        self.assertEqual(result["distinct_declared_device_keys"], 3)
        self.assertEqual(result["cross_split_device_keys"], [{
            "device_namespace": "wafer-A", "device_id": "cell7",
            "trace_ids_by_split": {"test": ["other/new-sweep.csv"],
                                   "train": ["first/cycle.csv", "first/cycle2.csv"]},
        }])
        self.assertFalse(result["declared_device_keys_disjoint_across_splits"])

    def test_exact_conflict_sets_and_order_invariance(self):
        choices = list(itertools.product(("train", "val", "test"),
                                         ("A", "B"), ("c1", "c2")))
        for layout in itertools.product(choices, repeat=3):
            rows = [(split, f"trace{j}", namespace, device)
                    for j, (split, namespace, device) in enumerate(layout)]
            if len({row[0] for row in rows}) < 2:
                continue
            expected = sorted({a[2:] for a, b in itertools.combinations(rows, 2)
                               if a[0] != b[0] and a[2:] == b[2:]})
            out = audit(rows)
            self.assertEqual([(r["device_namespace"], r["device_id"])
                              for r in out["cross_split_device_keys"]], expected)
            self.assertEqual(out["cross_split_device_key_count"], len(expected))
            self.assertEqual(out["declared_device_keys_disjoint_across_splits"], not expected)
            self.assertEqual(out["cross_split_device_keys"],
                             audit(rows[::-1])["cross_split_device_keys"])

    def test_rejects_unpinned_incomplete_and_conflicting_declarations(self):
        rows = [("train", "a", "lab", "c1"), ("test", "b", "lab", "c2")]
        raw = manifest(rows)
        with self.assertRaisesRegex(ValueError, "external pin"):
            tool.audit(raw.replace(b"c2", b"c3"), pin(raw))
        for candidate in (
            rows[:1], rows + [rows[0]],
            rows + [("test", "a", "lab", "c2")],
            rows + [("test", "new", "", "c2")],
            rows + [("test", "new", "lab", "")],
            rows + [("test", "new", "../lab", "c2")],
            rows + [("test", "new", "lab", "c2 ")],
            rows + [("test", "new", "lab")],
        ):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                audit(candidate)
        with patch.object(tool, "MAX_ROWS", 1), self.assertRaisesRegex(ValueError, "row cap"):
            audit(rows)
        with patch.object(tool, "MAX_BYTES", 1), self.assertRaisesRegex(ValueError, "size cap"):
            audit(rows)

    def test_cli_exit_contract(self):
        rows = [("train", "a", "lab", "c1"), ("test", "b", "lab", "c2")]
        clean = manifest(rows)
        leak = manifest(rows + [("val", "c", "lab", "c1")])
        for raw, status in ((clean, 0), (leak, 1)):
            with patch.object(tool, "read_bounded", return_value=raw) as reader:
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    rc = tool.main(["manifest.csv", "--expected-manifest-sha256", pin(raw)])
            self.assertEqual(rc, status)
            reader.assert_called_once_with(Path("manifest.csv"))
            self.assertEqual(json.loads(output.getvalue())["cross_split_device_key_count"], status)
        with patch.object(tool, "read_bounded", return_value=leak):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                tool.main(["manifest.csv", "--expected-manifest-sha256", pin(clean)])
        self.assertEqual(err.exception.code, 2)
