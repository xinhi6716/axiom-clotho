from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import stat
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings
import zipfile

from tools.audit_sweep_archive_named_locations import audit, preflight_directory


def archive(names):
    f = BytesIO()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Duplicate name")
        with zipfile.ZipFile(f, "w") as z:
            for n in names:
                z.writestr(n, b"intentionally not validated as CSV")
    return f.getvalue()


def plan(**overrides):
    return dict({"root": "Open Scope/Fig1c", "expected_ordinals": [1, 2],
                 "location_kind": "LITERAL_ID", "ordinal_marker": "_IV"}, **overrides)


def evaluate(seq, p=None):
    with zipfile.ZipFile(BytesIO(archive(seq))) as z:
        return audit(z, p if p is not None else plan())


class SweepAuditTests(unittest.TestCase):
    root = "Open Scope/Fig1c/"

    def test_nested_full_roster_and_hidden_sidecars(self):
        root = self.root
        files = [root + f"{path}/{name}_IV{j}_p2n2.CSV"
                 for path, name in [("d1", "d1"), ("lotB/d1", "d1")] for j in [1, 2]]
        files += [root + ".DS_Store", root + "d1/.ignore.csv", "outside/readme.csv"]
        result = evaluate(files)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(list(result["locations"]), ["d1", "lotB/d1"])
        self.assertEqual(result["candidate_unique_csv_names"], 4)

    def test_coordinate_conflict_and_metadata_only(self):
        files = [self.root + "Stack_100um(8,18)/Stack_100um(8,8)2C10mA_IV1_p3n3.csv",
                 self.root + "Stack_100um(8,18)/Stack_100um(8,18)_IV2_p3n3.csv"]
        with zipfile.ZipFile(BytesIO(archive(files))) as z, patch.object(z, "open", side_effect=AssertionError):
            result = audit(z, plan(location_kind="DIAMETER_XY"))
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["identity_conflicts"], [{"member": files[0],
            "folder_label": [100, 8, 18], "file_label": [100, 8, 8]}])
        self.assertEqual(result["locations"]["Stack_100um(8,18)"]["observed_ordinals"], [1, 2])

    def test_missing_additional_duplicate_ordinals_and_exact_name_dups(self):
        a = self.root + "dev/dev_IV1_a.csv"
        seq = [a, a, self.root + "dev/dev_IV1_b.csv", self.root + "dev/dev_IV10_b.csv"]
        result = evaluate(seq)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["candidate_unique_csv_names"], 3)
        self.assertEqual(result["duplicate_member_names"], {a: 2})
        self.assertEqual(result["locations"]["dev"], {
            "observed_ordinals": [1, 10], "missing_ordinals": [2], "additional_ordinals": [10],
            "duplicate_ordinals": {"1": 2}})

    def test_malformed_and_empty_held(self):
        root = self.root
        result = evaluate([root + "dev_IV1.csv", root + "d1/d1_IV_IV2.csv", root + "d2/d2_IV0002.csv"])
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual({x["reason"] for x in result["malformed_members"]},
                         {"NO_LOCATION_DIRECTORY", "MISSING_OR_AMBIGUOUS_ORDINAL_MARKER",
                          "INVALID_SWEEP_ORDINAL_OR_PREFIX"})
        self.assertEqual(result["locations"]["d2"]["missing_ordinals"], [1, 2])
        self.assertEqual(evaluate(["not-scope/d1.csv"])["status"], "HOLD")
        for bad in (plan(expected_ordinals=[1, True]), plan(location_kind=[]),
                    plan(expected_ordinals=[1, 1]), plan(root="/absolute"), plan(ordinal_marker=".*")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate([], bad)

    def test_unsafe_path_and_member_type_and_declared_size(self):
        for path in ("/ab", "x/../y", "x//y", "C:/win", "x\\y", "x/./y", "x/\x01"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "unsafe"):
                evaluate([path])
        info = zipfile.ZipInfo("outside/link")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.assertRaisesRegex(ValueError, "member type"):
            evaluate([info])
        with patch("tools.audit_sweep_archive_named_locations.MAX_MEMBER", 2):
            with self.assertRaisesRegex(ValueError, "size"):
                evaluate(["okay.csv"])

    def test_directory_preflight_checks_before_open(self):
        b = archive(["visible.csv"])
        preflight_directory(BytesIO(b), len(b))
        eocd = b.rfind(b"PK\x05\x06")
        understated = bytearray(b)
        struct.pack_into("<HH", understated, eocd + 8, 0, 0)
        with self.assertRaisesRegex(ValueError, "header count"):
            preflight_directory(BytesIO(understated), len(understated))
        for off, form, value in ((4, "<H", 1), (10, "<H", 40000), (12, "<I", 1000000000)):
            bad = bytearray(b)
            struct.pack_into(form, bad, eocd + off, value)
            with self.subTest(off=off), self.assertRaisesRegex(ValueError, "central directory"):
                preflight_directory(BytesIO(bad), len(bad))

    def test_cli_pins(self):
        path = Path(__file__).resolve().parents[1] / "tools/audit_sweep_archive_named_locations.py"
        with TemporaryDirectory() as d:
            zp, pp = Path(d) / "src.zip", Path(d) / "plan.json"
            b = archive([self.root + f"abc/abc_IV{i}.csv" for i in (1, 2)])
            p = json.dumps(plan()).encode()
            zp.write_bytes(b); pp.write_bytes(p)
            zsha, psha = sha256(b).hexdigest(), sha256(p).hexdigest()
            def run(zpin, ppin):
                return subprocess.run([sys.executable, str(path), str(zp), str(pp),
                                       "--expected-archive-sha256", zpin, "--expected-plan-sha256", ppin],
                                      capture_output=True, text=True)
            r = run(zsha, psha)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(r.stdout)["archive_sha256"], zsha)
            self.assertEqual(run("0" * 64, psha).returncode, 2)
            self.assertEqual(run(zsha, "0" * 64).returncode, 2)
            pp.write_bytes(b'{"root":"one","root":"two"}')
            self.assertIn("duplicate", run(zsha, sha256(pp.read_bytes()).hexdigest()).stderr.lower())


if __name__ == "__main__":
    unittest.main()
