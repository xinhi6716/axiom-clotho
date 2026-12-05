import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import audit_trace_split_provenance as provenance


def digest(data):
    return hashlib.sha256(data).hexdigest()


def raw(header, rows):
    return (header + "\n" + "".join(",".join(row) + "\n" for row in rows)).encode()


def manifests(rows, reverse=False):
    dr = raw("split,trace_id,trace_sha256", [row[:3] for row in rows])
    dd = [(s, t, n, d) for s, t, _, n, d in rows]
    dv = raw("split,trace_id,device_namespace,device_id", dd[::-1] if reverse else dd)
    return dr, digest(dr), dv, digest(dv)


class ProvenanceAuditTests(unittest.TestCase):
    def setUp(self):
        self.h1 = digest(b"a")
        self.h2 = digest(b"b")
        self.base = [("train", "a.csv", self.h1, "lot1", "device1"),
                     ("test", "b.csv", self.h2, "lot2", "device1")]

    def test_match_is_by_trace_and_split_not_row_order(self):
        answer = provenance.audit(*manifests(self.base, reverse=True))
        self.assertTrue(answer["no_declared_conflicts"])
        self.assertEqual(answer["matched_trace_rows_by_split"], {"test": 1, "train": 1})
        self.assertIn("NOT_VERIFIED", answer["scope"])

    def test_roster_and_each_independent_hash_must_match(self):
        dr, hd, dv, hv = manifests(self.base)
        for args in [(dr, "0"*64, dv, hv), (dr, hd, dv, "0"*64)]:
            with self.assertRaisesRegex(ValueError, "external pin"):
                provenance.audit(*args)
        for changed in [dv.replace(b"b.csv", b"c.csv"),
                        dv.replace(b"test,b.csv", b"validation,b.csv")]:
            with self.assertRaisesRegex(ValueError, "1 digest-only and 1 device-only"):
                provenance.audit(dr, hd, changed, digest(changed))

    def test_expected_roster_detects_joint_omission_and_split_relabel(self):
        roster = raw("split,trace_id", [("train", "a.csv"), ("test", "b.csv"),
                                       ("test", "omitted.csv")])
        self.assertTrue(provenance.audit(*manifests(self.base))["no_declared_conflicts"])
        out = provenance.audit(*manifests(self.base), roster_raw=roster, roster_pin=digest(roster))
        self.assertFalse(out["no_declared_conflicts"])
        self.assertFalse(out["expected_roster_complete"])
        self.assertEqual(out["expected_trace_count"], 3)
        self.assertEqual(out["missing_expected_trace_rows"], [{"split": "test", "trace_id": "omitted.csv"}])
        self.assertEqual(out["unexpected_trace_rows"], [])
        roster = raw("split,trace_id", [("validation", "a.csv"), ("test", "b.csv")])
        out = provenance.audit(*manifests(self.base), roster_raw=roster, roster_pin=digest(roster))
        self.assertFalse(out["expected_roster_complete"])
        self.assertEqual(out["missing_expected_trace_rows"], [{"split": "validation", "trace_id": "a.csv"}])
        self.assertEqual(out["unexpected_trace_rows"], [{"split": "train", "trace_id": "a.csv"}])

    def test_expected_roster_requires_valid_independent_pin_and_unique_assignment(self):
        roster = raw("split,trace_id", [("test", "b.csv"), ("train", "a.csv")])
        args = manifests(self.base, reverse=True)
        answer = provenance.audit(*args, roster_raw=roster, roster_pin=digest(roster))
        self.assertTrue(answer["expected_roster_complete"])
        self.assertTrue(answer["no_declared_conflicts"])
        self.assertEqual(answer["missing_expected_trace_rows"], [])
        for kwargs in ({"roster_raw": roster}, {"roster_pin": digest(roster)},
                       {"roster_raw": roster, "roster_pin": "0" * 64}):
            with self.assertRaises(ValueError):
                provenance.audit(*args, **kwargs)
        duplicate = roster + b"validation,a.csv\n"
        with self.assertRaisesRegex(ValueError, "assigned more than once"):
            provenance.audit(*args, roster_raw=duplicate, roster_pin=digest(duplicate))

    def test_cli_expected_roster_incomplete_is_valid_negative_report(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / f"{n}.csv" for n in ("digests", "devices", "roster")]
            dr, dh, dv, vh = manifests(self.base)
            roster = raw("split,trace_id", [("test", "b.csv"), ("train", "a.csv"),
                                           ("test", "omitted.csv")])
            for p, data in zip(paths, [dr, dv, roster]):
                p.write_bytes(data)
            cmd = [sys.executable, str(Path(provenance.__file__)), "--digests", str(paths[0]),
                   "--digests-sha256", dh, "--devices", str(paths[1]), "--devices-sha256", vh,
                   "--expected-roster", str(paths[2]), "--expected-roster-sha256", digest(roster)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertFalse(json.loads(result.stdout)["expected_roster_complete"])
            for bad in (cmd[:-2], [*cmd[:-1], "0" * 64]):
                result = subprocess.run(bad, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")

    def test_rejects_conflicting_attributes_for_same_logical_trace(self):
        row = ("validation", "a.csv", self.h1, "lot2", "device1")
        with self.assertRaisesRegex(ValueError, "different device keys"):
            provenance.audit(*manifests(self.base + [row]))
        row = ("validation", "a.csv", self.h2, "lot1", "device1")
        with self.assertRaisesRegex(ValueError, "different trace digests"):
            provenance.audit(*manifests(self.base + [row]))

    def test_reports_same_digest_under_different_devices_within_one_split(self):
        rows = self.base + [("train", "copy.csv", self.h1, "lot2", "device2")]
        response = provenance.audit(*manifests(rows))
        self.assertFalse(response["no_declared_conflicts"])
        self.assertEqual(response["cross_split_digest_group_count"], 0)
        self.assertEqual(response["cross_split_device_key_count"], 0)
        self.assertEqual(response["digest_groups_with_multiple_declared_device_keys"], [{
            "trace_sha256": self.h1, "different_device_keys_cross_splits": False,
            "declared_devices": [
                {"device_namespace": "lot1", "device_id": "device1",
                 "trace_ids_by_split": {"train": ["a.csv"]}},
                {"device_namespace": "lot2", "device_id": "device2",
                 "trace_ids_by_split": {"train": ["copy.csv"]}},
            ],
        }])

    def test_pairwise_oracle_on_all_small_assignments(self):
        splits = ["train", "train", "test", "test"]
        hashes = [self.h1, self.h2]
        devices = [("lot1", "d"), ("lot2", "d"), ("lot2", "e")]
        assignments = list(itertools.product(hashes, devices))
        for chosen in itertools.product(assignments, repeat=len(splits)):
            rows = [(s, f"trace{i}", h, *key) for i, (s, (h, key))
                    in enumerate(zip(splits, chosen))]
            groups, cross_digest, cross_device, mixed_cross = set(), set(), set(), set()
            for a, b in itertools.combinations(rows, 2):
                if a[2] == b[2] and a[3:] != b[3:]:
                    groups.add(a[2])
                    if a[0] != b[0]:
                        mixed_cross.add(a[2])
                if a[0] != b[0]:
                    if a[2] == b[2]:
                        cross_digest.add(a[2])
                    if a[3:] == b[3:]:
                        cross_device.add(a[3:])
            out = provenance.audit(*manifests(rows, reverse=True))
            self.assertEqual(out["cross_split_digest_group_count"], len(cross_digest))
            self.assertEqual(out["cross_split_device_key_count"], len(cross_device))
            self.assertEqual(out["cross_split_digest_groups_with_different_device_keys"],
                             len(mixed_cross))
            self.assertEqual({g["trace_sha256"] for g in
                              out["digest_groups_with_multiple_declared_device_keys"]}, groups)
            self.assertEqual(out["no_declared_conflicts"],
                             not (groups or cross_digest or cross_device))

    def test_script_status_and_machine_readable_report(self):
        script = Path(provenance.__file__).resolve()
        with tempfile.TemporaryDirectory() as d:
            dr_path, dv_path = Path(d) / "dig.csv", Path(d) / "dev.csv"
            for rows, pin_bad, status in [(self.base, False, 0),
                                          (self.base + [("train", "c.csv", self.h2, "lot1", "d")],
                                           False, 1),
                                          (self.base, True, 2)]:
                dr, hd, dv, hv = manifests(rows, reverse=True)
                dr_path.write_bytes(dr)
                dv_path.write_bytes(dv)
                got = subprocess.run([sys.executable, str(script),
                                      "--digests", str(dr_path), "--digests-sha256", hd,
                                      "--devices", str(dv_path), "--devices-sha256",
                                      "0"*64 if pin_bad else hv], capture_output=True, text=True)
                self.assertEqual(got.returncode, status, got.stderr)
                if status == 2:
                    self.assertIn("external pin", got.stderr)
                    self.assertEqual(got.stdout, "")
                else:
                    self.assertEqual(json.loads(got.stdout)["no_declared_conflicts"], status == 0)


if __name__ == "__main__":
    unittest.main()
