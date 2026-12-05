import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_wgfmu_dual_trace_readback import HEADER, audit

ROOT = Path(__file__).resolve().parents[1]


def manifest():
    return {"native_result_sha256": "a"*64, "channels": [
        {"channel_id": "CH1", "time_role": "START", "clock_id": "A",
         "quantities": ["DRIVE_V"]},
        {"channel_id": "CH2", "time_role": "CENTER", "clock_id": "B",
         "quantities": ["RETURN_I", "REFERENCE_V"]},
    ]}


def rows():
    return [
        ["CH2", "11", "0.00002", "0.000004", "REFERENCE_V", "0.1", "OK"],
        ["CH1", "3", "0.00002", "0.000005", "DRIVE_V", "0.3", "OK"],
        ["CH2", "11", "1/50000", "1/250000", "RETURN_I", "-1/500000", "OK"],
        ["CH2", "13", "0.000025", "0.000004", "RETURN_I", "-0.000002", "OK"],
        ["CH1", "4", "0.00003", "0.000005", "DRIVE_V", "0.3", "OK"],
        ["CH2", "13", "0.000025", "0.000004", "REFERENCE_V", "-0.2", "OK"],
    ]


def encode(table, header=HEADER):
    f = StringIO(newline="")
    w = csv.writer(f, lineterminator="\r\n")
    w.writerow(header)
    w.writerows(table)
    return f.getvalue().encode()


def pin(raw):
    return sha256(raw).hexdigest()


def checked(doc=None, table=None):
    data = json.dumps(manifest() if doc is None else doc).encode()
    values = encode(rows() if table is None else table)
    return audit(data, pin(data), values, pin(values))


class TraceReadback(unittest.TestCase):
    def test_interleaving_separate_indices_clocks_roles_and_sign(self):
        out = checked()
        self.assertEqual(out["status"], "PASS")
        self.assertIn("NO_CLOCK_OR_PHYSICAL_VALIDATION", out["scope"])
        self.assertEqual(out["sample_counts"], {"OK": 6, "CLIPPED": 0, "INVALID": 0})
        d, r = out["channels"]
        self.assertEqual((d["time_role"], d["clock_id"], r["time_role"], r["clock_id"]),
                         ("START", "A", "CENTER", "B"))
        self.assertEqual([x["event_index"] for x in d["events"]], [3, 4])
        self.assertEqual([x["event_index"] for x in r["events"]], [11, 13])
        self.assertEqual(r["events"][0]["time_s"], "1/50000")
        self.assertEqual(r["events"][0]["values_si"], {"REFERENCE_V": "1/10",
                                                      "RETURN_I": "-1/500000"})
        self.assertEqual(r["events"][1]["values_si"], {"RETURN_I": "-1/500000",
                                                      "REFERENCE_V": "-1/5"})
        self.assertEqual(out["incomplete_events"], [])

    def test_channel_wide_quantity_coverage_does_not_satisfy_per_event_roster(self):
        # Preserve both channel-wide labels, but neither return event is complete.
        ss = [row for i, row in enumerate(rows()) if i not in (2, 5)]
        out = checked(table=ss)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(out["sample_counts"], {"OK": 4, "CLIPPED": 0, "INVALID": 0})
        self.assertEqual(out["incomplete_events"], [
            {"channel_id": "CH2", "event_index": 11, "missing_quantities": ["RETURN_I"]},
            {"channel_id": "CH2", "event_index": 13, "missing_quantities": ["REFERENCE_V"]},
        ])
        self.assertEqual(out["channels"][1]["events"][0]["values_si"], {"REFERENCE_V": "1/10"})
        self.assertEqual(out["channels"][1]["events"][1]["values_si"], {"RETURN_I": "-1/500000"})

    def test_frozen_roster_separates_wholly_missing_partial_and_unexpected(self):
        m = json.dumps(manifest()).encode()
        expected = json.dumps({"expected_events": {"CH2": [11, 12], "CH1": [3, 4]}}).encode()
        table = [r for i, r in enumerate(rows()) if i not in (2, 4)]
        values = encode(table)
        report = audit(m, pin(m), values, pin(values),
                       roster_bytes=expected, expected_roster_sha256=pin(expected))
        self.assertEqual(report["status"], "HOLD")
        self.assertEqual(report["expected_event_count"], 4)
        self.assertEqual(report["missing_events"], [{"channel_id": "CH1", "event_index": 4},
                                                   {"channel_id": "CH2", "event_index": 12}])
        self.assertEqual(report["unexpected_events"], [{"channel_id": "CH2", "event_index": 13}])
        self.assertEqual(report["incomplete_events"], [{"channel_id": "CH2", "event_index": 11,
                                                       "missing_quantities": ["RETURN_I"]}])
        self.assertEqual(report["sample_counts"]["OK"], 4)
        self.assertEqual([len(c["events"]) for c in report["channels"]], [1, 2])

    def test_frozen_roster_matches_sparse_indices_and_handles_empty_trace(self):
        m = json.dumps(manifest()).encode()
        expected = b'{"expected_events":{"CH1":[3,4],"CH2":[11,13]}}'
        for table, event_count in [(rows(), 0), ([], 4)]:
            v = encode(table)
            with self.subTest(event_count=event_count):
                out = audit(m, pin(m), v, pin(v), roster_bytes=expected,
                            expected_roster_sha256=pin(expected))
                self.assertEqual(out["status"], "HOLD" if event_count else "PASS")
                self.assertEqual(len(out["missing_events"]), event_count)
                self.assertEqual(out["unexpected_events"], [])
                self.assertEqual(out["incomplete_events"], [])
        self.assertNotIn("missing_events", checked())

    def test_frozen_roster_pins_and_identity_validation(self):
        m, v = json.dumps(manifest()).encode(), encode(rows())
        expected = b'{"expected_events":{"CH1":[3,4],"CH2":[11,13]}}'
        for a in (b'{"expected_events":{"CH1":[3,3],"CH2":[11]}}',
                  b'{"expected_events":{"CH1":[3],"CH2":[true]}}',
                  b'{"expected_events":{"CH1":[3],"CH1":[4],"CH2":[11]}}',
                  b'{"expected_events":{"CH1":[3],"ALIEN":[11]}}',
                  b'{"expected_events":{"CH1":[],"CH2":[11]}}'):
            with self.subTest(roster=a), self.assertRaises(ValueError):
                audit(m, pin(m), v, pin(v), roster_bytes=a, expected_roster_sha256=pin(a))
        with self.assertRaisesRegex(ValueError, "roster SHA-256"):
            audit(m, pin(m), v, pin(v), roster_bytes=expected,
                  expected_roster_sha256=pin(expected+b" "))
        with TemporaryDirectory() as d:
            mm, vv, rr = (Path(d)/name for name in ("manifest.json", "trace.csv", "roster.json"))
            mm.write_bytes(m); vv.write_bytes(v); rr.write_bytes(expected)
            cmd = [sys.executable, str(ROOT/"tools/audit_wgfmu_dual_trace_readback.py"),
                   str(mm), str(vv), "--expected-manifest-sha256", pin(m),
                   "--expected-csv-sha256", pin(v), "--roster", str(rr)]
            bad = subprocess.run(cmd, check=False, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("supplied together", json.loads(bad.stdout)["reason"])
            ok = subprocess.run(cmd + ["--expected-roster-sha256", pin(expected)],
                                check=False, capture_output=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["expected_roster_sha256"], pin(expected))

    def test_strict_roster_binds_normalized_layout_not_later_native_digest(self):
        doc = manifest()
        roster = {"expected_events": {"CH1": [3, 4], "CH2": [11, 13]},
                  "expected_channel_layout": {
                      c["channel_id"]: {k: c[k] for k in ("time_role", "clock_id", "quantities")}
                      for c in doc["channels"]}}
        data = json.dumps(roster).encode()
        legacy = json.dumps({"expected_events": roster["expected_events"]}).encode()

        def go(doc, table, evidence=data, strict=True):
            m, v = json.dumps(doc).encode(), encode(table)
            return audit(m, pin(m), v, pin(v), roster_bytes=evidence,
                        expected_roster_sha256=pin(evidence), require_channel_layout=strict)

        doc["native_result_sha256"] = "c"*64
        doc["channels"].reverse()
        doc["channels"][0]["quantities"].reverse()
        self.assertTrue(go(doc, rows())["frozen_channel_layout_verified"])
        self.assertEqual(go(doc, rows()[:-1])["status"], "HOLD")
        self.assertNotIn("frozen_channel_layout_verified", go(doc, rows(), legacy, False))
        with self.assertRaisesRegex(ValueError, "strict roster requires"):
            go(doc, rows(), legacy)

        for field, changed in (("time_role", "END"), ("clock_id", "A")):
            broken = manifest()
            broken["channels"][1][field] = changed
            with self.subTest(field=field):
                self.assertEqual(go(broken, rows(), legacy, False)["status"], "PASS")
                with self.assertRaisesRegex(ValueError, "contradicts frozen channel layout"):
                    go(broken, rows(), strict=False)

        # The reordered roles and the new CSV agree with each other and the
        # event count, but independently frozen channel semantics differ.
        swapped = manifest()
        swapped["channels"][0]["quantities"], swapped["channels"][1]["quantities"] = (
            swapped["channels"][1]["quantities"], swapped["channels"][0]["quantities"])
        table = [
            ["CH1", "3", "1", "1", "REFERENCE_V", "0", "OK"],
            ["CH1", "3", "1", "1", "RETURN_I", "0", "OK"],
            ["CH1", "4", "2", "1", "REFERENCE_V", "0", "OK"],
            ["CH1", "4", "2", "1", "RETURN_I", "0", "OK"],
            ["CH2", "11", "1", "1", "DRIVE_V", "0", "OK"],
            ["CH2", "13", "2", "1", "DRIVE_V", "0", "OK"],
        ]
        self.assertEqual(go(swapped, table, legacy, False)["status"], "PASS")
        with self.assertRaisesRegex(ValueError, "contradicts frozen channel layout"):
            go(swapped, table)

    def test_strict_channel_layout_cli_blocks_legacy_roster(self):
        with TemporaryDirectory() as tmp:
            m, v, r = (Path(tmp)/n for n in ("manifest.json", "trace.csv", "roster.json"))
            m.write_text(json.dumps(manifest()), encoding="utf-8")
            v.write_bytes(encode(rows()))
            r.write_text('{"expected_events":{"CH1":[3,4],"CH2":[11,13]}}', encoding="utf-8")
            cmd = [sys.executable, str(ROOT/"tools/audit_wgfmu_dual_trace_readback.py"),
                   str(m), str(v), "--expected-manifest-sha256", pin(m.read_bytes()),
                   "--expected-csv-sha256", pin(v.read_bytes()), "--require-channel-layout"]
            for extra in ([], ["--roster", str(r), "--expected-roster-sha256", pin(r.read_bytes())]):
                out = subprocess.run(cmd+extra, capture_output=True)
                self.assertEqual(out.returncode, 2, out.stderr)
                self.assertIn("strict roster requires", json.loads(out.stdout)["reason"])

    def test_frozen_apertures_match_exact_inclusive_per_event_bounds(self):
        m = json.dumps(manifest()).encode()
        roster = {"expected_events": {"CH1": [3, 4], "CH2": [11, 13]},
                  "expected_aperture_bounds_s": {
                      "CH1": {"3": ["0.000005", "0.000006"], "4": ["1/200000", "1/200000"]},
                      "CH2": {"11": ["0.000003", "1/250000"], "13": ["1/250000", "0.000006"]}}}
        r = json.dumps(roster).encode()

        def go(table):
            v = encode(table)
            return audit(m, pin(m), v, pin(v), roster_bytes=r, expected_roster_sha256=pin(r),
                         require_aperture_bounds=True)

        clean = go(rows())
        self.assertEqual(clean["status"], "PASS")
        self.assertEqual(clean["checked_aperture_count"], 4)
        self.assertEqual(clean["aperture_mismatches"], [])
        self.assertNotIn("checked_aperture_count", checked())

        # Both CH2 rows still agree with each other, the timestamps, and the
        # event roster. Only the independently frozen event aperture detects
        # this lower-bound breach; CH2 event 11 permits the same duration.
        changed = rows()
        for row in changed:
            if row[:2] == ["CH2", "13"]:
                row[3] = "0.000003"
        self.assertEqual(checked(table=changed)["status"], "PASS")
        out = go(changed)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(out["missing_events"], [])
        self.assertEqual(out["incomplete_events"], [])
        self.assertEqual(out["aperture_mismatches"], [
            {"channel_id": "CH2", "event_index": 13, "declared_aperture_s": "3/1000000",
             "expected_aperture_bounds_s": ["1/250000", "3/500000"]},
        ])

        missing = go([row for row in rows() if row[:2] != ["CH2", "13"]])
        self.assertEqual(missing["status"], "HOLD")
        self.assertEqual(missing["checked_aperture_count"], 3)
        self.assertEqual(missing["aperture_mismatches"], [])
        self.assertEqual(missing["missing_events"], [{"channel_id": "CH2", "event_index": 13}])

    def test_frozen_aperture_schema_fails_closed_and_strict_cli_requires_it(self):
        m, v = json.dumps(manifest()).encode(), encode(rows())
        events = {"CH1": [3], "CH2": [11]}
        valid = {"CH1": {"3": ["0.000004", "0.000006"]},
                 "CH2": {"11": ["0.000003", "0.000005"]}}
        for bounds in (None, {"CH1": valid["CH1"]}, {**valid, "CH1": {"03": [1, 1]}},
                       {**valid, "CH1": {"3": [1, 1], "4": [1, 1]}},
                       *({**valid, "CH1": {"3": bad}}
                         for bad in (["0", "1"], [2, 1], ["1e-7", "0.000001"],
                                     [True, 1], [1], "1/200000"))):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                r = json.dumps({"expected_events": events, "expected_aperture_bounds_s": bounds}).encode()
                audit(m, pin(m), v, pin(v), roster_bytes=r, expected_roster_sha256=pin(r))

        with TemporaryDirectory() as tmp:
            mm, vv, rr = (Path(tmp)/n for n in ("manifest.json", "trace.csv", "roster.json"))
            mm.write_bytes(m); vv.write_bytes(v)
            cmd = [sys.executable, str(ROOT/"tools/audit_wgfmu_dual_trace_readback.py"),
                   str(mm), str(vv), "--expected-manifest-sha256", pin(m), "--expected-csv-sha256", pin(v),
                   "--require-aperture-bounds"]
            r = json.dumps({"expected_events": events}).encode()
            rr.write_bytes(r)
            for extra in ([], ["--roster", str(rr), "--expected-roster-sha256", pin(r)]):
                out = subprocess.run(cmd+extra, capture_output=True)
                self.assertEqual(out.returncode, 2, out.stderr)
                self.assertIn("strict aperture check requires", json.loads(out.stdout)["reason"])
            full = {"CH1": [3, 4], "CH2": [11, 13]}
            all_bounds = {"CH1": {**valid["CH1"], "4": valid["CH1"]["3"]},
                          "CH2": {**valid["CH2"], "13": valid["CH2"]["11"]}}
            r = json.dumps({"expected_events": full, "expected_aperture_bounds_s": all_bounds}).encode()
            rr.write_bytes(r)
            out = subprocess.run(cmd+["--roster", str(rr), "--expected-roster-sha256", pin(r)],
                                 capture_output=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(json.loads(out.stdout)["checked_aperture_count"], 4)

    def test_equal_declared_clocks_and_times_never_assert_pairing(self):
        doc = manifest()
        doc["channels"][1]["clock_id"] = "A"
        out = checked(doc)
        self.assertNotIn("paired", out)
        self.assertIn("NO_CLOCK", out["scope"])
        # Samples at the same numeric time, genuinely different event indices,
        # differing integration aperture and role must not be merged.
        self.assertEqual([c["time_role"] for c in out["channels"]], ["START", "CENTER"])
        self.assertEqual(out["channels"][0]["events"][0]["event_index"], 3)
        self.assertEqual(out["channels"][1]["events"][0]["event_index"], 11)

    def test_bad_flags_remain_grouped_and_hold(self):
        ss = rows()
        ss[2][-2:] = ["", "INVALID"]
        ss[4][-1] = "CLIPPED"
        out = checked(table=ss)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(out["sample_counts"], {"OK": 4, "CLIPPED": 1, "INVALID": 1})
        self.assertIsNone(out["channels"][1]["events"][0]["values_si"]["RETURN_I"])
        self.assertEqual(out["incomplete_events"], [])

    def test_pins_alias_duplicate_json_and_non_native_header_fail_closed(self):
        m = json.dumps(manifest()).encode()
        s = encode(rows())
        with self.assertRaises(ValueError):
            audit(m, pin(m+b" "), s, pin(s))
        with self.assertRaises(ValueError):
            audit(m, pin(m), s, pin(s+b"\n"))
        doc = manifest()
        doc["native_result_sha256"] = pin(s)
        m2 = json.dumps(doc).encode()
        with self.assertRaises(ValueError):
            audit(m2, pin(m2), s, pin(s))
        for malformed in [b'{"channels":[], "channels":[]}', m[:-1]+b', "extra": 3}']:
            with self.assertRaises(ValueError):
                audit(malformed, pin(malformed), s, pin(s))
        native = b"Time,Voltage,Current\n0,0.1,-0.000002\n"
        with self.assertRaises(ValueError):
            audit(m, pin(m), native, pin(native))

    def test_missing_role_alias_order_duplicate_and_bad_aperture(self):
        for field, val in [("channel_id", "CH1"), ("quantities", ["DRIVE_V"]),
                           ("time_role", "UNKNOWN")]:
            d = manifest()
            d["channels"][1][field] = val
            with self.subTest(field=field), self.assertRaises(ValueError):
                checked(doc=d)
        for idx, column, val in [(2, 2, "0"), (2, 3, "0"), (2, 3, "0.000005"),
                                  (3, 1, "10"), (3, 1, "11"), (3, 2, "1/50000"),
                                  (2, 4, "REFERENCE_V"), (3, 5, "2e-6"),
                                  (2, 0, "CH1"), (4, 6, "BAD"), (2, 5, "")]:
            ss = rows()
            ss[idx][column] = val
            with self.subTest(i=idx, col=column, val=val), self.assertRaises(ValueError):
                checked(table=ss)
        for ss in ([r for r in rows() if r[4] != "REFERENCE_V"],
                   [r for r in rows() if r[0] != "CH1"]):
            with self.assertRaises(ValueError):
                checked(table=ss)

    def test_deterministic_interleaving_oracle(self):
        rng = random.Random(1400)
        for _ in range(140):
            queues = [[], []]
            for role, chan in enumerate(("CH1", "CH2")):
                for i in range(1, 2+rng.randrange(8)):
                    qs = ["DRIVE_V"] if role == 0 else ["REFERENCE_V", "RETURN_I"]
                    for q in qs:
                        val = str(Fraction(rng.randint(-1000, 1000), 1000))
                        queues[role].append([chan, str(i), str(Fraction(i, 10)),
                                             "1/10000", q, val, "OK"])
            expect = [{(int(r[1]), r[4]): r[5] for r in queue} for queue in queues]
            order = []
            while queues[0] or queues[1]:
                slot = rng.choice([i for i, q in enumerate(queues) if q])
                order.append(queues[slot].pop(0))
            out = checked(table=order)
            self.assertEqual(out["status"], "PASS")
            actual = [{(event["event_index"], q): v
                       for event in c["events"] for q, v in event["values_si"].items()}
                      for c in out["channels"]]
            self.assertEqual(actual, expect)

    def test_live_cli_ok_and_hold(self):
        with TemporaryDirectory() as tmp:
            m, s = Path(tmp)/"manifest.json", Path(tmp)/"normalized.csv"
            m.write_text(json.dumps(manifest()), encoding="utf-8")
            s.write_bytes(encode(rows()))
            command = [sys.executable, str(ROOT/"tools/audit_wgfmu_dual_trace_readback.py"),
                       str(m), str(s), "--expected-manifest-sha256", pin(m.read_bytes()),
                       "--expected-csv-sha256", pin(s.read_bytes())]
            ok = subprocess.run(command, check=False, capture_output=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["status"], "PASS")
            s.write_bytes(encode(rows()[:-1]))
            incomplete = subprocess.run(command[:-1] + [pin(s.read_bytes())],
                                        check=False, capture_output=True)
            self.assertEqual(incomplete.returncode, 2)
            self.assertEqual(json.loads(incomplete.stdout)["incomplete_events"], [
                {"channel_id": "CH2", "event_index": 13, "missing_quantities": ["REFERENCE_V"]},
            ])
            s.write_bytes(s.read_bytes()+b" ")
            bad = subprocess.run(command, check=False, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(json.loads(bad.stdout)["status"], "HOLD")
