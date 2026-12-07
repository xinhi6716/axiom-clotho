import csv
from hashlib import sha256
from itertools import groupby, product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_wgfmu_native_export_roster import audit


EVENTS = [("V", 0, "AVERAGED"), ("V", 1, "AVERAGED"),
          ("I", 0, "RAW"), ("I", 1, "RAW")]
COUNTS = (2, 4, 3, 1)
HEADER = "channel_id,event_index,export_mode,point_index\n"


def pin(raw):
    return sha256(raw).hexdigest()


def plan(events=EVENTS, counts=COUNTS):
    return json.dumps({"events": [dict(channel_id=c, event_index=e, export_mode=m,
                                      returned_rows=n)
                                  for (c, e, m), n in zip(events, counts)]}).encode()


def ledger(events=EVENTS, counts=COUNTS):
    return (HEADER + "".join(f"{c},{e},{m},{i}\n"
                             for (c, e, m), n in zip(events, counts) for i in range(n))).encode()


def check(rows, expected=None):
    expected = plan() if expected is None else expected
    return audit(rows, pin(rows), expected, pin(expected))


class TestNativeExportRoster(unittest.TestCase):
    def test_accept_interleaved_rows_incorrect_to_assume_global_order(self):
        lines = ledger().splitlines(keepends=True)
        out = check(b"".join(lines[:1] + list(reversed(lines[1:]))))
        self.assertEqual(out["status"], "PASS")
        self.assertEqual((out["expected_rows"], out["observed_rows"]), (10, 10))
        self.assertEqual(out["scope"], "PINNED_EXPORTED_ROW_LEDGER_ONLY")

    def test_every_balanced_positive_allocation(self):
        # Aggregate count and every event present accept all 84 inputs.
        # Per-channel totals accept 15, including 14 wrong allocations.
        total = channel_balanced = passed = 0
        for allocation in product(range(1, 8), repeat=4):
            if sum(allocation) != 10:
                continue
            total += 1
            channel_balanced += sum(allocation[:2]) == 6
            out = check(ledger(counts=allocation))
            passed += out["status"] == "PASS"
            self.assertEqual(out["status"] == "PASS", allocation == COUNTS)
        self.assertEqual((total, channel_balanced, passed), (84, 15, 1))

    def test_equal_count_duplicate_substitution_and_wrong_index(self):
        rows = ledger().replace(b"V,0,AVERAGED,1", b"V,0,AVERAGED,0")
        out = check(rows)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(out["count_mismatches"], [])
        self.assertEqual(out["duplicate_points"], [["V", 0, "AVERAGED", 0, 2]])
        self.assertEqual(out["point_index_mismatches"], [["V", 0, "AVERAGED", [1], []]])
        rows = ledger().replace(b"V,0,AVERAGED,1", b"V,0,AVERAGED,2")
        out = check(rows)
        self.assertEqual(out["point_index_mismatches"], [["V", 0, "AVERAGED", [1], [2]]])
        self.assertEqual(out["duplicate_points"], [])

    def test_missing_unexpected_and_mode_mismatch_distinct(self):
        rows = ledger().replace(b"V,0,AVERAGED", b"V,0,RAW")
        rows = rows.replace(b"I,1,RAW", b"I,2,RAW")
        out = check(rows)
        self.assertEqual(out["missing_events"], [["I", 1]])
        self.assertEqual(out["unexpected_events"], [["I", 2]])
        self.assertEqual(out["mode_mismatches"], [["V", 0, "AVERAGED", ["RAW"]]])
        self.assertEqual(out["count_mismatches"], [])
        out = check(ledger() + b"V,0,RAW,0\n")
        self.assertEqual(out["mode_mismatches"], [["V", 0, "AVERAGED", ["AVERAGED", "RAW"]]])
        self.assertEqual(out["observed_rows"], 11)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(len(check(HEADER.encode())["missing_events"]), 4)

    def test_reject_invalid_schemas_and_do_not_repair_index(self):
        for rows in (b"wrong\n", ledger() + b"V,1,RAW,01\n",
                     ledger() + b"V,1,INFERRED,1\n", ledger() + b'"unfinished',
                     ledger() + b"V,01,RAW,1\n", ledger() + b"\xff"):
            with self.subTest(rows=rows), self.assertRaises((ValueError, csv.Error)):
                check(rows)
        for expected in (plan(events=EVENTS + [EVENTS[0]], counts=COUNTS + (1,)),
                         plan(counts=(True, 4, 3, 1)), plan(counts=(0, 4, 3, 1)),
                         plan(counts=(10000, 4, 3, 1)), b'{"events":[],"events":[]}'):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                check(ledger(), expected)

    def test_live_cli_uses_separate_pins_and_distinct_exit_codes(self):
        script = (Path(__file__).resolve().parents[1] / "tools" /
                  "audit_wgfmu_native_export_roster.py")
        with TemporaryDirectory() as temp:
            a, b = Path(temp, "a.csv"), Path(temp, "b.json")

            def run(rows, expected, row_pin, plan_pin):
                a.write_bytes(rows)
                b.write_bytes(expected)
                result = subprocess.run([sys.executable, str(script), str(a), str(b),
                                         "--expected-ledger-sha256", row_pin,
                                         "--expected-roster-sha256", plan_pin],
                                        text=True, capture_output=True, check=False)
                return result.returncode, json.loads(result.stdout)

            rows, expected = ledger(), plan()
            self.assertEqual(run(rows, expected, pin(rows), pin(expected)), (0, check(rows)))
            self.assertEqual(run(rows+b" ", expected, pin(rows), pin(expected))[0], 2)
            self.assertEqual(run(rows, expected+b" ", pin(rows), pin(expected))[0], 2)
            rows = ledger(counts=(1, 5, 3, 1))
            self.assertEqual(run(rows, expected, pin(rows), pin(expected)), (1, check(rows)))

    def test_frozen_native_ranges_catch_equal_length_event_swap(self):
        events = [("V", 3, "AVERAGED"), ("V", 9, "AVERAGED"),
                  ("I", 3, "RAW"), ("I", 9, "RAW")]
        counts = (2, 2, 2, 2)
        starts = (4, 10, 4, 11)
        base_plan = plan(events, counts)
        ordered = ledger(events, counts)
        self.assertEqual(check(ordered, base_plan)["status"], "PASS")
        data = json.loads(base_plan)
        data["index_basis"] = "CHANNEL_MODE_GLOBAL"
        for event, start in zip(data["events"], starts):
            event["native_start_index"] = start
        expected = json.dumps(data).encode()
        header = HEADER.strip() + ",native_point_index\n"
        local = [(c, e, m, i) for c, e, m in events for i in range(2)]

        def native(values):
            rows = list(zip(local, values))
            # Transport row order does not change membership or ordinals.
            return (header + "".join(f"{c},{e},{m},{i},{v}\n"
                    for (c,e,m,i),v in reversed(rows))).encode()

        correct = [s+i for s in starts for i in range(2)]
        out = check(native(correct), expected)
        self.assertEqual(out["status"], "PASS")
        self.assertEqual(out["scope"], "PINNED_EXPORTED_ROW_WITH_NATIVE_AXIS_LEDGER_ONLY")
        altered = correct[2:4] + correct[:2] + correct[4:]
        self.assertEqual(sorted(altered[:4]), sorted(correct[:4]))
        out = check(native(altered), expected)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(out["count_mismatches"], [])
        self.assertEqual(out["point_index_mismatches"], [])
        self.assertEqual(out["native_point_index_mismatches"], [
            ["V", 3, "AVERAGED", 0, 4, 10, 1],
            ["V", 3, "AVERAGED", 1, 5, 11, 1],
            ["V", 9, "AVERAGED", 0, 10, 4, 1],
            ["V", 9, "AVERAGED", 1, 11, 5, 1],
        ])

    def test_strict_native_requires_contract_and_disjoint_frozen_ranges(self):
        csv_bytes, legacy = ledger(), plan()
        with self.assertRaisesRegex(ValueError, "required frozen native index basis"):
            audit(csv_bytes, pin(csv_bytes), legacy, pin(legacy), require_native_axis=True)
        data = json.loads(legacy)
        data["index_basis"] = "CHANNEL_MODE_GLOBAL"
        for event, start in zip(data["events"], [0,1,0,3]):
            event["native_start_index"] = start
        with self.assertRaisesRegex(ValueError,"overlapping frozen native ranges"):
            check(csv_bytes, json.dumps(data).encode())
        data["events"][1]["native_start_index"] = 2
        with self.assertRaisesRegex(ValueError,"unexpected export ledger header"):
            check(csv_bytes, json.dumps(data).encode())
        data["events"][1]["native_start_index"] = 9_999_999_999
        with self.assertRaisesRegex(ValueError,"invalid native_start_index or native range"):
            check(csv_bytes, json.dumps(data).encode())

    def test_shared_axis_checks_literal_overlap_without_assuming_labels_or_modes(self):
        header = HEADER.strip() + ",native_point_index\n"
        for start_a, start_b, count_a, count_b, shared in product(
                range(4), range(4), (1,2), (1,2), (False, True)):
            data = json.loads(plan([("A",0,"RAW"),("B",0,"AVERAGED")], (count_a,count_b)))
            data["index_basis"] = "CHANNEL_MODE_GLOBAL"
            for event, start in zip(data["events"], (start_a,start_b)):
                event["native_start_index"] = start
            roster = json.dumps(data).encode()
            mapping = json.dumps({"roster_sha256":pin(roster), "axes":[
                {"channel_id":"A","export_mode":"RAW","ordinal_space_id":"shared"},
                {"channel_id":"B","export_mode":"AVERAGED","ordinal_space_id":
                    "shared" if shared else "separate"}]}).encode()
            values_a = list(range(start_a,start_a+count_a))
            values_b = list(range(start_b,start_b+count_b))
            make_rows = lambda rhs: (header + "".join(
                f"{c},0,{mode},{i},{v}\n" for c,mode,values in (
                    ("A","RAW",values_a), ("B","AVERAGED",rhs))
                for i,v in enumerate(values))).encode()
            def checked(rows):
                return audit(rows,pin(rows),roster,pin(roster),native_axis_map=mapping,
                             expected_native_axis_map_sha256=pin(mapping))
            rows = make_rows(values_b)
            self.assertEqual(check(rows,roster)["status"],"PASS")
            if shared and set(values_a) & set(values_b):
                with self.assertRaisesRegex(ValueError,"shared ordinal space"):
                    checked(rows)
                continue
            self.assertEqual(checked(rows)["status"],"PASS")
            for shift in (-1,0,1,2):
                altered = [i+shift for i in values_b]
                if min(altered) < 0:
                    continue
                collisions = sorted(set(altered) & set(values_a)) if shared else []
                actual = checked(make_rows(altered))
                self.assertEqual(actual["shared_native_ordinal_collisions"], [
                    ["shared",i,[["A",0,"RAW",values_a.index(i)],
                                 ["B",0,"AVERAGED",altered.index(i)]]] for i in collisions
                ])

    def test_axis_map_roster_scope_and_exact_membership_with_cli_pin(self):
        data = json.loads(plan([("A",0,"RAW"),("B",0,"RAW")],(1,1)))
        data["index_basis"] = "CHANNEL_MODE_GLOBAL"
        for event,start in zip(data["events"],(0,2)):
            event["native_start_index"] = start
        roster = json.dumps(data).encode()
        rows = (HEADER.strip()+",native_point_index\nA,0,RAW,0,0\nB,0,RAW,0,2\n").encode()
        axes = [{"channel_id":k,"export_mode":"RAW","ordinal_space_id":"same"} for k in "AB"]
        doc = {"roster_sha256":pin(roster),"axes":axes}
        def checked(mapping, digest=None):
            raw = json.dumps(mapping).encode()
            return audit(rows,pin(rows),roster,pin(roster),native_axis_map=raw,
                         expected_native_axis_map_sha256=digest or pin(raw))
        for invalid in ({**doc,"roster_sha256":"a"*64}, {**doc,"axes":axes[:1]},
                        {**doc,"axes":axes+[axes[1]]},
                        {**doc,"axes":[axes[0],{**axes[1],"export_mode":"AVERAGED"}]},
                        {**doc,"axes":[axes[0],{**axes[1],"ordinal_space_id":True}]}):
            with self.assertRaises(ValueError):
                checked(invalid)
        with self.assertRaisesRegex(ValueError,"native-axis map SHA-256"):
            checked(doc,"b"*64)
        with self.assertRaisesRegex(ValueError,"requires a frozen native index basis"):
            audit(ledger(),pin(ledger()),plan(),pin(plan()),
                  native_axis_map=json.dumps(doc).encode(),
                  expected_native_axis_map_sha256=pin(json.dumps(doc).encode()))
        with TemporaryDirectory() as tmp:
            raw = json.dumps(doc).encode()
            paths = [Path(tmp,name) for name in ("ledger","roster","map")]
            for path,payload in zip(paths,(rows,roster,raw)):
                path.write_bytes(payload)
            script = Path(__file__).resolve().parents[1] / "tools/audit_wgfmu_native_export_roster.py"
            cmd = [sys.executable,str(script),*map(str,paths[:2]),
                   "--expected-ledger-sha256",pin(rows),"--expected-roster-sha256",pin(roster),
                   "--native-axis-map",str(paths[2]),"--expected-native-axis-map-sha256",pin(raw)]
            got = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(got.stdout), checked(doc))

    @staticmethod
    def capacity_fixture(start_a, start_b, count_a=1, count_b=2):
        data = json.loads(plan([("A",0,"RAW"),("B",0,"AVERAGED")],(count_a,count_b)))
        data["index_basis"] = "CHANNEL_MODE_GLOBAL"
        for event,start in zip(data["events"],(start_a,start_b)):
            event["native_start_index"] = start
        roster = json.dumps(data).encode()
        axes = [{"channel_id":"A","export_mode":"RAW","ordinal_space_id":"same"},
                {"channel_id":"B","export_mode":"AVERAGED","ordinal_space_id":"same"}]
        mapping = json.dumps({"roster_sha256":pin(roster),"axes":axes}).encode()
        def make_rows(shift_b=0):
            return (HEADER.strip()+",native_point_index\n"+"".join(
                f"{c},0,{mode},{i},{start+shift+i}\n"
                for c,mode,start,count,shift in (
                    ("A","RAW",start_a,count_a,0),("B","AVERAGED",start_b,count_b,shift_b))
                for i in range(count))).encode()
        return roster, mapping, make_rows

    def test_capacity_half_open_matches_literal_membership_with_origin_and_edges(self):
        for origin,width,start_a,offset in product((0,1,4), (1,2,4), range(4), (1,2,3)):
            start_b = start_a+offset
            roster,mapping,make_rows = self.capacity_fixture(start_a,start_b)
            doc = {"native_axis_map_sha256":pin(mapping),"unit":"NATIVE_POINT_ORDINAL",
                   "spaces":[{"ordinal_space_id":"same","first_native_index":origin,
                              "end_native_index_exclusive":origin+width}]}
            raw = json.dumps(doc).encode()
            expected = set(range(origin,origin+width))
            def checked(rows):
                return audit(rows,pin(rows),roster,pin(roster),native_axis_map=mapping,
                             expected_native_axis_map_sha256=pin(mapping),native_axis_capacity=raw,
                             expected_native_axis_capacity_sha256=pin(raw))
            good = make_rows()
            if not {start_a,start_b,start_b+1} <= expected:
                self.assertEqual(check(good,roster)["status"],"PASS")
                with self.assertRaisesRegex(ValueError,"outside its declared ordinal-space capacity"):
                    checked(good)
                continue
            self.assertEqual(checked(good)["status"],"PASS")
            for shift in (-1,0,1,2):
                found = checked(make_rows(shift))
                self.assertEqual(found["native_ordinals_outside_space_capacity"], [
                    ["same", index, origin, origin+width, [["B",0,"AVERAGED",point]]]
                    for point,index in enumerate((start_b+shift,start_b+shift+1))
                    if index not in expected
                ])
                if shift:
                    self.assertEqual(found["status"],"HOLD")
                self.assertEqual(found["observed_rows"],3)

    def test_capacity_preserves_maximum_ordinal_and_requires_separate_exact_pin(self):
        roster,mapping,make_rows = self.capacity_fixture(9_999_999_997,9_999_999_998)
        rows = make_rows()
        row = {"ordinal_space_id":"same","first_native_index":9_999_999_997,
               "end_native_index_exclusive":10_000_000_000}
        doc = {"native_axis_map_sha256":pin(mapping),"unit":"NATIVE_POINT_ORDINAL","spaces":[row]}
        def checked(obj, digest=None, map_raw=mapping):
            raw = json.dumps(obj).encode()
            return audit(rows,pin(rows),roster,pin(roster),native_axis_map=map_raw,
                         expected_native_axis_map_sha256=pin(map_raw) if map_raw else None,
                         native_axis_capacity=raw,
                         expected_native_axis_capacity_sha256=digest or pin(raw))
        self.assertEqual(checked(doc)["status"],"PASS")
        with self.assertRaisesRegex(ValueError,"requires a pinned native-axis map"):
            checked(doc,map_raw=None)
        with self.assertRaisesRegex(ValueError,"native-axis capacity SHA-256"):
            checked(doc,"a"*64)
        for invalid in ({**doc,"native_axis_map_sha256":"a"*64}, {**doc,"unit":"BYTES"},
                        {**doc,"spaces":[row,row]}, {**doc,"spaces":[{**row,"ordinal_space_id":"x"}]},
                        {**doc,"spaces":[{**row,"first_native_index":True}]},
                        {**doc,"spaces":[{**row,"end_native_index_exclusive":10_000_000_001}]}):
            with self.assertRaises(ValueError):
                checked(invalid)
        with TemporaryDirectory() as tmp:
            raw = json.dumps(doc).encode()
            paths = [Path(tmp,name) for name in ("ledger","roster","map","capacity")]
            for path,payload in zip(paths,(rows,roster,mapping,raw)):
                path.write_bytes(payload)
            script = Path(__file__).resolve().parents[1] / "tools/audit_wgfmu_native_export_roster.py"
            cmd = [sys.executable,str(script),*map(str,paths[:2]),
                   "--expected-ledger-sha256",pin(rows),"--expected-roster-sha256",pin(roster),
                   "--native-axis-map",str(paths[2]),"--expected-native-axis-map-sha256",pin(mapping),
                   "--native-axis-capacity",str(paths[3]),
                   "--expected-native-axis-capacity-sha256",pin(raw)]
            got = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(got.stdout),checked(doc))
            paths[3].write_bytes(raw+b" ")
            got = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(got.returncode,2)
            self.assertRegex(json.loads(got.stdout)["reason"],"capacity SHA-256")

    @staticmethod
    def hole_artifacts(mapping, ranges):
        capacity = json.dumps({
            "native_axis_map_sha256": pin(mapping), "unit": "NATIVE_POINT_ORDINAL",
            "spaces": [{"ordinal_space_id": "same", "first_native_index": 10,
                        "end_native_index_exclusive": 18}],
        }).encode()
        doc = {
            "native_axis_capacity_sha256": pin(capacity), "unit": "NATIVE_POINT_ORDINAL",
            "spaces": [{"ordinal_space_id": "same", "unavailable_ranges": ranges}],
        }
        return capacity, doc

    @staticmethod
    def check_holes(roster, mapping, capacity, doc, rows, *, holes_pin=None):
        holes = json.dumps(doc).encode()
        return audit(rows, pin(rows), roster, pin(roster), native_axis_map=mapping,
                     expected_native_axis_map_sha256=pin(mapping), native_axis_capacity=capacity,
                     expected_native_axis_capacity_sha256=pin(capacity) if capacity else None,
                     native_axis_holes=holes, expected_native_axis_holes_sha256=holes_pin or pin(holes))

    def test_unavailable_ordinals_match_literal_planned_and_observed_sets(self):
        roster, mapping, make_rows = self.capacity_fixture(11, 15)
        planned = {11, 15, 16}
        for mask in range(256):
            forbidden = {10 + x for x in range(8) if mask & (1 << x)}
            ranges = [[x, x + 1] for x in sorted(forbidden)]
            capacity, doc = self.hole_artifacts(mapping, ranges)
            if planned & forbidden:
                self.assertEqual(check(make_rows(), roster)["status"], "PASS")
                with self.assertRaisesRegex(ValueError, "crosses a declared unavailable ordinal"):
                    self.check_holes(roster, mapping, capacity, doc, make_rows())
                continue
            for shift in range(-5, 3):
                result = self.check_holes(roster, mapping, capacity, doc, make_rows(shift))
                self.assertEqual(result["native_ordinals_in_unavailable_ranges"], [
                    ["same", ordinal, ordinal, ordinal + 1, [["B", 0, "AVERAGED", point]]]
                    for point, ordinal in enumerate((15 + shift, 16 + shift)) if ordinal in forbidden
                ])
                self.assertEqual(result["status"], "HOLD" if shift else "PASS")
                self.assertEqual(result["expected_rows"], result["observed_rows"])
        # A hole in the interior of an event, not merely at its endpoints.
        r, m, make = self.capacity_fixture(11, 14, count_b=4)
        cap, doc = self.hole_artifacts(m, [[15,16]])
        with self.assertRaisesRegex(ValueError, "crosses a declared unavailable ordinal"):
            self.check_holes(r, m, cap, doc, make())

    def test_unavailable_spaces_require_exact_scope_valid_intervals_and_cli_pin(self):
        roster, mapping, make_rows = self.capacity_fixture(11, 15)
        capacity, good = self.hole_artifacts(mapping, [[12,15], [17,18]])
        row = good["spaces"][0]
        got = self.check_holes(roster, mapping, capacity, good, make_rows(1))
        self.assertEqual(got["native_ordinals_in_unavailable_ranges"],
                         [["same",17,17,18,[["B",0,"AVERAGED",1]]]])
        for altered in ({**good, "unit": "COUNT"},
                        {**good, "native_axis_capacity_sha256": "f"*64},
                        {**good, "spaces": []},
                        {**good, "spaces": [row,row]},
                        {**good, "spaces": [{**row, "ordinal_space_id":"unknown"}]},
                        *({**good, "spaces": [{**row, "unavailable_ranges": r}]}
                          for r in ([[12,15],[14,15]], [[17,18],[12,15]], [[9,10]],
                                    [[17,19]], [[12,12]], [[True,13]], [[12,"13"]]))):
            with self.assertRaises(ValueError):
                self.check_holes(roster,mapping,capacity,altered,make_rows())
        with self.assertRaisesRegex(ValueError, "require a pinned native-axis capacity"):
            self.check_holes(roster,mapping,None,good,make_rows())
        with self.assertRaisesRegex(ValueError, "native-axis holes SHA-256"):
            self.check_holes(roster,mapping,capacity,good,make_rows(),holes_pin="e"*64)
        with TemporaryDirectory() as tmp:
            raw = json.dumps(good).encode()
            rows = make_rows()
            paths = [Path(tmp,name) for name in ("ledger","roster","map","capacity","holes")]
            for path,obj in zip(paths,(rows,roster,mapping,capacity,raw)):
                path.write_bytes(obj)
            script = Path(__file__).resolve().parents[1]/"tools/audit_wgfmu_native_export_roster.py"
            cmd = [sys.executable,str(script),*map(str,paths[:2]),
                   "--expected-ledger-sha256",pin(rows),"--expected-roster-sha256",pin(roster),
                   "--native-axis-map",str(paths[2]),"--expected-native-axis-map-sha256",pin(mapping),
                   "--native-axis-capacity",str(paths[3]),
                   "--expected-native-axis-capacity-sha256",pin(capacity),
                   "--native-axis-holes",str(paths[4]),"--expected-native-axis-holes-sha256",pin(raw)]
            result = subprocess.run(cmd,check=True,capture_output=True,text=True)
            self.assertEqual(json.loads(result.stdout),
                             self.check_holes(roster,mapping,capacity,good,rows))
            paths[-1].write_bytes(raw+b" ")
            held = subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(held.returncode,2)
            self.assertRegex(json.loads(held.stdout)["reason"],"native-axis holes SHA-256")

    def test_ordinal_coverage_agrees_with_literal_claim_multisets(self):
        roster, mapping, _ = self.capacity_fixture(11, 15)
        cap, holes = self.hole_artifacts(mapping, [[10,11], [12,14], [17,18]])
        rows = [
            ("A",0,"RAW",0,11),         # correct, expected at 11
            ("B",0,"AVERAGED",0,15),    # correct, expected at 15
            ("B",0,"AVERAGED",1,16),    # correct, expected at 16
            ("A",0,"RAW",0,15),         # conflicts locally with A and on-axis with B
            ("B",0,"AVERAGED",1,10),    # conflicting local point in unavailable hole
            ("B",9,"AVERAGED",0,11),    # unexpected event competing at 11
            ("B",0,"RAW",1,16),         # unmapped mode can never supply coverage
        ]
        correct = dict(zip((11,15,16), rows[:3]))
        allowed = {(r[0],r[2]) for r in rows[:3]}
        for counts in product(range(3), repeat=len(rows)):
            ledger_rows = [r for r,n in zip(rows,counts) for _ in range(n)]
            raw = (HEADER.rstrip()+",native_point_index\n"+
                   "".join(",".join(map(str,row))+"\n" for row in reversed(ledger_rows))).encode()
            got = self.check_holes(roster, mapping, cap, holes, raw)
            represented = set()
            for ordinal, row in correct.items():
                matching_point = [candidate for candidate in ledger_rows if candidate[:4] == row[:4]]
                matching_ordinal = [candidate for candidate in ledger_rows
                                    if (candidate[0],candidate[2]) in allowed and candidate[4] == ordinal]
                if matching_point == matching_ordinal == [row]:
                    represented.add(ordinal)
            result, = got["declared_ordinal_space_coverage"]
            missing = set(correct) - represented
            actual = {i for start,stop in result["unrepresented_expected_ordinal_ranges"]
                      for i in range(start,stop)}
            self.assertEqual((got["observed_rows"], actual), (len(ledger_rows), missing))
            # Classify with literal per-slot reconstruction, independently of
            # the interval walk. A second native coordinate can still be a
            # repeated local point, even if it does not claim this slot.
            expected_reasons = {name: {"count": 0, "first_witness": None} for name in
                                ("NO_MAPPED_CLAIM", "CONTESTED_ORDINAL", "WRONG_LINEAGE",
                                 "DUPLICATE_LOCAL_POINT")}
            per_index_labels = {}
            for index in sorted(missing):
                slots = sorted({r[:4] for r in ledger_rows
                                if r[4] == index and (r[0],r[2]) in allowed})
                wanted = correct[index][:4]
                if not slots:
                    label = "NO_MAPPED_CLAIM"
                elif slots == [wanted]:
                    label = "DUPLICATE_LOCAL_POINT"
                else:
                    label = "CONTESTED_ORDINAL" if len(slots) > 1 else "WRONG_LINEAGE"
                per_index_labels[index] = label
                item = expected_reasons[label]
                item["count"] += 1
                if item["first_witness"] is None:
                    item["first_witness"] = {
                        "native_point_index": index,
                        "expected_claim": list(wanted),
                        "observed_claimant_count": len(slots),
                        "first_observed_claimants": [
                            {"claim": list(c), "local_point_row_count":
                             sum(r[:4] == c for r in ledger_rows)}
                            for c in slots[:2]
                        ],
                    }
            runs = []
            for (label, _), group in groupby(enumerate(sorted(missing)),
                    key=lambda kv: (per_index_labels[kv[1]], kv[1] - kv[0])):
                seq = [index for _,index in group]
                runs.append({"first_native_index": seq[0],
                             "end_native_index_exclusive": seq[-1] + 1,
                             "reason": label})
            self.assertEqual(result, {
                "ordinal_space_id": "same", "expected_ordinal_count": 3,
                "uniquely_represented_expected_ordinal_count": len(represented),
                "unrepresented_expected_ordinal_count": len(missing),
                "unrepresented_expected_ordinal_ranges":
                    [[i, j] for i,j in ((11,12), (15,17)) if set(range(i,j)) <= missing] +
                    ([] if {15,16} <= missing else [[i,i+1] for i in (15,16) if i in missing]),
                "unrepresented_expected_ordinal_reasons": expected_reasons,
                "unrepresented_expected_ordinal_reason_runs": runs,
                "declared_capacity_span": 8,
                "available_in_declared_capacity_after_pinned_holes": 4,
                "available_outside_frozen_plan_after_pinned_holes": 1,
            })

    def test_coverage_reason_retains_first_two_sorted_competing_claims(self):
        roster, mapping, _ = self.capacity_fixture(11, 15)
        cap, holes = self.hole_artifacts(mapping, [[10,11], [12,14], [17,18]])
        raw = (HEADER.rstrip()+",native_point_index\n"
               "B,9,AVERAGED,0,11\n"
               "B,0,AVERAGED,1,11\n"
               "A,0,RAW,0,11\n"
               "A,0,RAW,0,11\n"
               "B,0,AVERAGED,0,15\n").encode()
        result, = self.check_holes(roster, mapping, cap, holes, raw)[
            "declared_ordinal_space_coverage"]
        reasons = result["unrepresented_expected_ordinal_reasons"]
        self.assertEqual(reasons["CONTESTED_ORDINAL"], {"count": 1, "first_witness": {
            "native_point_index": 11, "expected_claim": ["A",0,"RAW",0],
            "observed_claimant_count": 3,
            "first_observed_claimants": [
                 {"claim": ["A",0,"RAW",0], "local_point_row_count": 2},
                 {"claim": ["B",0,"AVERAGED",1], "local_point_row_count": 1},
            ],
        }})
        self.assertEqual(reasons["DUPLICATE_LOCAL_POINT"], {"count": 0, "first_witness": None})
        self.assertEqual(reasons["NO_MAPPED_CLAIM"]["first_witness"]["native_point_index"],16)
        self.assertEqual(sum(v["count"] for v in reasons.values()),
                         result["unrepresented_expected_ordinal_count"])

    def test_homogeneous_reason_runs_split_one_gap_and_merge_across_events(self):
        roster, mapping, _ = self.capacity_fixture(10, 14, count_a=4, count_b=4)
        cap, holes = self.hole_artifacts(mapping, [])
        rows = ("A,0,RAW,2,12", "B,7,AVERAGED,0,12",
                "A,0,RAW,3,13", "B,7,AVERAGED,1,13",
                "B,7,AVERAGED,2,14", "B,7,AVERAGED,3,15",
                "B,0,AVERAGED,2,16", "B,0,AVERAGED,2,16",
                "B,0,AVERAGED,3,17", "B,0,AVERAGED,3,17")
        def inspect(ledger_rows):
            raw = (HEADER.rstrip()+",native_point_index\n" +
                   "".join(row+"\n" for row in ledger_rows)).encode()
            result, = self.check_holes(roster, mapping, cap, holes, raw)[
                "declared_ordinal_space_coverage"]
            return result
        result = inspect(rows)
        self.assertEqual(result, inspect(reversed(rows)))
        self.assertEqual(result["unrepresented_expected_ordinal_ranges"], [[10,18]])
        self.assertEqual(result["unrepresented_expected_ordinal_reason_runs"], [
            dict(first_native_index=lo, end_native_index_exclusive=hi, reason=label)
            for lo,hi,label in ((10,12,"NO_MAPPED_CLAIM"),(12,14,"CONTESTED_ORDINAL"),
                                (14,16,"WRONG_LINEAGE"),(16,18,"DUPLICATE_LOCAL_POINT"))])
        absent = inspect([])
        self.assertEqual(absent["unrepresented_expected_ordinal_reason_runs"], [
            dict(first_native_index=10, end_native_index_exclusive=18, reason="NO_MAPPED_CLAIM")])

    def test_coverage_preserves_distinct_spaces_and_does_not_expand_large_capacity(self):
        roster, common, _ = self.capacity_fixture(9_999_999_997, 9_999_999_997)
        mapping = json.loads(common)
        mapping["axes"][0]["ordinal_space_id"] = "other"
        mapping = json.dumps(mapping).encode()
        capacity = json.dumps({
            "native_axis_map_sha256": pin(mapping), "unit": "NATIVE_POINT_ORDINAL",
            "spaces": [{"ordinal_space_id": name, "first_native_index": 0,
                        "end_native_index_exclusive": 10_000_000_000}
                       for name in ("same", "other")],
        }).encode()
        rows = (HEADER.rstrip()+",native_point_index\nA,0,RAW,0,9999999997\n").encode()
        result = audit(rows, pin(rows), roster, pin(roster),
                       native_axis_map=mapping, expected_native_axis_map_sha256=pin(mapping),
                       native_axis_capacity=capacity,
                       expected_native_axis_capacity_sha256=pin(capacity))
        self.assertEqual(result["status"],"HOLD")
        other,same = result["declared_ordinal_space_coverage"]
        self.assertEqual((other["ordinal_space_id"],other["uniquely_represented_expected_ordinal_count"],
                          same["ordinal_space_id"],same["uniquely_represented_expected_ordinal_count"]),
                         ("other",1,"same",0))
        self.assertEqual(same["unrepresented_expected_ordinal_ranges"],[[9_999_999_997,9_999_999_999]])
        self.assertEqual(same["unrepresented_expected_ordinal_reasons"]["NO_MAPPED_CLAIM"], {
            "count": 2, "first_witness": {
                "native_point_index": 9_999_999_997,
                "expected_claim": ["B", 0, "AVERAGED", 0],
                "observed_claimant_count": 0,
                "first_observed_claimants": [],
            },
        })
        for item in (other,same):
            self.assertEqual(item["declared_capacity_span"],10_000_000_000)
            self.assertIsNone(item["available_in_declared_capacity_after_pinned_holes"])
            self.assertIsNone(item["available_outside_frozen_plan_after_pinned_holes"])
        self.assertNotIn("declared_ordinal_space_coverage", check(rows,roster))
