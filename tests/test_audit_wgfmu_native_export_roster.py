import csv
from hashlib import sha256
from itertools import product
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
