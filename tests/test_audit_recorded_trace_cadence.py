import hashlib
import json
from pathlib import Path
from fractions import Fraction as F
import subprocess
import sys
import tempfile
import unittest

from tools.audit_recorded_trace_cadence import audit, summarize

TRACE = b"time_s,voltage_v,current_a\n0,0,0\n8e-8,.2,.1\n1.6e-7,.2,.2\n"
ALIAS = b"t (s),V (V),I (A)\r\n-0,0.0,0e0\r\n.000000080,0.20,0.10\r\n.00000016,.2000000,.200\r\n"


def item(name, data):
    return (name, hashlib.sha256(data).hexdigest(), data)


class RecordedCadenceTest(unittest.TestCase):
    def test_actual_recorded_eight_times_nominal(self):
        result = audit([item("a", TRACE)], F("80e-9"), F("10e-9"))
        self.assertEqual(result["status"],"RECORDED_CADENCE_OK")
        self.assertEqual(result["traces"]["a"]["largest_gap_divided_by_nominal_resolution"],"8")
        self.assertEqual(result["traces"]["a"]["gap_count"],2)

    def test_renditions_same_exact_numeric_trace_hold(self):
        a,b=item("b",TRACE),item("a",ALIAS)
        self.assertNotEqual(a[1],b[1])
        result=audit([a,b],F("80e-9"))
        self.assertEqual(result["alias_groups"],[["a","b"]])
        self.assertEqual(result["status"],"HOLD")
        self.assertEqual(result["distinct_canonical_traces"],1)

    def test_rezero_alias_not_mistaken_for_a_distinct_trace(self):
        shifted = b"time_s,voltage_v,current_a\n2,0,0\n2.00000008,.2,.1\n2.00000016,.2,.2\n"
        result = audit([item("shifted", shifted), item("a", TRACE), item("b", ALIAS)], F("80e-9"))
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["alias_groups"], [["a", "b"]])
        self.assertEqual(result["time_origin_alias_groups"], [["a", "b", "shifted"]])
        self.assertEqual(result["distinct_canonical_traces"], 2)
        changed = (shifted.replace(b"2.00000008", b"2.00000007"),
                   shifted.replace(b",.1\n", b",.3\n"),
                   shifted.replace(b"08,.2", b"08,.3"))
        for raw in changed:
            with self.subTest(raw=raw):
                out = audit([item("a", TRACE), item("shifted", raw)], F("1e-6"))
                self.assertEqual(out["status"], "RECORDED_CADENCE_OK")
                self.assertEqual(out["time_origin_alias_groups"], [])

    def test_changing_current_does_not_alias(self):
        result=audit([item("a",TRACE),item("b",TRACE.replace(b",.1\n",b",.3\n"))],F("80e-9"))
        self.assertEqual(result["distinct_canonical_traces"],2)
        self.assertEqual(result["alias_groups"],[])

    def test_oversized_gap_and_nonuniform(self):
        changed=TRACE.replace(b"1.6e-7",b"1.7e-7")
        result=audit([item("a",changed)],F("80e-9"))
        self.assertEqual(result["status"],"HOLD")
        self.assertFalse(result["traces"]["a"]["uniform_stored_gap"])

    def test_fast_cropped_segment_does_not_cover_requested_window(self):
        span = F("1.6e-7")
        for start, end, passes in ((F(0), span, True), (F("1e-9"), span, True),
                                   (F("-1e-9"), span, False), (F(0), span + F("1e-9"), False)):
            with self.subTest(start=start, end=end):
                result = audit([item("crop", TRACE)], F("80e-9"), required_window=(start, end))
                self.assertEqual(result["status"] == "RECORDED_CADENCE_OK", passes)
                per = result["traces"]["crop"]
                self.assertTrue(per["gap_limit_met"])
                self.assertEqual(per["required_window_covered"], passes)
                self.assertEqual(F(per["last_recorded_s"]), span)
        for bounds in ((span, span), (span, F(0))):
            with self.assertRaisesRegex(ValueError, "start must precede"):
                audit([item("crop", TRACE)], span, required_window=bounds)

    def test_fail_closed(self):
        for raw in (TRACE.replace(b"time_s",b"time_ms"),
                    TRACE.replace(b"1.6e-7",b"8e-8"),
                    TRACE.replace(b"1.6e-7",b"0"),
                    TRACE.replace(b",.1",b",NaN"),
                    TRACE.splitlines()[0]+b"\n1,1,1\n"):
            with self.subTest(raw=raw),self.assertRaises(ValueError):
                summarize(raw)
        with self.assertRaisesRegex(ValueError,"SHA"):
            audit([("a","0"*64,TRACE)],F(1))
        with self.assertRaisesRegex(ValueError,"repeated"):
            audit([item("a",TRACE)]*2,F(1))
        with self.assertRaisesRegex(ValueError,"positive"):
            audit([item("a",TRACE)],F(1),F(0))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as unt:
            path=Path(unt)/"t.csv"
            path.write_bytes(TRACE)
            args=[sys.executable,"tools/audit_recorded_trace_cadence.py","--trace","a",str(path),
                  item("a",TRACE)[1],"--max-recorded-gap-s","0.000000079"]
            result=subprocess.run(args,check=True,capture_output=True,text=True)
            self.assertEqual(json.loads(result.stdout)["status"],"HOLD")
            good_args = args[:-1] + ["8e-8", "--required-time-window-s", "0", "1.7e-7"]
            r = subprocess.run(good_args, check=True, capture_output=True, text=True)
            self.assertFalse(json.loads(r.stdout)["traces"]["a"]["required_window_covered"])
            path.write_bytes(ALIAS)
            result=subprocess.run(args,capture_output=True,text=True)
            self.assertEqual(result.returncode,2)
            self.assertFalse(result.stdout)
