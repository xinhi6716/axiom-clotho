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

    def test_time_anomalies_are_preserved_and_never_used_for_coverage(self):
        anomalous = (b"time_s,voltage_v,current_a\n0,0,0\n0,.1,0\n1,.2,.1\n"
                     b"0,.3,.2\n0,.4,.3\n2,.5,.3\n")
        r = audit([item("a", anomalous), item("ok", TRACE)], F(10), F(1),
                  required_window=(F(0), F("1.6e-7")), report_time_anomalies=True)
        self.assertEqual(r["hold_reasons"], {"RECORDED_TIMESTAMP_TIES":["a"],
                                             "RECORDED_TIMESTAMP_REVERSALS":["a"]})
        bad = r["traces"]["a"]
        self.assertEqual((bad["rows"], bad["gap_count"], bad["equal_time_transitions"],
                          bad["backward_time_transitions"]), (6,5,2,1))
        for name in ("gap_min_s", "gap_max_s", "gap_limit_met", "uniform_stored_gap",
                     "required_window_covered", "largest_gap_divided_by_nominal_resolution"):
            self.assertIsNone(bad[name])
        self.assertTrue(r["traces"]["ok"]["required_window_covered"])
        self.assertEqual(bad["byte_sha256"], item("a",anomalous)[1])
        with self.assertRaisesRegex(ValueError, "non-increasing"):
            audit([item("a",anomalous)], F(2))

    def test_ties_only_cli_holds_and_ties_not_repaired(self):
        tied = TRACE.replace(b"1.6e-7", b"8e-8")
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "trace.csv"
            p.write_bytes(tied)
            cmd = [sys.executable,"tools/audit_recorded_trace_cadence.py","--trace","x",
                   str(p),item("x",tied)[1],"--max-recorded-gap-s",".001",
                   "--require-pass","--report-time-anomalies"]
            run = subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(run.returncode,1)
            out = json.loads(run.stdout)
            self.assertEqual(out["hold_reasons"],{"RECORDED_TIMESTAMP_TIES":["x"]})
            self.assertEqual(out["traces"]["x"]["rows"],3)
            noflag = subprocess.run(cmd[:-1],capture_output=True,text=True)
            self.assertEqual(noflag.returncode,2)
            self.assertFalse(noflag.stdout)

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

    def test_gate_exits_after_reporting_all_holds_and_preserves_input_errors(self):
        with tempfile.TemporaryDirectory() as unt:
            directory = Path(unt)
            prefix = [sys.executable, "tools/audit_recorded_trace_cadence.py", "--require-pass"]
            shifted = b"time_s,voltage_v,current_a\n2,0,0\n2.00000008,.2,.1\n2.00000016,.2,.2\n"
            def trace(name, data):
                path = directory / (name + ".csv")
                path.write_bytes(data)
                return ["--trace", name, str(path), item(name, data)[1]]

            base = prefix + trace("a", TRACE) + ["--max-recorded-gap-s", "8e-8",
                                                 "--required-time-window-s", "0", "1.6e-7"]
            good = subprocess.run(base, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(good.stdout)["hold_reasons"], {})
            all_holds = base + trace("b", ALIAS) + trace("shift", shifted) + [
                "--max-recorded-gap-s", "7.9e-8"]
            held = subprocess.run(all_holds, capture_output=True, text=True)
            self.assertEqual(held.returncode, 1)
            self.assertEqual(json.loads(held.stdout)["hold_reasons"], {
                "EXACT_CANONICAL_ALIAS": [["a", "b"]],
                "TIME_ORIGIN_ALIAS": [["a", "b", "shift"]],
                "RECORDED_GAP_EXCEEDS_LIMIT": ["a", "b", "shift"],
                "REQUIRED_WINDOW_NOT_COVERED": ["shift"],
            })
            for bad_trace in (trace("x", TRACE)[:-1] + ["0" * 64],
                              trace("reset", TRACE.replace(b"1.6e-7", b"0"))):
                bad = subprocess.run(base + bad_trace, capture_output=True, text=True)
                self.assertEqual(bad.returncode, 2)
                self.assertEqual(bad.stdout, "")
