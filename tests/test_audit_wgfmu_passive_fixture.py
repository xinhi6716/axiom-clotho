from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools import audit_wgfmu_passive_fixture as fixture


ROOT = Path(__file__).resolve().parents[1]


def raw(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()


def pin(x):
    return sha256(x).hexdigest()


def receipt():
    p = {"target_v":["0.18","0.22"],"max_adjacent_gap_s":"0.000020",
         "time_role":"START","return_to_dut_sign":-1,"absolute_allowance_a":"0.00000005",
         "loads":[{"load_id":"A","resistance_ohm":["100000","100000"]},
                  {"load_id":"B","resistance_ohm":["200000","200000"]}],"runs":[]}
    r = {"runs":[]}
    for i in range(4):
        name=f"R{i}"
        p["runs"].append({"run_id":name,"load_id":"A" if i<2 else "B","event_ids":["read"],
                          "common_offset_s":["-0.000001","0.000001"]})
        r["runs"].append({"run_id":name,"source_trace_sha256":pin(name.encode()),
                          "samples":[{"t_s":"0.000020","dut_voltage_v":["1/5","1/5"]},
                                     {"t_s":"0.000040","dut_voltage_v":["1/5","1/5"]},
                                     {"t_s":"0.000042","dut_voltage_v":["0","0"]}],
                          "events":[{"event_id":"read","time_s":"0.000035","aperture_s":"0.000004",
                                     "return_current_a":["-0.000002"]*2 if i<2 else ["-0.000001"]*2}]})
    return p,r


def run(plan, rec):
    a,b=raw(plan),raw(rec)
    return fixture.audit(a,pin(a),b,pin(b))


class TestFixture(unittest.TestCase):
    def test_same_measured_voltage_two_loads_and_four_repeats(self):
        p,r=receipt()
        out=run(p,r)
        self.assertEqual(out["status"],"PASS")
        first=out["runs"][0]["events"][0]
        self.assertEqual(first["dut_voltage_v"],["1/5","1/5"])
        self.assertEqual(first["residual_a"],["0","0"])
        self.assertEqual(first["aperture_envelope_s"],["17/500000","1/25000"])

    def test_time_stamp_semantics_and_full_window_boundary(self):
        p,r=receipt()
        r["runs"][0]["events"][0]["time_s"]="0.000037"
        # Leave the measured plateau exactly at 40 us.
        r["runs"][0]["samples"].pop()
        out=run(p,r)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["runs"][0]["window_statuses"],["CONTINGENT"])
        p["time_role"]="CENTER"
        self.assertEqual(run(p,r)["status"],"PASS")

    def test_uses_attained_envelope_not_command_voltage(self):
        p,r=receipt()
        for row in r["runs"][0]["samples"][:2]:
            row["dut_voltage_v"]=["0.18","0.18"]
        out=run(p,r)
        self.assertEqual(out["status"],"FAIL")
        self.assertEqual(out["runs"][0]["events"][0]["residual_a"],
                         ["-1/5000000","-1/5000000"])
        for row in r["runs"][0]["samples"][:2]:
            row["dut_voltage_v"]=["0.18","0.2"]
        self.assertEqual(run(p,r)["status"],"HOLD")

    def test_source_and_complete_run_roster(self):
        p,r=receipt()
        a,b=raw(p),raw(r)
        with self.assertRaises(ValueError):
            fixture.audit(a,pin(a),b+b" ",pin(b))
        with self.assertRaises(ValueError):
            fixture.audit(a+b" ",pin(a),b,pin(b))
        old=r["runs"][0]["source_trace_sha256"]
        r["runs"][0]["source_trace_sha256"]=r["runs"][1]["source_trace_sha256"]
        with self.assertRaises(ValueError):
            run(p,r)
        r["runs"][0]["source_trace_sha256"]=old
        r["runs"].pop()
        with self.assertRaises(ValueError):
            run(p,r)

    def test_gap_cannot_be_filled_and_event_must_have_been_preregistered(self):
        p,r=receipt()
        p["max_adjacent_gap_s"]="0.000010"
        self.assertEqual(run(p,r)["status"],"HOLD")
        r["runs"][0]["events"][0]["event_id"]="not-planned"
        with self.assertRaises(ValueError):
            run(p,r)

    def test_cli_no_unsealed_gate(self):
        p,r=receipt()
        a,b=raw(p),raw(r)
        with TemporaryDirectory() as d:
            x,y=Path(d)/"p",Path(d)/"r"
            x.write_bytes(a)
            y.write_bytes(b)
            cmd=[sys.executable,str(ROOT/"tools/audit_wgfmu_passive_fixture.py"),str(x),str(y),
                 "--expected-plan-sha256",pin(a),"--expected-receipt-sha256",pin(b)]
            ok=subprocess.run(cmd,check=False,capture_output=True,text=True)
            self.assertEqual(ok.returncode,0,ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["status"],"PASS")
            x.write_bytes(a+b" ")
            held=subprocess.run(cmd,check=False,capture_output=True,text=True)
            self.assertEqual(held.returncode,2)
            self.assertEqual(json.loads(held.stdout)["status"],"HOLD")
