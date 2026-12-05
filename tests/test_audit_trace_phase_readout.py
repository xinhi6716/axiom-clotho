from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_trace_phase_readout import audit


def trace(v, i):
    return ("time_s,voltage_v,current_a\n" +
            "".join(f"{t},{x},{y}\n" for t, (x,y) in enumerate(zip(v,i,strict=True)))).encode()


def plan(raw, voltage="1", gap="1", direction="INCREASING"):
    return {"trace_sha256": sha256(raw).hexdigest(), "factors": [2],
            "branches": [{"id": "b", "start": 0, "end": 4, "direction": direction}],
            "targets": [{"id": "T", "branch": "b", "voltage_V": voltage,
                         "max_bracket_V": gap}]}


class BranchReadout(unittest.TestCase):
    def test_exact_hit_vs_missing_support_after_thinning(self):
        raw = trace([0, 1, 2, 3, 4], [0, 3, 4, 6, 8])
        result = audit(raw, plan(raw))["targets"][0]
        self.assertEqual(result["full"]["status"], "EXACT_RETAINED_SAMPLE")
        self.assertEqual(result["full"]["bracket_indices"], [1, 1])
        a,b = result["phase_results"]
        self.assertEqual((a["status"],a["bracket_indices"],a["bracket_width_V"],a["current_A"]),
                         ("HOLD_BRACKET_TOO_WIDE",[0,2],"2",None))
        self.assertEqual((b["status"],b["current_A"]), ("EXACT_RETAINED_SAMPLE","3"))

    def test_decreasing_branch_uses_same_acquisition_index_order(self):
        raw = trace([4, 3, 2, 1, 0], [8, 9, 4, 2, 0])
        r = audit(raw, plan(raw, "5/2", "2", "DECREASING"))["targets"][0]
        self.assertEqual(r["full"]["current_A"], "13/2")
        self.assertEqual(r["phase_results"][0]["current_A"], "5")
        self.assertEqual(r["phase_results"][0]["bracket_indices"], [0, 2])
        self.assertEqual(r["phase_results"][1]["current_A"], "29/4")

    def test_reversal_or_repeated_voltage_is_never_sorted_or_hidden(self):
        for voltages in ([0, 2, 1, 3, 4], [0, 1, 1, 3, 4]):
            raw = trace(voltages, [0, 3, 4, 6, 8])
            r = audit(raw, plan(raw))["targets"][0]
            self.assertEqual(r["full"]["status"], "HOLD_NONMONOTONE")
            self.assertTrue(all(x["status"]=="HOLD_NONMONOTONE" for x in r["phase_results"]))

    def test_endpoints_forced_once_on_separately_declared_branches(self):
        raw = trace([0, 1, 2, 1, 0], [1, 2, 3, 9, 8])
        p = plan(raw)
        p["branches"] = [{"id":"b","start":0,"end":2,"direction":"INCREASING"},
                         {"id":"r","start":2,"end":4,"direction":"DECREASING"}]
        p["targets"] = [{"id":k,"branch":k,"voltage_V":"2","max_bracket_V":0} for k in ("b","r")]
        for r in audit(raw,p)["targets"]:
            self.assertTrue(all(t["current_A"]=="3" and t["bracket_indices"]==[2,2]
                                for t in r["phase_results"]))

    def test_global_stride_preserves_phase_across_shared_reversal(self):
        raw = trace([0, 1, 2, 3, 2, 1, 0], [0, 1, 2, 10, 4, 5, 6])
        p = plan(raw)
        p["branches"] = [{"id": "b", "start": 1, "end": 3, "direction": "INCREASING"},
                         {"id": "r", "start": 3, "end": 6, "direction": "DECREASING"}]
        p["targets"] = [{"id": name, "branch": name, "voltage_V": "3", "max_bracket_V": 3}
                        for name in ("b", "r")]
        legacy = audit(raw, p)
        self.assertEqual(legacy["phase_mode"], "BRANCH_ANCHORED")
        self.assertTrue(all(x["phase_results"][0]["bracket_indices"] == [3, 3]
                            for x in legacy["targets"]))

        p["phase_mode"] = "RECORD_GLOBAL_STRIDE"
        result = audit(raw, p)
        self.assertEqual(result["phase_mode"], p["phase_mode"])
        for target, n_even in zip(result["targets"], (1, 2), strict=True):
            self.assertEqual(target["full"]["bracket_indices"], [3, 3])
            even, odd = target["phase_results"]
            self.assertEqual((even["retained"], even["status"], even["current_A"]),
                             (n_even, "HOLD_UNBRACKETED", None))
            self.assertEqual((odd["status"], odd["bracket_indices"], odd["current_A"]),
                             ("EXACT_RETAINED_SAMPLE", [3, 3], "10"))

    def test_global_empty_phase_and_single_sample_do_not_invent_a_bracket(self):
        raw = trace([0, 1, 2, 3, 4], [0, 10, 20, 30, 40])
        p = plan(raw, "3/2")
        p.update(phase_mode="RECORD_GLOBAL_STRIDE", factors=[4])
        p["branches"][0].update(start=1, end=2)
        target = audit(raw, p)["targets"][0]
        self.assertEqual(target["full"]["current_A"], "15")
        self.assertEqual([r["retained"] for r in target["phase_results"]], [0, 1, 1, 0])
        self.assertTrue(all(r["status"] == "HOLD_UNBRACKETED" and r["bracket_indices"] is None
                            for r in target["phase_results"]))
        for invalid in (None, True, "STRIDE", []):
            with self.subTest(mode=invalid), self.assertRaisesRegex(ValueError, "phase mode"):
                audit(raw, {**p, "phase_mode": invalid})

    def test_outside_no_extrapolation_bad_hash_and_roster(self):
        raw = trace([0,1,2,3,4],[0,1,2,3,4])
        p = plan(raw,"5","10")
        self.assertEqual(audit(raw,p)["targets"][0]["full"]["status"],"HOLD_UNBRACKETED")
        bad=deepcopy(p);bad["branches"][0]["end"]=True
        for x in (bad, {**p,"targets":p["targets"]*2},{**p,"trace_sha256":"0"*64}):
            with self.assertRaises(ValueError):
                audit(raw,x)

    def test_cli_pins_input_bytes(self):
        raw = trace([0,1,2,3,4],[0,1,2,3,4])
        p = plan(raw)
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"t.csv",Path(d)/"p.json"
            data=json.dumps(p).encode();a.write_bytes(raw);b.write_bytes(data)
            cmd=[sys.executable,"-m","tools.audit_trace_phase_readout",str(a),str(b),
                 "--expected-trace-sha256",sha256(raw).hexdigest(),
                 "--expected-plan-sha256",sha256(data).hexdigest()]
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,0)
            b.write_bytes(data+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)


if __name__ == "__main__":
    unittest.main()
