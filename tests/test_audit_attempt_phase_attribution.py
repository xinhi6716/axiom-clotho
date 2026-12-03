from collections import Counter
from itertools import combinations_with_replacement, product
import json
import subprocess
import sys
import unittest

from tools.audit_attempt_phase_attribution import audit


def payload(records):
    return {"clock":"DECLARED_COMMON_MONOTONIC_SECONDS","attempt_window_s":["0","5"],
            "terminal_outcome":"timeout",
            "phase_records":[[str(i),kind,str(low),str(high)]
                             for i,(kind,low,high) in enumerate(records)]}


class TestAttemptPhaseAttribution(unittest.TestCase):
    def test_concurrency_and_unclassified_are_not_summed_as_wall_time(self):
        r=audit(payload([("write",0,3),("write",1,2),("read",2,4)]))
        self.assertEqual((r["any_recorded_phase_s"],r["unclassified_s"],
                          r["multiple_phase_kinds_s"],r["multiple_phase_records_s"]),("4","1","1","2"))
        self.assertEqual(r["wall_union_by_phase_s"],{"read":"2","write":"3"})
        self.assertEqual(r["raw_sum_of_phase_record_durations_s"],"6")
        self.assertEqual(r["terminal_outcome"],"timeout")

    def test_partition_against_exact_integer_cell_enumeration(self):
        intervals=[(lo,hi) for lo in range(4) for hi in range(lo+1,5)]
        for pair in combinations_with_replacement(intervals,2):
            for labels in product(("write","read","settle"),repeat=2):
                rows=[(k,*ends) for k,ends in zip(labels,pair)]
                out=audit(payload(rows))
                expected=Counter(tuple(sorted({k for k,a,b in rows if a<=x<b})) for x in range(5))
                actual={p["active_phases"]:int(p["elapsed_s"]) for p in out["exclusive_wall_partitions"]}
                self.assertEqual(actual,expected)

    def test_no_events_and_malformed(self):
        e=audit(payload([]))
        self.assertEqual(e["unclassified_s"],"5")
        self.assertEqual(e["any_recorded_phase_s"],"0")
        for rows in ([("reset",0,0)],[("reset",-1,2)],[("reset",1,6)],[("elapsed",0,1)]):
            with self.assertRaises(ValueError):
                audit(payload(rows))
        p=payload([("write",0,1),("verify",2,3)])
        p["phase_records"][1][0]="0"
        with self.assertRaises(ValueError):
            audit(p)

    def test_cli_json_round_trip(self):
        cmd=[sys.executable,"-m","tools.audit_attempt_phase_attribution","/dev/stdin"]
        p=subprocess.run(cmd,input=json.dumps(payload([("initialization",0,1),("verify",1,2)])),
                         capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(json.loads(p.stdout)["multiple_phase_kinds_s"],"0")
