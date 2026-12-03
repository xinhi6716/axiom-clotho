from collections import Counter
from fractions import Fraction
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

    def test_exact_subwindow_clipping_preserves_source_outcome_and_is_disjoint_additive(self):
        p=payload([("write",0,3),("write",1,2),("read",2,4),("transfer",4,5)])
        selected=audit(p,window=("1.5","3.5"))
        self.assertEqual(selected["analysis_window_s"],["3/2","7/2"])
        self.assertEqual(selected["source_attempt_window_s"],["0","5"])
        self.assertEqual(selected["terminal_outcome"],"timeout")
        self.assertEqual(selected["terminal_outcome_scope"],"SOURCE_ATTEMPT_NOT_SUBWINDOW")
        self.assertEqual(selected["record_count_by_phase"],{"write":2,"read":1})
        self.assertEqual(selected["wall_union_by_phase_s"],{"write":"3/2","read":"3/2"})
        self.assertEqual(selected["raw_sum_of_phase_record_durations_s"],"7/2")
        self.assertEqual(selected["multiple_phase_records_s"],"3/2")
        self.assertEqual(selected["multiple_phase_kinds_s"],"1")
        pieces=[audit(p,window=w) for w in [("0","1.5"),("1.5","3.5"),("3.5","5")]]
        for k in ("raw_sum_of_phase_record_durations_s","unclassified_s",
                  "multiple_phase_records_s","multiple_phase_kinds_s","any_recorded_phase_s"):
            self.assertEqual(sum(Fraction(x[k]) for x in pieces),Fraction(audit(p)[k]))

    def test_subwindow_does_not_hide_invalid_rows_or_count_endpoint_contacts(self):
        p=payload([("write",0,1),("read",2,5)])
        out=audit(p,window=("1","2"))
        self.assertEqual(out["record_count_by_phase"],{})
        self.assertEqual(out["unclassified_s"],"1")
        for w in [("2","1"),("1","1"),("-1","0"),("4","6"),("1",2),"12",["2"]]:
            with self.assertRaises(ValueError):
                audit(p,window=w)
        for bad in [payload([("read",4,6)]),payload([("unrecognized",3,4)])]:
            with self.assertRaises(ValueError):
                audit(bad,window=("0","1"))

    def test_cli_json_round_trip(self):
        cmd=[sys.executable,"-m","tools.audit_attempt_phase_attribution","/dev/stdin"]
        p=subprocess.run(cmd,input=json.dumps(payload([("initialization",0,1),("verify",1,2)])),
                         capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(json.loads(p.stdout)["multiple_phase_kinds_s"],"0")
        interval=subprocess.run(cmd+["--window","1.25","2.5"],
                                input=json.dumps(payload([("verify",1,2)])),
                                capture_output=True,text=True)
        self.assertEqual(interval.returncode,0,interval.stderr)
        self.assertEqual(json.loads(interval.stdout)["unclassified_s"],"1/2")
