from collections import deque
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from test_audit_trace_provenance_scenarios import fixture, item, pin
from tools.audit_trace_scenario_training_quarantine import audit, quarantine


def clean(training, held, groups, removed):
    edges = [(a,b) for members in groups.values() for a,b in combinations(sorted(set(members)-removed),2)]
    seen = set(held)
    q = deque(held)
    while q:
        t=q.popleft()
        for a,b in edges:
            u=b if t==a else a if t==b else None
            if u is not None and u not in seen:
                seen.add(u)
                q.append(u)
    return not ((set(training)-removed)&seen)


class ScenarioQuarantineTest(unittest.TestCase):
    def test_only_last_training_bridges_mandatory_across_worlds(self):
        w={"one":{("root","a"):["T1","T2"],("device","b"):["T2","B"],
                  ("digest","c"):["B","H"]},
           "two":{("root","x"):["T3","H"]}}
        d,f=quarantine(["T1","T2","T3"],["H"],w)
        self.assertEqual(d,{"T1":[],"T2":["one"],"T3":["two"]})
        self.assertEqual({r["trace_id"] for r in f["one"]},{"T2","B","H"})
        self.assertTrue(clean(["T1","T2","T3"],["H"],w["one"],{"T2","T3"}))

    def test_exhaustive_candidate_subsets_against_random_worlds(self):
        rnd=random.Random(4404)
        training=list("ABCD")
        held=list("Z")
        nodes=training+list("XY")+held
        for _ in range(1150):
            worlds={str(s):{("root",str(g)):[t for t in nodes if rnd.randrange(4)==0]
                           for g in range(rnd.randrange(1,9))} for s in range(rnd.randrange(1,5))}
            opts=[set(combo) for n in range(len(training)+1) for combo in combinations(training,n)
                  if all(clean(training,held,groups,set(combo)) for groups in worlds.values())]
            mandatory,forests=quarantine(training,held,worlds)
            removed={t for t,w in mandatory.items() if w}
            self.assertEqual([p for p in opts if len(p)==min(map(len,opts))],[removed])
            for sid,rows in forests.items():
                by_id={row["trace_id"]:row for row in rows}
                for start in [t for t,w in mandatory.items() if sid in w]:
                    t=start
                    while by_id[t]["next_trace_id"] is not None:
                        row=by_id[t]; nxt=row["next_trace_id"]; e=row["evidence"]
                        members=worlds[sid][tuple([e["kind"]]+e["key_parts"])]
                        self.assertTrue(t in members and nxt in members)
                        self.assertNotIn(nxt,training)
                        self.assertEqual(by_id[nxt]["distance_to_held"]+1,row["distance_to_held"])
                        t=nxt
                    self.assertIn(t,held)

    def test_cli_pins_and_preserves_original_exposure(self):
        split,policy=fixture()
        raw=json.dumps(policy).encode()
        self.assertEqual(audit(split,pin(split),raw,pin(raw),"train","test")["mandatory_training_trace_ids"],[])
        p=policy["0"]
        p["devices"]=item(p["devices"]["csv"].replace("test,C,ns,c","test,C,ns,a"))
        raw=json.dumps(policy).encode()
        got=audit(split,pin(split),raw,pin(raw),"train","test")
        self.assertTrue(got["original_any_coherent_scenario_reaches_held"])
        self.assertEqual(got["mandatory_training_trace_ids"],["A"])
        with tempfile.TemporaryDirectory() as d:
            s,p=[Path(d)/n for n in ("split","policy")]
            s.write_bytes(split);p.write_bytes(raw)
            cli=Path(__file__).resolve().parents[1]/"tools/audit_trace_scenario_training_quarantine.py"
            cmd=[sys.executable,str(cli),"--splits",str(s),"--splits-sha256",pin(split),
                 "--scenarios",str(p),"--training-split","train","--held-split","test","--scenarios-sha256"]
            r=subprocess.run(cmd+[pin(raw)],capture_output=True)
            self.assertEqual(r.returncode,1,r.stderr)
            self.assertEqual(json.loads(r.stdout),got)
            self.assertEqual(subprocess.run(cmd+["0"*64],capture_output=True).returncode,2)
