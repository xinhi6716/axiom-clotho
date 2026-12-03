from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import unittest

from tools.audit_paired_current_disagreement_episodes import audit
from tools.audit_paired_current_dwell import BASIS


def receipt(a, b, cap_a=2, cap_b=2, threshold=1):
    return {"time_basis": BASIS, "window_s": [0, 2], "threshold_a": threshold,
            "arm_a": {"samples": a, "max_adjacent_gap_s": cap_a},
            "arm_b": {"samples": b, "max_adjacent_gap_s": cap_b}}


def witness(start, end, inc_start, inc_end):
    return {"start_s": str(start), "end_s": str(end),
            "start_included": inc_start, "end_included": inc_end}


class PairedCurrentEpisodesTest(unittest.TestCase):
    def test_equality_singleton_separates_earliest_tie(self):
        r = receipt([[0,2],[1,1],[2,2]], [[0,0],[2,0]])
        actual = audit(r)["complete_window_episodes"]
        self.assertEqual(actual, {"episode_count": 2,
                                  "cumulative_disagreement_s": "2",
                                  "longest_disagreement_s": "1",
                                  "earliest_longest_episode": witness(0,1,True,False)})

    def test_isolated_point_and_no_disagreement(self):
        a = [[0,2],[2,2]]
        actual = audit(receipt(a, [[0,-2],[1,-1],[2,-2]]))["complete_window_episodes"]
        self.assertEqual(actual["episode_count"], 1)
        self.assertEqual(actual["longest_disagreement_s"], "0")
        self.assertEqual(actual["earliest_longest_episode"], witness(1,1,True,True))
        self.assertIsNone(audit(receipt(a,a))["complete_window_episodes"]["earliest_longest_episode"])

    def test_asynchronous_exact_grid_oracle(self):
        grid = [F(i,4) for i in range(9)]
        for a,b,c,d,e in product((-2,0,2), repeat=5):
            def state(t):
                va = a+(b-a)*t if t <= 1 else b+(c-b)*(t-1)
                vb = d+(e-d)*t/2
                return (abs(va)>1) != (abs(vb)>1)
            # All roots for these integer fixtures lie on the quarter-second grid.
            flags = [state((x+y)/2) for x,y in zip(grid,grid[1:])]
            point_flags = list(map(state,grid))
            seq = [v for p,f in zip(point_flags, flags) for v in (p,f)] + point_flags[-1:]
            groups = []
            for i, good in enumerate(seq):
                if good:
                    if i and seq[i-1]:
                        groups[-1][1] = i
                    else:
                        groups.append([i,i])
            if groups:
                x,y = max(groups,key=lambda q: (q[1]+1)//2-q[0]//2)
                l,r = x//2,(y+1)//2
                w = witness(grid[l],grid[r],x%2==0,y%2==0)
                longest = str(grid[r]-grid[l])
            else:
                w,longest = None,"0"
            r = receipt([[0,a],[1,b],[2,c]],[[0,d],[2,e]])
            v = audit(r)["complete_window_episodes"]
            self.assertEqual(v, {"episode_count":len(groups),
                                 "cumulative_disagreement_s":str(F(sum(flags),4)),
                                 "longest_disagreement_s":longest,
                                 "earliest_longest_episode":w})

    def test_incomplete_and_cli(self):
        r = receipt([[0,2],[2,2]],[[0,0],[2,0]], cap_b=1)
        actual = audit(r)
        self.assertFalse(actual["complete_window"])
        self.assertEqual(actual["arm_b_coverage_s"]["over_gap"], "2")
        self.assertIsNone(actual["complete_window_episodes"])
        path = Path(__file__).resolve().parents[1] / "tools" / "audit_paired_current_disagreement_episodes.py"
        for payload, status in [(r,1),(receipt([[0,2],[2,2]],[[0,0],[2,0]]),0),({},2)]:
            run = subprocess.run([sys.executable, str(path)], input=json.dumps(payload),
                                 text=True, capture_output=True)
            self.assertEqual(run.returncode,status, run.stderr)
