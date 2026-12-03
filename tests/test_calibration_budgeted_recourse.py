import hashlib
import io
import itertools
import json
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from tools.audit_calibration_budgeted_recourse import audit, main


def freeze(doc):
    raw = json.dumps(doc, sort_keys=True).encode()
    return raw, hashlib.sha256(raw).hexdigest()


def run(policy, recourse):
    return audit(*freeze(policy), *freeze(recourse))


def fixture():
    p = {
        "sources":["x", "y"], "targets":{"X":["x"],"Y":["y"]},
        "scenarios":{"east":[],"west":[]},
        "actions":{
            "shared":{"cost":2,"restores":{"east":["x"],"west":["x"]}},
            "east":{"cost":1,"restores":{"east":["y"],"west":[]}},
            "west":{"cost":1,"restores":{"east":[],"west":["y"]}},
        }}
    r = {"observation_classes":{"E":["east"],"W":["west"]},
         "upfront_actions":["shared"],"recourse_actions":["east","west"],
         "upfront_budget":2,"recourse_budget":1}
    return p, r


def powerset(items):
    for n in range(len(items)+1):
        yield from itertools.combinations(sorted(items), n)


def oracle(p, r):
    def cost(items):
        return sum(p["actions"][a]["cost"] for a in items)
    def feasible(ids, members):
        for sc in members:
            live = set(p["scenarios"][sc])
            for action in ids:
                live.update(p["actions"][action]["restores"][sc])
            if not all(live.intersection(support) for support in p["targets"].values()):
                return False
        return True
    candidates = []
    for up in powerset(r["upfront_actions"]):
        if cost(up) > r["upfront_budget"]:
            continue
        per_class = []
        for label, members in sorted(r["observation_classes"].items()):
            choices = [(cost(post),len(post),post)
                       for post in powerset(r["recourse_actions"])
                       if cost(post) <= r["recourse_budget"] and feasible(up+post,members)]
            if not choices:
                break
            y_cost, _, y = min(choices)
            per_class.append((label,y_cost,y))
        if len(per_class) == len(r["observation_classes"]):
            candidates.append((cost(up)+max(c for _,c,_ in per_class),cost(up),len(up),up,per_class))
    return min(candidates, default=None)


class BudgetedRecourseTest(unittest.TestCase):
    def test_partial_observation_must_choose_one_action_set(self):
        p,r = fixture()
        got = run(p,r)
        self.assertEqual(got["minimum_worst_total_cost"],3)
        self.assertEqual(got["unbounded_fixed_cost"],4)
        self.assertEqual(got["upfront_witness"],{"cost":2,"action_ids":["shared"]})
        self.assertEqual([x["action_ids"] for x in got["observation_class_witnesses"]],
                         [["east"],["west"]])
        r["observation_classes"] = {"unresolved":["east","west"]}
        self.assertEqual(run(p,r)["decision"],"NO_BUDGETED_PLAN")
        r["recourse_budget"]=2
        self.assertEqual(run(p,r)["minimum_worst_total_cost"],4)
        r["upfront_budget"]=1
        self.assertEqual(run(p,r)["decision"],"NO_BUDGETED_PLAN")
        p["targets"]["Y"]=[]
        self.assertEqual(run(p,r)["decision"],"UNRECOVERABLE_SCENARIO")

    def test_exact_acceptance_matches_exhaustive_set_union(self):
        rng=random.Random(3422)
        for _ in range(850):
            sources=list("xyz")
            scenarios=["s0","s1","s2"][:rng.randrange(1,4)]
            def sample():
                return [s for s in sources if rng.random()<0.45]
            actions={f"a{k}":{"cost":rng.randrange(1,5),
                     "restores":{s:sample() for s in scenarios}}
                     for k in range(rng.randrange(7))}
            p={"sources":sources,"targets":{"t0":sample(),"t1":sample()},
               "scenarios":{s:sample() for s in scenarios},"actions":actions}
            classes={}
            for s in scenarios:
                classes.setdefault(f"z{rng.randrange(3)}",[]).append(s)
            up=[a for a in actions if rng.random()<0.5]
            r={"observation_classes":classes,"upfront_actions":up,
               "recourse_actions":[a for a in actions if a not in up],
               "upfront_budget":rng.randrange(8),"recourse_budget":rng.randrange(8)}
            want=oracle(p,r)
            actual=run(p,r)
            if want is None:
                self.assertIsNone(actual["minimum_worst_total_cost"])
            else:
                value,cost,_,ids,per_class=want
                self.assertEqual(actual["minimum_worst_total_cost"],value)
                self.assertEqual(actual["upfront_witness"],{"cost":cost,"action_ids":list(ids)})
                self.assertEqual([(x["observation_class"],x["cost"],tuple(x["action_ids"]))
                                  for x in actual["observation_class_witnesses"]],per_class)

    def test_invalid_roster_budgets_and_recourse_hash(self):
        p,r=fixture()
        for drift in (
            {"observation_classes":{"E":["east"],"W":["east"]}},
            {"observation_classes":{"E":["east"]}},
            {"recourse_actions":["shared","east","west"]},
            {"recourse_actions":["east"]},
            {"recourse_budget":False},{"upfront_budget":-1},
        ):
            with self.assertRaises(ValueError):
                run(p,{**r,**drift})
        raw,pin=freeze(r)
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            audit(*freeze(p),raw+b" ",pin)

    def test_cli_0_1_2(self):
        p,r=fixture()
        for budget, expected in ((1,0),(0,1)):
            raw, rp=freeze({**r,"recourse_budget":budget})
            praw, pp=freeze(p)
            entry="tools.audit_calibration_budgeted_recourse.read"
            with patch(entry, side_effect=[praw,raw]), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(["policy","recourse","--expected-policy-sha256",pp,
                                       "--expected-recourse-sha256",rp]),expected)
            self.assertIsInstance(json.loads(out.getvalue()),dict)
        with patch(entry, side_effect=[praw,raw]), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["policy","recourse","--expected-policy-sha256",pp,
                                   "--expected-recourse-sha256","0"*64]),2)


if __name__ == "__main__":
    unittest.main()
