from itertools import product
import unittest

from tools.audit_joint_elapsed_eligibility import audit


def data(t=(79,120), epochs=("r","r"), window=(80,120), drift=((0,0),(0,0))):
    d = dict(scope_id="s", tick_unit="tick", timing_source_id="events",
             window_inclusive=list(window),
             program=dict(record_id="program",epoch_id="p",reported_tick=0),
             candidates=[dict(record_id=str(i),epoch_id=e,reported_tick=t[i],
                              residual_interval=list(drift[i])) for i,e in enumerate(epochs)],
             clock_model=dict(scope_id="s",tick_unit="tick",source_id="epoch-cal",
                              independently_certified=True,cross_epoch_cartesian=True,
                              offset_intervals={e:([0,0] if e=="p" else [-1,0])
                                                for e in {"p",*epochs}}))
    return d


class JointEligibility(unittest.TestCase):
    def test_individual_marginals_cannot_be_combined(self):
        d = data()
        r = audit(d)
        self.assertEqual(r["eligible_masks"],[1,2])
        self.assertIsNone(r["unique_eligible_record_id"])
        d["candidates"][0]["epoch_id"] = "p"
        r = audit(d)
        self.assertEqual(r["eligible_masks"],[0,2])
        self.assertEqual(audit(data((80,125),("p","r")))["unique_eligible_record_id"],"0")
        self.assertEqual(audit(data((80,100),("p","p")))["eligible_masks"],[3])

    def test_exact_integer_box_oracle_and_nonnegative_support(self):
        for epochs,t,drift,window in product(product("pqr",repeat=2), product(range(-1,5),repeat=2),
                                            (((0,0),(0,0)),((-1,1),(0,1))), ((0,1),(1,2),(2,2))):
            d=data(t,epochs,window,drift)
            off=d["clock_model"]["offset_intervals"]
            off["p"]=[-1,1]
            names=sorted(off)
            expected=set()
            for os,r0,r1 in product(product(*(range(off[e][0],off[e][1]+1) for e in names)),
                                    range(drift[0][0],drift[0][1]+1),
                                    range(drift[1][0],drift[1][1]+1)):
                offsets=dict(zip(names,os))
                elapsed=[t[i]+offsets["p"]-offsets[e]+r
                         for i,(e,r) in enumerate(zip(epochs,(r0,r1)))]
                if min(elapsed)>=0:
                    expected.add(sum(2**i for i,e in enumerate(elapsed) if window[0]<=e<=window[1]))
            if not expected:
                with self.assertRaisesRegex(ValueError,"nonnegative"):
                    audit(d)
                continue
            out=audit(d)
            self.assertEqual(out["eligible_masks"],sorted(expected))
            for key, witness in out["witnesses"].items():
                o=witness["epoch_offsets"]
                self.assertTrue(all(off[e][0] <= o[e] <= off[e][1] for e in names))
                self.assertTrue(all(a<=r<=b for (a,b),r in zip(drift,witness["residuals"])))
                ts=[t[i]+o["p"]-o[ep]+r for i,(ep,r) in enumerate(zip(epochs,witness["residuals"]))]
                self.assertEqual(witness["elapsed_ticks"],ts)
                self.assertGreaterEqual(min(ts),0)
                self.assertEqual(int(key),sum(2**i for i,x in enumerate(ts) if window[0]<=x<=window[1]))

    def test_joint_epoch_identification_union_without_hypothesis_mixing(self):
        d = data((79,120))
        del d["clock_model"]
        del d["program"]["epoch_id"]
        for r in d["candidates"]:
            del r["epoch_id"]

        def hyp(key, epochs, offsets):
            return dict(hypothesis_id=key, record_to_epoch=dict(zip(("program","0","1"),epochs)),
                        clock_model=dict(scope_id="s", tick_unit="tick", source_id="offsets",
                                         independently_certified=True, cross_epoch_cartesian=True,
                                         offset_intervals=offsets))

        shared = hyp("shared", ("p","p","p"), {"p":[0,0]})
        reset = hyp("reset", ("p","q","q"), {"p":[0,0],"q":[-1,-1]})
        d["lineage_model"] = dict(scope_id="s",tick_unit="tick",source_id="lineage",
                                  independently_certified=True, exhaustive=True,
                                  hypotheses=[shared,reset])
        r = audit(d)
        self.assertEqual(r["eligible_masks"],[1,2])
        self.assertIsNone(r["unique_eligible_record_id"])
        self.assertEqual(r["witnesses"]["1"]["hypothesis_id"],"reset")
        self.assertEqual(r["witnesses"]["2"]["hypothesis_id"],"shared")
        self.assertEqual(r["witnesses"]["1"]["elapsed_ticks"],[80,121])
        self.assertEqual(r["witnesses"]["2"]["elapsed_ticks"],[79,120])
        d["lineage_model"]["hypotheses"] = [reset,shared]
        self.assertEqual(audit(d),r)

        impossible = hyp("negative", ("p","q","r"), {"p":[0,0],"q":[-1,-1],"r":[600,600]})
        d["lineage_model"]["hypotheses"] = [reset,impossible]
        out = audit(d)
        self.assertEqual(out["incompatible_hypotheses"],["negative"])
        self.assertEqual(out["unique_eligible_record_id"],"0")
        impossible["clock_model"]["scope_id"] = "bad"
        with self.assertRaisesRegex(ValueError,"qualified same-scope"):
            audit(d)
        impossible["clock_model"]["scope_id"] = "s"
        d["lineage_model"]["hypotheses"] = [impossible]
        with self.assertRaisesRegex(ValueError,"all certified hypotheses"):
            audit(d)
        d["lineage_model"]["exhaustive"] = False
        with self.assertRaisesRegex(ValueError,"exhaustive"):
            audit(d)

    def test_primary_window_status_does_not_select_a_retry(self):
        def attach(d, record="0"):
            d["primary_receipt"] = dict(scope_id="s",tick_unit="tick",source_id="primary-ledger",
                                        program_record_id="program",primary_record_id=record,
                                        attempt_id="first",active_revision_id="active-v3",
                                        independently_certified=True)
            return d

        d = attach(data((80,120),("p","r")))
        out = audit(d)
        self.assertEqual(out["eligible_masks"],[1,3])
        self.assertIsNone(out["unique_eligible_record_id"])
        p = out["primary_timing"]
        self.assertEqual(p["status"],"IN_WINDOW_ALL")
        self.assertEqual(p["active_revision_id"],"active-v3")
        self.assertIsNone(p["witnesses"]["outside_window"])
        self.assertEqual(p["witnesses"]["in_window"]["mask"],1)
        self.assertFalse(p["substitution_allowed"])

        out = audit(attach(data((79,85),("p","p"))))
        self.assertEqual(out["unique_eligible_record_id"],"1")
        self.assertEqual(out["primary_timing"]["primary_record_id"],"0")
        self.assertEqual(out["primary_timing"]["status"],"OUTSIDE_WINDOW_ALL")
        self.assertFalse(out["primary_timing"]["substitution_allowed"])

        d = attach(data((79,120)), "0")
        out = audit(d)
        self.assertEqual(out["primary_timing"]["status"],"AMBIGUOUS")
        self.assertEqual(out["primary_timing"]["witnesses"]["outside_window"]["mask"],2)
        for patch in (dict(source_id="epoch-cal"),dict(source_id="events"),dict(scope_id="other"),
                      dict(program_record_id="other"),dict(primary_record_id="absent"),
                      dict(attempt_id=""),dict(independently_certified=1)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                audit(dict(d,primary_receipt=dict(d["primary_receipt"], **patch)))
        with self.assertRaises(ValueError):
            audit(dict(d,primary_receipt=None))

    def test_rejects_mixed_scopes_and_unqualified_models(self):
        for update in (dict(scope_id="different"),dict(tick_unit="ms"),
                       dict(source_id="events"),dict(independently_certified=1),
                       dict(cross_epoch_cartesian=False),dict(offset_intervals={"p":[0,0]})):
            d=data()
            d["clock_model"].update(update)
            with self.assertRaises(ValueError):
                audit(d)


if __name__ == "__main__":
    unittest.main()
