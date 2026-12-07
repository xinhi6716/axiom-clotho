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
