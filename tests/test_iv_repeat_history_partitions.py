import unittest
from dataclasses import replace

from tools.iv_repeat_history_partitions import Sweep,prepare_history_folds

class TestHistoryPartitions(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        for d,g in (("a","g1"),("b","g1"),("c","g2")):
            for o in (1,2,3):
                self.rows.append(Sweep(d,g,o,d,o*5,o*5+2,o))

    def test_mutating_held_label_cannot_change_train_or_own_query(self):
        for axis,held in (("device","a"),("group","g1")):
            aa=prepare_history_folds(self.rows,axis=axis)[held]
            bb=prepare_history_folds([replace(r,observed=10) if (r.device,r.ordinal)==("a",2) else r
                                      for r in self.rows],axis=axis)[held]
            self.assertEqual(aa["train"],bb["train"])
            self.assertEqual(aa["queries"][:2],bb["queries"][:2])
            self.assertEqual(aa["queries"][2],2)
            self.assertEqual(bb["queries"][2],10)
            self.assertEqual(aa["queries"][3:],bb["queries"][3:])

    def test_invalid_prior_availability_or_roster(self):
        for completed in (None,4,10,11):
            out=prepare_history_folds([replace(r,completed=completed) if (r.device,r.ordinal)==("a",1) else r
                                       for r in self.rows],axis="device")["a"]
            self.assertEqual(out["queries"],[None,None,2])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            prepare_history_folds(self.rows+self.rows[:1],axis="device")
        with self.assertRaisesRegex(ValueError,"genealogy"):
            prepare_history_folds([replace(r,group="x") if (r.device,r.ordinal)==("a",1) else r
                                   for r in self.rows],axis="group")
