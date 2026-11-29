import unittest
from fractions import Fraction as F

from groupbench.metrics import compare_missing_loss_evidence_options


class MissingLossEvidenceOptionsTest(unittest.TestCase):
    def setUp(self):
        self.rows = [("a1","L","A",None), ("a2","L","A",None), ("a3","L","A",1),
                     ("b1","L","B",None), ("b2","L","B",None), ("b3","L","B",2),
                     ("x","H","A",None), ("y","H","B",7)]
        self.config = {
            "expected_assignment": {u: (s,a) for u,s,a,_ in self.rows},
            "loss_support_by_stratum": {"L":(0,3),"H":(5,9)},
            "target_weights":{"L":F(3,4),"H":F(1,4)},
        }
        self.payload = [(u,y) for u,_,_,y in self.rows]

    def test_more_outcomes_can_make_support_more_valuable_than_recovering_one(self):
        got=compare_missing_loss_evidence_options(
            self.payload, **self.config, recover_units=("a1","x"),
            narrower_supports={"L":(1,2),"H":(6,8)})
        self.assertEqual(got["current_width"], 4)
        self.assertEqual(got["recover_one"]["a1"],
                         {"width_removed":F(3,4),"remaining_width":F(13,4)})
        self.assertEqual(got["recover_one"]["x"]["width_removed"], 1)
        self.assertEqual(got["narrow_one_stratum"]["L"]["width_removed"], 2)
        self.assertEqual(got["narrow_one_stratum"]["H"]["width_removed"], F(1,2))

    def test_width_reduction_not_direction_or_expected_utility(self):
        got=compare_missing_loss_evidence_options(self.payload, **self.config,
                                                   recover_units=(), narrower_supports={"L":(0,3)})
        self.assertEqual(got["recover_one"], {})
        self.assertEqual(got["narrow_one_stratum"]["L"],
                         {"width_removed":0, "remaining_width":4})

    def test_fail_closed_for_false_or_conflicting_options(self):
        for units, options in [
            (("a1","a1"),{}), (("a3",),{}), (("unknown",),{}),
            ((),{"L":(2,3)}), ((),{"L":(-1,3)}), ((),{"G":(1,2)}),
            ((),{"L":(1.0,2)}),
        ]:
            with self.subTest(units=units,options=options), self.assertRaises(ValueError):
                compare_missing_loss_evidence_options(
                    self.payload, **self.config, recover_units=units, narrower_supports=options)
