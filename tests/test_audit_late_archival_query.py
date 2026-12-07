from fractions import Fraction
import unittest
from unittest.mock import patch

from tools import plan_late_archival_query as tool


def data():
    contrast = ["-1/2","-1/3","0","1/3","1/2","1"]
    w = ["lower","lower","lower","upper","upper","upper"]
    s = ["n","n","zero","p","p","p"]
    return dict(scope_id="s",world_model_source_id="worlds",exhaustive=True,equal_query_cost=True,
                queries=[dict(query_id=k,scope_id="s",source_id="archive",independently_certified=True,
                              archival_lookup_available=(k!="retry")) for k in ("width","sign","retry")],
                worlds=[dict(world_id=str(i),contrast=c,answers={"width":x,"sign":y})
                        for i,(c,x,y) in enumerate(zip(contrast,w,s))])


class OneArchivalQuery(unittest.TestCase):
    def test_sign_and_interval_priorities_separate_actual_world_witnesses(self):
        d=data()
        # Choose the width policy's upper branch to have smaller width while
        # the sign policy's positive branch connects two numeric extremes.
        d["worlds"][3]["contrast"]="1/6"
        d["worlds"][3]["answers"]["width"]="lower"
        out=tool.audit(d)
        self.assertEqual(out["width_choice"],"width")
        self.assertEqual(out["sign_choice"],"sign")
        self.assertEqual(out["unavailable_queries"],["retry"])
        self.assertIsNone(out["baseline"]["direction"])
        self.assertEqual(out["query_audits"]["width"]["worst_sign_count"],3)
        self.assertEqual(out["query_audits"]["sign"]["worst_sign_count"],1)
        self.assertFalse(out["query_audits"]["sign"]["all_answers_strict"]) # singleton tie
        self.assertEqual(out["query_audits"]["sign"]["branches"]["p"]["direction"],"A_GREATER")
        self.assertEqual(Fraction(out["query_audits"]["sign"]["branches"]["p"]["width"]),Fraction(5,6))
        self.assertEqual(out["query_audits"]["sign"]["branches"]["zero"]["sign_witnesses"],
                         {"TIE":{"world_id":"2","contrast":"0"}})
        d["worlds"].reverse()
        d["queries"].reverse()
        self.assertEqual(tool.audit(d), out)

    def test_bounds_independent_report_branch_count(self):
        d = data()  # five answer branches across its two allowed queries
        with patch.object(tool, "MAX_ANSWER_BRANCHES", 5):
            self.assertIsNotNone(tool.audit(d)["sign_choice"])
        with patch.object(tool, "MAX_ANSWER_BRANCHES", 4):
            with self.assertRaisesRegex(ValueError, "report budget"):
                tool.audit(d)

    def test_unavailable_and_incoherent_answers_do_not_create_evidence(self):
        d=data()
        d["queries"][0]["archival_lookup_available"]=False
        with self.assertRaises(ValueError):
            tool.audit(d)
        for row in d["worlds"]:
            del row["answers"]["width"]
        self.assertEqual(tool.audit(d)["width_choice"],"sign")
        d["queries"][1]["archival_lookup_available"]=False
        for row in d["worlds"]:
            del row["answers"]["sign"]
        self.assertIsNone(tool.audit(d)["sign_choice"])
        d["worlds"][0]["contrast"]="2/4"
        with self.assertRaisesRegex(ValueError,"canonical"):
            tool.audit(d)


if __name__ == "__main__":
    unittest.main()
