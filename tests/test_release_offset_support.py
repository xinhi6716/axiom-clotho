"""Exact availability differences with one shared release-clock offset."""
from decimal import Decimal as D
from itertools import product
import unittest
from groupbench.elapsed_lag_support import compare_release_count_shared_offset as compare


def docs(rows):
    return ({"schema_version":1, "time_unit":"ticks", "rows":rows},
            {"schema_version":1,"associations":[r[:2] for r in rows]})


class SharedOffsetTests(unittest.TestCase):
    def test_identical_releases_uncertain_but_exactly_tied(self):
        x,r = docs([['a','g',2,2,2],['b','h',3,3,2]])
        out=compare(x,r,offset_bounds=(-2,2))
        self.assertEqual(out['concurrent_count_difference_bounds'],(0,0))
        self.assertEqual(out['n_rows'],2)

    def test_interior_signed_peaks_and_strict_cutoff(self):
        x,r=docs([['a','g',2,0,3],['b','g',0,3,3]])
        out=compare(x,r,offset_bounds=(0,4))
        self.assertEqual(out['concurrent_count_difference_bounds'],(-1,0))
        self.assertEqual(out['attaining_offsets'],(0,1))
        z=compare(x,r,offset_bounds=(3,3))
        self.assertEqual(z['concurrent_count_difference_bounds'],(0,0))

    def test_exact_independent_oracle_with_ties_and_fractional_probe_points(self):
        grid = [D(i)/2 for i in range(-4,7)]
        for ra, rb, ca, cb in product(range(3),repeat=4):
            rows=[['a','g',ra,ca,1],['b','h',rb,cb,2]]
            x,r=docs(rows)
            out=compare(x,r,offset_bounds=(-2,3))
            vals = {t:sum(int(c+t<cut)-int(a+t<cut) for _,_,a,c,cut in rows) for t in grid}
            self.assertEqual(out['concurrent_count_difference_bounds'],(min(vals.values()),max(vals.values())))
            for witness, extreme in zip(out['attaining_offsets'],out['concurrent_count_difference_bounds']):
                w = D(witness.numerator)/D(witness.denominator)
                self.assertEqual(vals[w],extreme)

    def test_missing_duplicate_nonphysical_booleans_or_bad_offset_rejected(self):
        x,r=docs([['a','g',0,0,0]])
        for limits in ((2,1),(True,1),(0,None),(-1,),()):
            with self.assertRaises(ValueError):
                compare(x,r,offset_bounds=limits)
        for a in ([['a','g',0,0,float('inf')]],x['rows']*2,[['other','g',0,0,0]],[['a','x',0,0,0]]):
            with self.assertRaises(ValueError):
                compare(dict(x,rows=a),r,offset_bounds=(0,1))
