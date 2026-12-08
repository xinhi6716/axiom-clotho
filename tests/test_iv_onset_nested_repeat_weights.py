import copy
import itertools
import math
import random
import unittest

from tools.iv_onset_nested_repeat_weights import fit_repeat_weights, validate_repeat_rows


BASE = {"geometry_bandwidth": None, "ordinal_bandwidth": None}


def row(device, group, j, x=0.0, s=(0,)):
    return dict(device_id=f"d{device}", group_id=f"g{group}", repeat_id=f"r{j}",
                ordinal=j, feature=x, possible_bins=list(s) if s is not None else None)


class NestedRepeatWeights(unittest.TestCase):
    def test_equal_group_then_device_then_repeat_not_independent_sweeps(self):
        rows = [row(0, 0, i) for i in range(1, 6)] + [row(1, 0, 1), row(2, 1, 1)]
        self.assertIs(validate_repeat_rows(rows), rows)
        self.assertEqual(fit_repeat_weights(rows, 0, 1, BASE), [.05] * 5 + [.25, .5])
        self.assertEqual(fit_repeat_weights(rows[::-1], 0, 1, BASE), [.5, .25] + [.05] * 5)

    def test_unknown_retention_neutral_but_missing_group_is_hold(self):
        rows = [row(0, 0, 1), row(1, 1, 1), row(1, 1, 2, s=None), row(2, 1, 1, s=None)]
        weights = fit_repeat_weights(rows, 0.0, 1, BASE)
        self.assertEqual(weights[:2], [.5, .5])
        self.assertTrue(all(0 < w < 1e-290 for w in weights[2:]))
        self.assertEqual(math.fsum(weights), 1.0)
        rows[1]["possible_bins"] = None
        self.assertIsNone(fit_repeat_weights(rows, 0.0, 1, BASE))

    def test_geometry_and_order_only_use_preread_ordinal(self):
        rows = [row(d, d, j, float(d)) for d, j in itertools.product(range(2), range(1, 3))]
        ranked = fit_repeat_weights(rows, 0, 2, dict(geometry_bandwidth=.5,ordinal_bandwidth=.75))
        base = [math.exp(-.5*((r["feature"]/.5)**2+((r["ordinal"]-2)/.75)**2)) for r in rows]
        expected = [x / math.fsum(base) for x in base]
        for a,b in zip(ranked,expected):
            self.assertAlmostEqual(a,b,places=15)
        self.assertGreater(ranked[1], ranked[0])
        self.assertGreater(ranked[1], ranked[3])
        self.assertGreater(fit_repeat_weights(rows, 1, 1, dict(geometry_bandwidth=.5,ordinal_bandwidth=.75))[2],
                           ranked[2])

    def test_extremes_positive_and_symmetric(self):
        rows = [row(0, 0, 1, -1e308), row(1, 1, 1, 1e308)]
        config = dict(geometry_bandwidth=5e-324,ordinal_bandwidth=None)
        self.assertEqual(fit_repeat_weights(rows, 0, 1, config), [.5, .5])
        left,right = fit_repeat_weights(rows, 1e308, 1, config)
        self.assertTrue(0 < left < 1e-290)
        self.assertEqual(right,1.0)

    def test_rejects_device_leakage_and_malformed_values(self):
        rows = [row(0, 0, 1), row(0, 0, 2), row(1, 1, 1)]
        bad = [("device_id", "unknown"), ("repeat_id", "r1"), ("group_id", "g1"),
               ("ordinal", 1), ("ordinal", True), ("ordinal", 0), ("feature", -1.0),
               ("feature", False), ("possible_bins", []), ("possible_bins", (1,))]
        for field, value in bad:
            with self.subTest(field=field,value=value):
                altered = copy.deepcopy(rows)
                altered[1][field] = value
                with self.assertRaises(ValueError):
                    fit_repeat_weights(altered, 0, 1, BASE)
        for x, j, params in [(math.inf,1,BASE),(0,False,BASE),(0,1,{}),(0,1,dict(BASE,ordinal_bandwidth=0))]:
            with self.assertRaises(ValueError):
                fit_repeat_weights(rows,x,j,params)

    def test_independent_moderate_gaussian_oracle(self):
        gen = random.Random(986)
        total = 0
        for _ in range(100):
            rows = []
            for device in range(8):
                x = gen.uniform(-2, 2)
                rows += [row(device,device%3,j,x) for j in range(1,gen.randint(2,6))]
            x,j = gen.uniform(-2,2),gen.randint(1,6)
            h,k = gen.uniform(.4,1.3),gen.uniform(.5,1.4)
            actual = fit_repeat_weights(rows,x,j,dict(geometry_bandwidth=h,ordinal_bandwidth=k))
            p = []
            for r in rows:
                d,g = r["device_id"],r["group_id"]
                gsize = len({z["device_id"] for z in rows if z["group_id"] == g})
                dsize = sum(z["device_id"] == d for z in rows)
                p.append(math.exp(-.5*((r["feature"]-x)/h)**2-.5*((r["ordinal"]-j)/k)**2)/(gsize*dsize))
            target = [q / sum(p) for q in p]
            for a,b in zip(actual,target):
                self.assertAlmostEqual(a,b,places=13)
                total += 1
        self.assertGreaterEqual(total, 2200)
