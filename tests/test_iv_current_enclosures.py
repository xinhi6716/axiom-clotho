import math
import unittest

from tools.iv_current_enclosures import index_enclosures


def row(**kwargs):
    return dict({"device_id": "d1", "branch_id": "down", "voltage_v": -1,
                 "lower_a": -0.1, "upper_a": -0.01}, **kwargs)


class TestCurrentEnclosures(unittest.TestCase):
    expected = {("d1", "down", -1.0), ("d1", "down", 0.0),
                ("d1", "up", 1.0), ("d2", "up", 1.0)}

    def test_signed_interval_and_sparse_unknown(self):
        got = index_enclosures(
            [row(), row(voltage_v=0, lower_a=None, upper_a=None),
             row(branch_id="up", voltage_v=1, lower_a=0.2, upper_a=0.2)],
            self.expected,
        )
        self.assertEqual(got, {("d1", "down", -1.0): (-0.1, -0.01),
                               ("d1", "down", 0.0): None,
                               ("d1", "up", 1.0): (0.2, 0.2)})
        self.assertEqual(index_enclosures([], self.expected), {})

    def test_closed_range_includes_zero_and_finite_extremes(self):
        limit = float.fromhex("0x1.fffffffffffffp+1023")
        got = index_enclosures([row(lower_a=-limit, upper_a=limit)], self.expected)
        self.assertEqual(got[("d1", "down", -1.0)], (-limit, limit))
        got = index_enclosures([row(lower_a=0.0, upper_a=-0.0)], self.expected)
        self.assertEqual(math.copysign(1, got[("d1", "down", -1.0)][1]), -1)

    def test_rejects_single_sided_and_reversed(self):
        for changes in ({"lower_a": None}, {"upper_a": None}, {"lower_a": 0.01}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                index_enclosures([row(**changes)], self.expected)

    def test_rejects_bad_numbers_at_each_position(self):
        for field in ("voltage_v", "lower_a", "upper_a"):
            for value in (True, "0", [], float("inf"), -float("inf"), float("nan"),
                          2**53+1, 2**1024):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    index_enclosures([row(**{field: value})], self.expected)

    def test_no_off_roster_duplicate_or_extra_fields(self):
        for rows in ([row(), row(voltage_v=-1.0)], [row(voltage_v=math.nextafter(-1.0, 0))],
                     [row(branch_id="up")], [row(device_id="d1 ")], [row(device_id=[])],
                     [row(instrument_status="C")], [row()] * 5,
                     [dict((k, v) for k, v in row().items() if k != "lower_a")],
                     (row(),), {"rows": [row()]}, [None]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                index_enclosures(rows, self.expected)
