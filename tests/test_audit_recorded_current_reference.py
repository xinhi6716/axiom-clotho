from fractions import Fraction as F
from itertools import product
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import audit_recorded_current_reference as m


def make(times, currents, baseline="0", **extra):
    return {m.SAMPLES: [list(map(str, row)) for row in zip(times, currents)],
            m.BASELINE: str(baseline), **extra}


class CurrentReferenceTest(unittest.TestCase):
    def test_zero_bias_is_not_zero_exposure(self):
        r = m.audit(make([10, 12], [-1, 1]))
        self.assertEqual(r["time_weighted_mean_residual_a"], "0")
        self.assertEqual(r["integrated_squared_residual_a2_s"], "2/3")
        self.assertEqual(r["time_weighted_residual_variance_a2"], "1/3")

    def test_declared_reference_is_not_refitted(self):
        r = m.audit(make([0, 1, 5], [5, 5, 5], 3))
        for k in ("time_weighted_mean_squared_residual_a2", "squared_mean_residual_a2"):
            self.assertEqual(r[k], "4")
        self.assertEqual(r["integrated_squared_residual_a2_s"], "20")
        self.assertEqual(r["time_weighted_residual_variance_a2"], "0")

    def test_exact_gap_limit_and_tie(self):
        for limit, count in [("1.0000000000000000001", 0), ("1.0", 2)]:
            r = m.audit(make(["-1", "0.0000000000000000001", "1.0000000000000000002"],
                             [1, 2, 3], **{m.GAP: limit}))
            self.assertEqual(r["segments_above_gap_cap"], count)
            self.assertEqual(r["first_largest_gap_sample_ordinals"], [1, 2])
            self.assertEqual(r["status"], "GAP_CAP_EXCEEDED" if count else "WITHIN_DECLARED_GAP_CAP")

    def test_exact_mixture_of_segment_uniform_moments(self):
        for first, second, a, b, c, baseline in product(range(1, 4), range(1, 4),
                                                        range(-2, 3), range(-2, 3),
                                                        range(-2, 3), range(-1, 2)):
            r = m.audit(make([0, first, first + second], [a, b, c], baseline))
            means = F(a + b, 2) - baseline, F(b + c, 2) - baseline
            seg_var = F((b-a)**2, 12), F((c-b)**2, 12)
            weights = F(first, first+second), F(second, first+second)
            bias = sum(w*x for w, x in zip(weights, means))
            var = sum(w*(v + (x - bias)**2) for w, x, v in zip(weights, means, seg_var))
            self.assertEqual(F(r["time_weighted_mean_residual_a"]), bias)
            self.assertEqual(F(r["time_weighted_residual_variance_a2"]), var)
            self.assertEqual(F(r["integrated_squared_residual_a2_s"]),
                             (first+second)*(var+bias*bias))

    def test_invalid_chronology_and_excess_schema(self):
        valid = make([0, 1], [1, 2])
        for bad in [make([0, 0], [1, 2]), make([1, 0], [1, 2]),
                    {m.SAMPLES: valid[m.SAMPLES]}, dict(valid, other=0),
                    dict(valid, **{m.GAP: "-1"}), dict(valid, **{m.GAP: "0"}),
                    dict(valid, **{m.BASELINE: 0})]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                m.audit(bad)

    def test_cli_boundary_and_duplicate_keys(self):
        for payload, rc in [
            (json.dumps(make([0, 2], [1, 2], **{m.GAP: "2"})), 0),
            (json.dumps(make([0, 2], [1, 2], **{m.GAP: "1"})), 1),
            ('{"ordered_time_current_samples":[["0","0"],["1","0"]],'
             '"declared_baseline_current_a":"1","declared_baseline_current_a":"2"}', 2),
        ]:
            with patch("sys.argv", ["tool", "r.json"]), patch.object(
                Path, "open", return_value=io.BytesIO(payload.encode())
            ), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(m.main(), rc)


if __name__ == "__main__":
    unittest.main()
