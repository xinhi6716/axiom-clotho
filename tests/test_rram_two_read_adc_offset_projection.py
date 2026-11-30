import json
from pathlib import Path
import random
import statistics
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli
from test_rram_two_read_adc_offset_transfer import native_rows

FLAG = "--diagnose-adc-offset-projection"
METHODS = ("persistence", "pooled_offset", "same_lane_offset")
RELATIONS = (("pooled_vs_persistence", 1, 0), ("same_lane_vs_persistence", 2, 0),
             ("same_lane_vs_pooled", 2, 1))
OUTCOMES = ("lower_error", "equal_error", "higher_error")


def oracle(groups):
    totals = [0] * 3
    saved = [0] * 3
    outside = [[0, 0] for _ in METHODS]
    changes = {name: {a: dict.fromkeys(OUTCOMES, 0) for a in OUTCOMES}
               for name, _, _ in RELATIONS}

    def sign(errors, a, b):
        if errors[a] < errors[b]:
            return "lower_error"
        if errors[a] > errors[b]:
            return "higher_error"
        return "equal_error"

    for held, pairs in enumerate(groups):
        train = [[final - initial for initial, final in group]
                 for i, group in enumerate(groups) if i != held]
        pooled = statistics.median_low([offset for block in train for offset in block])
        lane = list(map(statistics.median_low, zip(*train)))
        raw, projected = [], []
        for i, offsets in enumerate(([0] * 16, [pooled] * 16, lane)):
            predictions = [start + delta for (start, _), delta in zip(pairs, offsets)]
            # Independent exhaustive nearest-integer support search.
            accepted = [min(range(2, 65), key=lambda code: abs(code - p)) for p in predictions]
            base = sum(abs(p - end) for p, (_, end) in zip(predictions, pairs))
            score = sum(abs(p - end) for p, (_, end) in zip(accepted, pairs))
            raw.append(base)
            projected.append(score)
            outside[i][0] += sum(p < 2 for p in predictions)
            outside[i][1] += sum(p > 64 for p in predictions)
            totals[i] += score
            saved[i] += base - score
            assert base - score == sum(abs(p - q) for p, q in zip(predictions, accepted))
        for relation, a, b in RELATIONS:
            changes[relation][sign(raw, a, b)][sign(projected, a, b)] += 1
    return {
        "accepted_adc_code_interval": [2, 64],
        "projected_abs_error_sum_adc_codes": dict(zip(METHODS, totals)),
        "abs_error_saved_adc_codes": dict(zip(METHODS, saved)),
        "out_of_support_native_lane_predictions": {
            method: {"below_minimum": bounds[0], "above_maximum": bounds[1]}
            for method, bounds in zip(METHODS, outside)
        },
        "address_group_comparison_transitions": changes,
    }


class ADCOffsetProjection(unittest.TestCase):
    def test_support_can_strictly_reverse_paired_model_order(self):
        groups = [[(63, 62), (3, 62)] * 8, [(3, 3), (34, 62)] * 8]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            capture(path, native_rows(groups))
            args = ("--capture", "c", "chip", str(path))
            raw = cli(*args, "--diagnose-adc-offset-transfer")
            projected = cli(*args, FLAG)
        self.assertEqual((raw.returncode, projected.returncode), (0, 0), raw.stderr + projected.stderr)
        report = json.loads(projected.stdout)
        phase = report["captures"][0]["adc_offset_transfer"].pop("accepted_code_support_projection")
        self.assertEqual(report, json.loads(raw.stdout))
        self.assertEqual(phase["address_group_comparison_transitions"]["same_lane_vs_pooled"]
                         ["higher_error"]["lower_error"], 1)
        self.assertEqual(phase["abs_error_saved_adc_codes"]["same_lane_offset"], 232)
        self.assertEqual(phase["out_of_support_native_lane_predictions"]["same_lane_offset"]
                         ["above_maximum"], 8)

    def test_independent_exact_reference_including_ties_and_both_endpoints(self):
        rng = random.Random(4104)
        codes = [2, 3, 4, 30, 31, 33, 61, 62, 63, 64]
        blocks = [
            [[tuple(rng.choices(codes, k=2)) for _ in range(16)] for _ in range(n)]
            for n in [2, 3, 4, 5, 9, 14, 21, 37, 92]
        ]
        with tempfile.TemporaryDirectory() as tmp:
            args = []
            for i, groups in enumerate(blocks):
                rows = native_rows(groups)
                rng.shuffle(rows)
                path = Path(tmp) / f"case-{i}.csv"
                capture(path, rows)
                args.extend(("--capture", f"c{i}", "chip", str(path)))
            result = cli(*args, FLAG)
        self.assertEqual(result.returncode, 0, result.stderr)
        for entry, groups in zip(json.loads(result.stdout)["captures"], blocks, strict=True):
            phase = entry["adc_offset_transfer"]["accepted_code_support_projection"]
            phase.pop("interpretation")
            self.assertEqual(phase, oracle(groups))

    def test_no_supported_fit_is_not_zero_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.csv"
            capture(path, native_rows([[(2, 64)] * 16]))
            result = cli("--capture", "single", "chip", str(path), FLAG)
        self.assertEqual(result.returncode, 0, result.stderr)
        diagnostic = json.loads(result.stdout)["captures"][0]["adc_offset_transfer"]
        self.assertEqual(diagnostic["scored_address_groups"], 0)
        phase = diagnostic["accepted_code_support_projection"]
        self.assertEqual(phase["projected_abs_error_sum_adc_codes"], dict.fromkeys(METHODS))
        self.assertEqual(phase["abs_error_saved_adc_codes"], dict.fromkeys(METHODS))
        self.assertEqual(phase["address_group_comparison_transitions"],
                         {name: {a: dict.fromkeys(OUTCOMES, 0) for a in OUTCOMES}
                                        for name, _, _ in RELATIONS})
