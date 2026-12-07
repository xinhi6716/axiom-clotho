import copy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.extract_iv_switch_brackets import compare, compare_pinned, crossing_bracket


def points(currents, volts=None):
    if volts is None:
        volts = list(range(len(currents)))
    return [{"voltage_v": v, "current_a": i} for v, i in zip(volts, currents, strict=True)]


def stimulus(transition_after):
    return points([0 if v <= transition_after else -2 for v in range(7)])


def row(device="a", branch="fwd", process="p0", offset=0):
    return {"device_id": device, "process_id": process, "branch_id": branch, "threshold_a": 1,
            "scan_direction": "ascending", "transition": "rising", "observed": stimulus(0),
            "predictions": {"A": stimulus(offset), "B": stimulus(0)}}


class StrictBrackets(unittest.TestCase):
    def test_signed_magnitude_falling_in_descending_acquisition(self):
        hit = crossing_bracket(points([-2, -2, -.9, -.5], [-2, -3, -4, -5]), 1, "descending", "falling")
        self.assertEqual(hit["state"], "BRACKETED")
        self.assertEqual(hit["bracket_v"], [-4, -3])
        self.assertEqual(hit["scan_pair_indices"], [1, 2])
        self.assertEqual(hit["bracket_width_v"], 1)

    def test_exact_run_has_no_invented_point(self):
        b = crossing_bracket(points([0, 1, -1, -2], [-4, -3, 0, 4]), 1, "ascending", "rising")
        self.assertEqual(b["equality_runs_scan_indices"], [[1, 2]])
        self.assertEqual(b["state"], "BRACKETED")
        self.assertEqual(b["scan_pair_indices"], [0, 3])
        self.assertEqual(b["bracket_v"], [-4, 4])
        self.assertNotIn("point", b)

    def test_touches_are_not_crossings(self):
        hit = crossing_bracket(points([0, 1, 0, -1, 1, 0]), 1, "ascending", "rising")
        self.assertEqual(hit["state"], "NO_STRICT_TRANSITION")
        self.assertEqual(hit["equality_runs_scan_indices"], [[1, 1], [3, 4]])

    def test_boundary_and_reverse_and_multiple_are_not_scored(self):
        controls = [
            ([1, 2, 2], "UNRESOLVED_BOUNDARY_EQUALITY"),
            ([0, 0, 1], "UNRESOLVED_BOUNDARY_EQUALITY"),
            ([1, 1, 1], "UNRESOLVED_BOUNDARY_EQUALITY"),
            ([2, 1, 0], "OPPOSITE_TRANSITION_ONLY"),
            ([2, 2, -2], "STARTS_ON_TRIGGER_SIDE"),
            ([0, 2, 0, 2], "UNRESOLVED_MULTIPLE_TRANSITIONS"),
            ([0, 2, None], "UNRESOLVED_MISSING_KNOTS"),
            ([0, None, 2], "UNRESOLVED_MISSING_KNOTS"),
        ]
        for trace, state in controls:
            with self.subTest(trace=trace):
                hit = crossing_bracket(points(trace), 1, "ascending", "rising")
                self.assertEqual(hit["state"], state)
                self.assertIsNone(hit["bracket_v"])

    def test_strict_side_exhaustive(self):
        # Independent oracle: each consecutive non-equality pair differing in
        # side contributes one transition; masked or boundary-equal scans fail.
        for seq in product((0, 1, 2, None), repeat=5):
            for direction, volts in (("ascending", [0, 1, 2, 3, 4]),
                                     ("descending", [9, 7, 3, 2, 0])):
                for kind, sides in (("rising", (0, 2)), ("falling", (2, 0))):
                    found = crossing_bracket(points(seq, volts), 1, direction, kind)["bracket_v"]
                    if None in seq or 1 in (seq[0], seq[-1]):
                        expected = None
                    else:
                        transitions = []
                        for a, left in enumerate(seq):
                            for b, right in enumerate(seq[a + 1:], a + 1):
                                if {left, right} == {0, 2} and all(x == 1 for x in seq[a + 1:b]):
                                    transitions.append((a, b))
                        expected = None
                        if len(transitions) == 1:
                            a, b = transitions[0]
                            if (seq[a], seq[b]) == sides:
                                expected = sorted([volts[a], volts[b]])
                    self.assertEqual(found, expected, (seq, direction, kind))

    def test_schema_fails_closed(self):
        for knots, threshold, scan, kind in [
            (points([False, 2]), 1, "ascending", "rising"),
            (points([0, float("nan")]), 1, "ascending", "rising"),
            (points([0, 2], [2, 1]), 1, "ascending", "rising"),
            (points([0, 2], [2, 2]), 1, "ascending", "rising"),
            (points([0, 2]), 0, "ascending", "rising"),
            (points([0, 2]), 1, "ascending", "any"),
            (points([0, 2]), 1, "either", "rising"),
            (points([0, 2**53 + 1]), 1, "ascending", "rising"),
        ]:
            with self.subTest(knots=knots, threshold=threshold, scan=scan, kind=kind):
                with self.assertRaises(ValueError):
                    crossing_bracket(knots, threshold, scan, kind)


class SwitchComparison(unittest.TestCase):
    def test_macro_clips_no_device_or_process_by_roster_size(self):
        # p0: a has mean (0+2)/2=1, b=3 -> p0=2. p1: c=4. Macro=3.
        rows = [row(), row(branch="ret", offset=2), row("b", offset=3), row("c", process="p1", offset=4)]
        result = compare(rows, ["B", "A"])
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["full_roster_macro_hausdorff_v"], {"A": 3.0, "B": 0.0})
        self.assertEqual((result["common_scored_branches"], result["common_scored_devices"],
                          result["common_scored_processes"]), (4, 3, 2))
        self.assertEqual(result, compare(list(reversed(rows)), ["A", "B"]))

    def test_omitting_hard_case_cannot_win_full_roster(self):
        easy = row()
        hard = row("hard", offset=5)
        before = compare([easy, hard], ["A", "B"])
        self.assertEqual(before["full_roster_macro_hausdorff_v"]["A"], 2.5)
        hard["predictions"]["A"][5]["current_a"] = None
        after = compare([easy, hard], ["A", "B"])
        self.assertEqual(after["common_only_macro_hausdorff_v"], {"A": 0.0, "B": 0.0})
        self.assertEqual(after["status"], "HOLD_NO_FULL_PAIRED_SUPPORT")
        self.assertIsNone(after["full_roster_macro_hausdorff_v"])
        self.assertIsNone(after["rows"][1]["paired_bracket_distance_v"])
        self.assertEqual(after["prediction_coverage"]["B"]["bracketed_when_observed_bracketed"], 2)

    def test_wide_but_overlapping_bracket_has_nonzero_loss(self):
        r = row()
        r["predictions"]["A"] = points([0, 1, 1, 1, -2, -2, -2])
        hit = compare([r], ["A", "B"])
        self.assertEqual(hit["rows"][0]["predictions"]["A"]["bracket_v"], [0, 4])
        self.assertEqual(hit["full_roster_macro_hausdorff_v"], {"A": 3, "B": 0})

    def test_unobservable_truth_leaves_no_numeric_comparison(self):
        r = row()
        r["observed"][1]["current_a"] = None
        hit = compare([r], ["A", "B"])
        self.assertEqual(hit["observed_states"], {"UNRESOLVED_MISSING_KNOTS": 1})
        self.assertEqual(hit["common_only_macro_hausdorff_v"], {"A": None, "B": None})
        self.assertEqual(hit["prediction_coverage"]["A"]["bracketed"], 1)

    def test_changed_grid_lineage_or_arm_rejected(self):
        a = row()
        changed = copy.deepcopy(a)
        changed["predictions"]["A"][1]["voltage_v"] = .5
        for rows, arms in [
            ([a, a], ["A", "B"]),
            ([a, row(branch="reverse", process="p1")], ["A", "B"]),
            ([a], ["A", "A"]),
            ([changed], ["A", "B"]),
            ([a], ["A", "B", "C"]),
        ]:
            with self.subTest(rows=rows, arms=arms), self.assertRaises(ValueError):
                compare(rows, arms)

    def test_separate_pinned_documents_and_cli_exit(self):
        r = row()
        proof = {k: r.pop(k) for k in ("observed",)}
        proof.update({k: r[k] for k in ("device_id", "process_id", "branch_id")})
        design = {"arms": ["A", "B"], "rows": [r]}
        evidence = {"rows": [proof]}
        expected = compare_pinned(design, evidence)
        invalid = {"rows": [{**proof, "process_id": "wrong"}]}
        with self.assertRaisesRegex(ValueError, "process"):
            compare_pinned(design, invalid)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = Path(__file__).resolve().parents[1] / "tools/extract_iv_switch_brackets.py"
            d, e = root / "design.json", root / "evidence.json"
            d.write_text(json.dumps(design))
            e.write_text(json.dumps(evidence))
            dp = sha256(d.read_bytes()).hexdigest()

            def cli(pin):
                return subprocess.run([sys.executable, str(script), str(d), str(e),
                                       "--expected-design-sha256", dp,
                                       "--expected-evidence-sha256", pin], capture_output=True, text=True)

            ep = sha256(e.read_bytes()).hexdigest()
            proc = cli(ep)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads(proc.stdout)
            self.assertEqual(result.pop("design_sha256"), dp)
            self.assertEqual(result.pop("evidence_sha256"), ep)
            self.assertEqual(result, expected)
            self.assertEqual(cli("0" * 64).returncode, 2)
            evidence["rows"][0]["observed"][3]["current_a"] = None
            e.write_text(json.dumps(evidence))
            proc = cli(sha256(e.read_bytes()).hexdigest())
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIsNone(json.loads(proc.stdout)["full_roster_macro_hausdorff_v"])


if __name__ == "__main__":
    unittest.main()
