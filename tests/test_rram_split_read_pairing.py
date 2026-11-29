import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_split_read_pairing.py"
HEADER = ("chip", "address", "lane", "episode", "condition")


def run(pre_rows, post_rows, post_header=HEADER, *, alias=False, plan=None, timed=False, extra=(), rates=None, rate_bounds=None):
    with tempfile.TemporaryDirectory() as directory:
        a, b = (Path(directory) / name for name in ("pre.csv", "post.csv"))
        for path, header, rows in ((a, post_header if timed else HEADER, pre_rows), (b, post_header, post_rows)):
            if alias and path == b:
                b.hardlink_to(a)
            else:
                with path.open("w", newline="", encoding="utf-8") as stream:
                    csv.writer(stream).writerows((header, *rows))
        command = [sys.executable, str(TOOL), "--pre-roster", str(a), "--post-roster", str(b), *extra]
        if timed:
            command.append("--check-declared-timing")
        if plan is not None:
            p = Path(directory) / "plan.csv"
            if plan == "alias":
                p.hardlink_to(a)
            else:
                with p.open("w", newline="", encoding="utf-8") as stream:
                    csv.writer(stream).writerows((HEADER, *plan))
            command.extend(("--planned-roster", str(p)))
        if rates is not None:
            r = Path(directory) / "rates.csv"
            with r.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerows((("clock", "epoch", "ticks_per_second"), *rates))
            command.extend(("--clock-rate-manifest", str(r)))
        if rate_bounds is not None:
            r = Path(directory) / "rate-bounds.csv"
            if rate_bounds == "alias":
                r.hardlink_to(a)
            else:
                with r.open("w", newline="", encoding="utf-8") as stream:
                    csv.writer(stream).writerows((
                        ("clock", "epoch", "min_ticks_per_second", "max_ticks_per_second"), *rate_bounds,
                    ))
            command.extend(("--clock-rate-bounds-manifest", str(r)))
        return subprocess.run(command, text=True, capture_output=True, check=False)



class SplitReadPairing(unittest.TestCase):
    def test_row_order_does_not_define_pairing(self):
        rows = [("privateChip", 7, i, "pulse1", "first") for i in range(16)]
        post = [(chip, "07", f"{lane:02d}", episode, condition)
                for chip, _, lane, episode, condition in reversed(rows)]
        result = run(rows, post)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["exact_declared_identity_condition_pairs"], 16)
        self.assertIs(report["physical_pairing_verified"], False)
        self.assertNotIn("privateChip", result.stdout)

    def test_equal_address_counts_do_not_prove_lane_episode_and_condition_agreement(self):
        pre = [("C", 7, i, "e1", "same") for i in range(4)]
        post = [pre[0], ("C", 7, 4, "e1", "same"), ("C", 7, 2, "new", "same"),
                ("C", 7, 3, "e1", "changed")]
        result = run(pre, post)
        self.assertEqual(result.returncode, 1)
        report = json.loads(result.stdout)
        self.assertEqual((report["pre_declared_rows"], report["post_declared_rows"]), (4, 4))
        self.assertEqual((report["pre_only_identities"], report["post_only_identities"],
                          report["same_identity_conflicting_condition"],
                          report["exact_declared_identity_condition_pairs"]), (2, 2, 1, 1))

    def test_duplicate_join_identity_and_outcome_columns_are_rejected(self):
        row = ("C", 7, 1, "e1", "same")
        for result, error in (
            (run([row], [row, ("C", "07", "01", "e1", "different")]), "duplicate chip"),
            (run([row], [(*row, "redacted")], (*HEADER, "ADC")), "omit read values"),
            (run([row], [row], alias=True), "must be distinct"),
            (run([row], []), "roster is empty"),
        ):
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertIn(error, result.stderr)

    def test_frozen_plan_detects_common_omission_and_substitution(self):
        plan = [("synthetic", 9, i, "e", "test") for i in range(3)]
        substituted = [plan[0], ("synthetic", 9, 4, "e", "test"),
                       ("synthetic", 9, 2, "e", "other")]
        self.assertEqual(run(substituted, substituted).returncode, 0)
        result = run(substituted, substituted, plan=plan)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["all_declared_rows_pair_exactly"])
        expected = {"missing_identities": 1, "unplanned_identities": 1, "condition_mismatches": 1}
        self.assertEqual(report["planned_support"]["pre"], expected)
        self.assertEqual(report["planned_support"]["post"], expected)
        self.assertEqual(report["planned_support"]["exact_planned_pairs"], 1)
        self.assertEqual(run(plan, plan, plan=plan).returncode, 0)
        self.assertEqual(run(plan, plan, plan="alias").returncode, 2)

    def test_shared_identity_does_not_establish_forward_clock_order(self):
        keys = [("chip", 7, i, "ep", "cond") for i in range(4)]
        pre = [(*key, "clock", "a", 1, 3) for key in keys]
        post = [(*key, "clock", epoch, lo, hi) for key, (epoch, lo, hi) in zip(keys, [
            ("a", 4, 5), ("a", 3, 8), ("a", 0, 0), ("b", 4, 5),
        ])]
        header = (*HEADER, "clock", "epoch", "earliest_tick", "latest_tick")
        result = run(pre, post, header, timed=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["all_declared_rows_pair_exactly"])
        self.assertEqual(report["declared_pair_timing_support"], {
            "strictly_forward": 1, "strictly_reversed": 1, "order_unresolved": 1,
            "unshared_clock_or_epoch": 1,
        })
        self.assertEqual(run(pre[:1], post[:1], header, timed=True).returncode, 0)
        self.assertEqual(run(pre[:1], [(*post[0][:-1], 1)], header, timed=True).returncode, 2)

    def test_forward_order_is_not_a_declared_delay_window(self):
        keys = [("chip", 7, i, "ep", "cond") for i in range(5)]
        pre = [(*key, "clock", "a", 10, 11) for key in keys]
        post = [(*key, "clock", epoch, lo, hi) for key, (epoch, lo, hi) in zip(keys, [
            ("a", 16, 17), ("a", 13, 14), ("a", 19, 20), ("a", 15, 16), ("b", 16, 17),
        ])]
        header = (*HEADER, "clock", "epoch", "earliest_tick", "latest_tick")
        band = ("--declared-delay-ticks", "5", "7")
        got = run(pre, post, header, timed=True, extra=band)
        self.assertEqual(got.returncode, 1, got.stderr)
        self.assertEqual(json.loads(got.stdout)["declared_pair_delay_support"], {
            "within_window": 1, "below_window": 1, "above_window": 1,
            "partially_overlaps_window": 1, "unresolved_clock_or_order": 1,
        })
        self.assertEqual(run(pre[:1], post[:1], header, timed=True, extra=band).returncode, 0)
        self.assertEqual(run(pre[:1], post[:1], header, timed=True,
                             extra=(band[0], "7", "5")).returncode, 2)
        self.assertEqual(run(keys, keys, extra=band).returncode, 2)


    def test_physical_delay_uses_separate_exact_rates_and_preserves_denominator(self):
        header = (*HEADER, "clock", "epoch", "earliest_tick", "latest_tick")
        keys = [("chip", 7, i, "ep", "cond") for i in range(4)]
        clocks = ("slow", "fast", "odd", "unlisted")
        pre = [(*key, clock, "epoch", 0, 0) for key, clock in zip(keys, clocks)]
        post = [(*key, clock, "epoch", lo, hi) for key, clock, lo, hi in zip(
            keys, clocks, (2, 4, 1, 2), (2, 4, 1, 2))]
        rates = [("slow", "epoch", 2), ("fast", "epoch", 4), ("odd", "epoch", 3)]
        band = ("--declared-delay-ns", "333333333", "1000000000")
        got = run(pre, post, header, timed=True, rates=rates, extra=band)
        self.assertEqual(got.returncode, 1, got.stderr)
        out = json.loads(got.stdout)
        self.assertEqual(out["exact_declared_identity_condition_pairs"], 4)
        self.assertEqual(out["declared_pair_delay_ns_support"]["within_window"], 3)
        self.assertEqual(out["declared_pair_delay_ns_support"]["missing_declared_clock_rate"], 1)
        self.assertNotIn("unlisted", got.stdout)
        self.assertEqual(run(pre[:3], post[:3], header, timed=True, rates=rates,
                             extra=band).returncode, 0)
        got = run(pre[2:3], post[2:3], header, timed=True, rates=rates,
                  extra=(band[0], "1", "333333333"))
        self.assertEqual(json.loads(got.stdout)["declared_pair_delay_ns_support"]["above_window"], 1)

    def test_physical_delay_manifest_contract_fails_closed(self):
        header = (*HEADER, "clock", "epoch", "earliest_tick", "latest_tick")
        row = ("chip", 7, 2, "ep", "cond", "clock", "epoch")
        pre, post = [(*row, 0, 0)], [(*row, 1, 1)]
        rate = ("clock", "epoch", 1)
        band = ("--declared-delay-ns", "1", "1000000000")
        for rates, extra in ((None, band), ([rate], ()), ([], band),
                             ([rate, rate], band), ([("clock", "epoch", 0)], band),
                             ([rate], (*band, "--declared-delay-ticks", "1", "2"))):
            got = run(pre, post, header, timed=True, rates=rates, extra=extra)
            self.assertEqual(got.returncode, 2, got.stderr)
            self.assertFalse(got.stdout)


    def test_calibrated_rate_range_both_extremes_are_required(self):
        header = (*HEADER, "clock", "epoch", "earliest_tick", "latest_tick")
        keys = [("chip", 7, i, "ep", "cond") for i in range(7)]
        clocks = ("bounded", "bounded", "bounded", "bounded", "exact", "missing", "bounded")
        pre = [(*key, clock, "epoch", 1, 2) for key, clock in zip(keys, clocks)]
        post = [(*key, clock, epoch, lo, hi) for key, clock, (epoch, lo, hi) in zip(keys, clocks, [
            ("epoch", 6, 7),   # 1 to 3 seconds, both closed boundaries
            ("epoch", 5, 7),   # 0.75 to 3 seconds, nominal 1 to 2 would pass
            ("epoch", 3, 3),   # 0.25 to 1 seconds, touches lower boundary
            ("epoch", 15, 15), # 3.25 to 7 seconds, wholly too late
            ("epoch", 6, 7),   # exact rate 3: 4/3 to 2 seconds
            ("epoch", 6, 7),   # missing calibrated rate must not remove the pair
            ("other", 6, 7),   # even two declared rates cannot align different epochs
        ])]
        bounds = [("bounded", "epoch", 2, 4), ("exact", "epoch", 3, 3),
                  ("bounded", "other", 2, 4)]
        band = ("--declared-delay-ns", "1000000000", "3000000000")
        got = run(pre, post, header, timed=True, extra=band, rate_bounds=bounds)
        self.assertEqual(got.returncode, 1, got.stderr)
        report = json.loads(got.stdout)
        self.assertEqual(report["declared_clock_rate_model"], "bounded_over_capture_interval")
        self.assertEqual(report["exact_declared_identity_condition_pairs"], 7)
        self.assertEqual(report["declared_pair_delay_ns_support"], {
            "within_window": 2, "below_window": 0, "above_window": 1,
            "partially_overlaps_window": 2, "unresolved_clock_or_order": 1,
            "missing_declared_clock_rate": 1,
        })
        self.assertNotIn("bounded,epoch", got.stdout)
        self.assertIs(report["physical_pairing_verified"], False)
        self.assertEqual(run(pre[:1], post[:1], header, timed=True,
                             extra=band, rate_bounds=bounds).returncode, 0)
        nominal = run(pre[1:2], post[1:2], header, timed=True, extra=band,
                      rates=[("bounded", "epoch", 3)])
        self.assertEqual(nominal.returncode, 0, nominal.stderr)
        self.assertNotIn("declared_clock_rate_model", json.loads(nominal.stdout))

    def test_calibrated_rate_bounds_manifest_contract_fails_closed(self):
        header = (*HEADER, "clock", "epoch", "earliest_tick", "latest_tick")
        base = ("chip", 7, 2, "ep", "cond", "clock", "epoch")
        pre, post = [(*base, 0, 0)], [(*base, 1, 1)]
        band = ("--declared-delay-ns", "1", "1000000000")
        bounds = [("clock", "epoch", 1, 2)]
        for entries, extra, rates in (
            (bounds, (), None),
            (bounds, band, [("clock", "epoch", 1)]),
            ([], band, None),
            (bounds * 2, band, None),
            ([("clock", "epoch", 2, 1)], band, None),
            ([("clock", "epoch", 0, 1)], band, None),
            ([("clock", "epoch", "1.0", 2)], band, None),
            ("alias", band, None),
        ):
            with self.subTest(entries=entries, extra=extra, rates=rates):
                got = run(pre, post, header, timed=True, extra=extra, rates=rates, rate_bounds=entries)
                self.assertEqual(got.returncode, 2, got.stderr)
                self.assertFalse(got.stdout)

    def test_calibrated_clock_range_boundary_does_not_round_through_float(self):
        header = (*HEADER, "clock", "epoch", "earliest_tick", "latest_tick")
        key = ("chip", 7, 2, "ep", "cond", "clock", "epoch")
        exact_ns = 2**53 + 1
        pre = [(*key, 0, 0)]
        post = [(*key, exact_ns, exact_ns)]
        bounds = [("clock", "epoch", 1_000_000_000, 1_000_000_000)]
        band = ("--declared-delay-ns", str(exact_ns), str(exact_ns))
        got = run(pre, post, header, timed=True, extra=band, rate_bounds=bounds)
        self.assertEqual(got.returncode, 0, got.stderr)
        got = run(pre, post, header, timed=True, extra=(
            band[0], str(exact_ns - 1), str(exact_ns - 1)), rate_bounds=bounds)
        self.assertEqual(got.returncode, 1, got.stderr)
        self.assertEqual(json.loads(got.stdout)["declared_pair_delay_ns_support"]["above_window"], 1)
