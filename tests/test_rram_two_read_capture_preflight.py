import csv
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_two_read_capture.py"
FIELDS = ("addr", "i", "timept", "time", "after_write", "after_relax", "extra")


def group(address=0, elapsed="1.0000", reverse=True):
    return [[address, i, 1, elapsed, 2 + i, 17 - i if reverse else 2 + i, "unused"]
            for i in range(16)]


def capture(path, rows, fields=FIELDS):
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows((fields, *rows))


def cli(*args):
    return subprocess.run([sys.executable, str(TOOL), *args],
                          capture_output=True, text=True, check=False)


class TwoReadCapturePreflight(unittest.TestCase):
    def test_complete_interleaved_groups_keep_raw_pairs_and_capture_namespaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / part for part in ("a.csv", "b.csv"))
            rows = group(0) + group(1, "0.999999999999999", False)
            rows[0][3] = "1"
            random.Random(27).shuffle(rows)
            capture(a, rows)
            capture(b, group(0, "1.01", False))
            result = cli("--capture", "c1", "chip1", str(a), "--capture", "c1", "chip2", str(b))
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["captures"], [
                {"capture_id": "c1", "chip_id": "chip1", "complete_address_groups": 2,
                 "native_paired_rows": 32, "same_row_persistence_abs_error_sum_adc_codes": 128},
                {"capture_id": "c1", "chip_id": "chip2", "complete_address_groups": 1,
                 "native_paired_rows": 16, "same_row_persistence_abs_error_sum_adc_codes": 0},
            ])
            for key in ("verified_nominal_zero_timestamp", "native_100ks_endpoint", "retention_gate_eligible"):
                self.assertIs(report[key], False)

    def test_frozen_address_range_rejects_gaps_omissions_and_wrong_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            bind = ("--capture", "c", "chip", str(path))
            exact = ("--expected-address-range", "2", "4")
            for addresses in ((2, 4), (2, 3), (2, 3, 5), (2, 3, 4, 5)):
                with self.subTest(addresses=addresses):
                    capture(path, [row for a in addresses for row in group(a)])
                    self.assertEqual(cli(*bind).returncode, 0)
                    rejected = cli(*bind, *exact)
                    self.assertEqual(rejected.returncode, 2)
                    self.assertFalse(rejected.stdout)
                    self.assertIn("frozen address range", rejected.stderr)
            capture(path, group(4) + group(2) + group(3))
            accepted = cli(*bind, *exact)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            report = json.loads(accepted.stdout)
            self.assertEqual(report["matched_declared_address_range"], [2, 4])
            self.assertIs(report["physical_capture_independence_verified"], False)
            for bad in (("4", "2"), ("0", "1000000000"), ("+2", "4")):
                rejected = cli(*bind, "--expected-address-range", *bad)
                self.assertEqual(rejected.returncode, 2)
                self.assertIn("expected address range", rejected.stderr)
            huge = cli(*bind, "--expected-address-range", "0", "999999999")
            self.assertEqual(huge.returncode, 2)
            self.assertIn("frozen address range", huge.stderr)

    def test_missing_duplicate_conflicting_or_invalid_lane_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            for column, value, diagnostic in (
                (1, "01", "duplicate native address/lane"), (1, 16, "lanes 0"),
                (3, "1.00000000000000000000001", "do not share one elapsed time"),
                (3, "0.98", "strictly between"), (3, "1.02", "strictly between"),
                (3, "NaN", "strictly between"), (2, "0", "nominal timepoint 1"),
                (4, "65", "ADC codes"), (5, "1", "ADC codes"),
            ):
                with self.subTest(column=column, value=value):
                    rows = group()
                    rows[0][column] = value
                    capture(path, rows)
                    result = cli("--capture", "c", "chip", str(path))
                    self.assertEqual(result.returncode, 2)
                    self.assertFalse(result.stdout)
                    self.assertIn(diagnostic, result.stderr)
            for rows in ([], group()[:-1]):
                capture(path, rows)
                result = cli("--capture", "c", "chip", str(path))
                self.assertEqual(result.returncode, 2)
                self.assertIn("complete 16-lane", result.stderr)
            capture(path, group(), FIELDS[:-1] + ("addr",))
            self.assertIn("distinct header", cli("--capture", "c", "chip", str(path)).stderr)

    def test_cannot_reuse_one_capture_path_under_another_chip_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, alias = (Path(tmp) / part for part in ("raw.csv", "alias.csv"))
            capture(raw, group())
            alias.hardlink_to(raw)
            first = ("--capture", "one", "chipA", str(raw))
            for binding, diagnostic in (
                (("one", "chipA", str(alias)), "duplicate capture/chip"),
                (("two", "chipB", str(alias)), "same input file"),
            ):
                result = cli(*first, "--capture", *binding)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)
                self.assertIn(diagnostic, result.stderr)


    def test_distinct_inodes_with_exact_copied_payload_do_not_support_two_chips(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, copy = (Path(tmp) / part for part in ("raw.csv", "copy.csv"))
            capture(raw, group())
            copy.write_bytes(raw.read_bytes())
            self.assertNotEqual(raw.stat().st_ino, copy.stat().st_ino)
            args = ("--capture", "one", "chipA", str(raw), "--capture", "two", "chipB", str(copy))
            rejected = cli(*args)
            self.assertEqual(rejected.returncode, 2)
            self.assertFalse(rejected.stdout)
            self.assertIn("byte-identical capture payloads", rejected.stderr)
            self.assertNotIn(str(raw), rejected.stderr)

            # Identical coarse time and error summaries do not mean identical payload.
            rows = group()
            for row in rows:
                row[4] += 1
                row[5] += 1
            capture(copy, rows)
            accepted = cli(*args)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            reports = json.loads(accepted.stdout)["captures"]
            self.assertEqual([r["same_row_persistence_abs_error_sum_adc_codes"] for r in reports],
                             [128, 128])


    def test_reformatted_observable_copy_and_exact_elapsed_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, changed = (Path(tmp) / part for part in ("a.csv", "b.csv"))
            elapsed = "1.00000000000000000000000000001"
            rows = group(1, elapsed)
            capture(original, rows)
            # Reorder both axes, use a different newline/quoting, pad integer
            # fields and elapsed values, and relabel non-observable metadata.
            def rewrite(candidate):
                with changed.open("w", newline="", encoding="utf-8-sig") as stream:
                    writer = csv.writer(stream, quoting=csv.QUOTE_ALL, lineterminator="\n")
                    writer.writerow(FIELDS[::-1])
                    for addr, lane, t, time, initial, final, _ in reversed(candidate):
                        writer.writerow(["another metadata", f"0{final}", f"0{initial}",
                                         f"0{time}0", f"0{t}", f"0{lane}", f"0{addr}"])

            args = ("--capture", "captureA", "chipA", str(original),
                    "--capture", "captureB", "chipB", str(changed))
            rewrite(rows)
            self.assertNotEqual(original.read_bytes(), changed.read_bytes())
            rejected = cli(*args)
            self.assertEqual(rejected.returncode, 2)
            self.assertFalse(rejected.stdout)
            self.assertIn("identical required capture observables", rejected.stderr)
            self.assertNotIn(elapsed, rejected.stderr)

            rewrite(group(1, "1.00000000000000000000000000002"))
            accepted = cli(*args)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            self.assertIs(json.loads(accepted.stdout)["physical_capture_independence_verified"], False)
            # Even with equal error summary and elapsed time, swapping the two
            # ADC vectors at each lane changes the ordered observable.
            swapped = [[a, lane, t, time, final, start, extra]
                       for a, lane, t, time, start, final, extra in rows]
            rewrite(swapped)
            self.assertEqual(cli(*args).returncode, 0)

    def test_sparse_capture_plans_detect_equal_count_substitutions_per_chip(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("a.csv", "b.csv"))
            capture(a, group(7) + group(11))
            capture(b, group(7) + group(12))
            args = ("--capture", "a", "chipA", str(a), "--capture", "b", "chipB", str(b))
            before = cli(*args)
            a_plan = ("--expected-addresses", "a", "chipA", "11,007")
            b_plan = ("--expected-addresses", "b", "chipB", "7,12")
            checked = cli(*args, *a_plan, *b_plan)
            self.assertEqual((before.returncode, checked.returncode), (0, 0))
            self.assertEqual(json.loads(checked.stdout), json.loads(before.stdout))
            for extra, error in (
                ((*a_plan, "--expected-addresses", "b", "chipB", "7,11"), "frozen sparse address plan"),
                (a_plan, "must cover exactly"),
                ((*a_plan, *b_plan, "--expected-address-range", "7", "12"), "not allowed with"),
                ((*a_plan, "--expected-addresses", "b", "chipB", "07,7"), "duplicate address"),
            ):
                bad = cli(*args, *extra)
                self.assertEqual(bad.returncode, 2)
                self.assertFalse(bad.stdout)
                self.assertIn(error, bad.stderr)

    def test_adc_profile_reuse_keeps_address_lane_and_read_direction_but_ignores_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = (Path(tmp) / name for name in ("a.csv", "b.csv", "c.csv"))
            capture(a, group(7) + group(11))
            modified = group(11, "1.005")
            modified[0][5] = 18
            capture(b, list(reversed(group(7, "1.01"))) + modified + group(12))
            swapped = [[addr, lane, nominal, elapsed, final, initial, extra]
                       for addr, lane, nominal, elapsed, initial, final, extra in group(7, "0.99")]
            capture(c, swapped + group(99))
            args = ("--capture", "a", "chip1", str(a), "--capture", "b", "chip1", str(b),
                    "--capture", "c", "chip2", str(c))
            default = cli(*args)
            checked = cli(*args, "--diagnose-adc-profile-reuse")
            self.assertEqual((default.returncode, checked.returncode), (0, 0), checked.stderr)
            actual = json.loads(checked.stdout)
            diagnostic = actual.pop("adc_profile_reuse")
            self.assertEqual(actual, json.loads(default.stdout))
            self.assertEqual(diagnostic["comparable_address_groups"], 5)
            self.assertEqual(diagnostic["repeated_address_profile_keys"], 1)
            self.assertEqual(diagnostic["address_groups_in_repeated_profiles"], 2)
            self.assertEqual(diagnostic["addresses_with_repeated_profiles"], 1)
            self.assertNotIn("chip1", json.dumps(diagnostic))
            self.assertIs(actual["retention_gate_eligible"], False)

    def test_adc_profile_reuse_does_not_relax_existing_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("a.csv", "b.csv"))
            capture(a, group(7))
            capture(b, list(reversed(group(7, "1"))))
            checked = cli("--capture", "a", "chip1", str(a), "--capture", "b", "chip2", str(b),
                          "--diagnose-adc-profile-reuse")
            self.assertEqual(checked.returncode, 2)
            self.assertFalse(checked.stdout)
            self.assertIn("identical required capture observables", checked.stderr)

    def test_cross_capture_cross_address_reuse_is_not_the_address_local_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("a.csv", "b.csv"))
            capture(a, group(7) + group(11) + group(20, reverse=False) + group(21, reverse=False))
            swapped = [[addr, lane, nominal, elapsed, final, initial, extra]
                       for addr, lane, nominal, elapsed, initial, final, extra in group(23, "0.99")]
            capture(b, list(reversed(group(13, "1.01"))) + swapped)
            args = ("--capture", "a", "chipX", str(a), "--capture", "b", "chipY", str(b),
                    "--diagnose-adc-profile-reuse")
            prior = cli(*args)
            checked = cli(*args, "--diagnose-adc-address-relabel")
            self.assertEqual((prior.returncode, checked.returncode), (0, 0), checked.stderr)
            original, now = json.loads(prior.stdout), json.loads(checked.stdout)
            cross = now.pop("adc_address_relabel")
            self.assertEqual(now, original)
            self.assertEqual(original["adc_profile_reuse"]["repeated_address_profile_keys"], 0)
            self.assertEqual(cross["matched_ordered_profiles"], 1)
            self.assertEqual(cross["matched_cross_capture_cross_address_pairs"], 2)
            self.assertEqual(cross["address_groups_with_a_cross_capture_cross_address_match"], 3)
            self.assertNotIn("chipX", json.dumps(cross))
            self.assertIs(original["physical_capture_independence_verified"], False)

    def test_cross_address_reuse_excludes_same_capture_and_same_address_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("a.csv", "b.csv"))
            capture(a, group(7) + group(11))
            capture(b, group(7, "1.01"))
            args = ("--capture", "a", "same", str(a), "--capture", "b", "same", str(b),
                    "--diagnose-adc-address-relabel")
            result = cli(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            cross = json.loads(result.stdout)["adc_address_relabel"]
            self.assertEqual(cross["matched_ordered_profiles"], 1)
            self.assertEqual(cross["matched_cross_capture_cross_address_pairs"], 1)
            self.assertEqual(cross["address_groups_with_a_cross_capture_cross_address_match"], 2)


    def test_cross_address_opportunities_compare_all_profiles_and_unequal_capture_sizes(self):
        cases = (
            # No cross-capture pairs, despite internal profile recurrence.
            (((7, True), (11, True)),),
            # Cross-capture pairs exist, but share one numerical address.
            (((7, True),), ((7, False),)),
            # Some pairs can be compared, but each compares unlike profiles.
            (((7, True),), ((11, False),)),
            # One group has no partner, despite other groups in its capture having one.
            (((7, True), (11, True), (12, False)), ((7, True),)),
            # Shared addresses, repeated profiles, mixed composition and varied capture sizes.
            (((7, True), (11, True), (12, False)),
             ((7, True), (13, False)),
             ((7, False), (11, True), (14, False), (15, True)),
             ((11, True),)),
        )
        for roster in cases:
            with self.subTest(roster=roster), tempfile.TemporaryDirectory() as tmp:
                args = []
                flattened = []
                for step, specs in enumerate(roster):
                    path = Path(tmp) / f"capture{step}.csv"
                    elapsed = f"1.00{step}"
                    capture(path, [row for address, profile in specs
                                   for row in group(address, elapsed, profile)])
                    chip = f"chip{step % 2}"
                    args.extend(("--capture", f"capture{step}", chip, str(path)))
                    flattened.extend((step, address, profile, chip) for address, profile in specs)
                result = cli(*args, "--diagnose-adc-address-relabel")
                self.assertEqual(result.returncode, 0, result.stderr)
                reported = json.loads(result.stdout)["adc_address_relabel"]
                opportunities = [(a, b) for a, b in combinations(flattened, 2)
                                 if a[0] != b[0] and a[1] != b[1]]
                matches = [(a, b) for a, b in opportunities if a[2] == b[2]]
                self.assertEqual(reported["eligible_cross_capture_cross_address_pairs"], len(opportunities))
                self.assertEqual(reported["address_groups_with_a_cross_capture_cross_address_opportunity"],
                                 len({item for pair in opportunities for item in pair}))
                self.assertEqual(reported["matched_cross_capture_cross_address_pairs"], len(matches))
                strata = reported["pairs_by_declared_chip_relation"]
                self.assertEqual(set(strata), {"same_declared_chip", "different_declared_chips"})
                for name, same in (("same_declared_chip", True), ("different_declared_chips", False)):
                    self.assertEqual(strata[name], {
                        "eligible_pairs": sum((a[3] == b[3]) == same for a, b in opportunities),
                        "matched_pairs": sum((a[3] == b[3]) == same for a, b in matches),
                    })
                self.assertIn("not verified physical identity", reported["interpretation"])
                self.assertEqual(reported["address_groups_with_a_cross_capture_cross_address_match"],
                                 len({item for pair in matches for item in pair}))

    def test_lane_permutation_counts_only_eligible_paired_multiset_matches(self):
        base = tuple((2 + i // 2, 20 + i // 2) for i in range(16))
        reverse = base[::-1]
        shifted_final = tuple((i[0], f[1]) for i, f in zip(base, base[6:] + base[:6]))
        swapped_direction = tuple((y, x) for x, y in base)
        self.assertEqual(sorted(y for _, y in base), sorted(y for _, y in shifted_final))
        roster = (
            {1: base, 2: reverse, 6: shifted_final},
            {1: reverse, 3: base, 6: swapped_direction},
            {1: shifted_final, 4: reverse, 5: shifted_final, 7: swapped_direction},
        )
        flat = [(capture, address, pairs) for capture, rows in enumerate(roster)
                for address, pairs in rows.items()]
        eligible = [(a, b) for a, b in combinations(flat, 2) if a[0] != b[0] and a[1] != b[1]]
        ordered = sum(a[2] == b[2] for a, b in eligible)
        unordered = sum(sorted(a[2]) == sorted(b[2]) for a, b in eligible)
        self.assertGreater(unordered, ordered)
        self.assertGreater(ordered, 0)
        with tempfile.TemporaryDirectory() as tmp:
            args = []
            for step, rows in enumerate(roster):
                path = Path(tmp) / f"capture{step}.csv"
                capture(path, [[address, lane, 1, f"1.00{step}", start, end, ""]
                               for address, pairs in rows.items()
                               for lane, (start, end) in enumerate(pairs)])
                args.extend(("--capture", f"private{step}", "same_chip", str(path)))
            baseline = cli(*args)
            audited = cli(*args, "--diagnose-adc-lane-permutation")
            combined = cli(*args, "--diagnose-adc-lane-permutation", "--diagnose-adc-address-relabel")
            self.assertEqual((baseline.returncode, audited.returncode, combined.returncode), (0, 0, 0),
                             (baseline.stderr, audited.stderr, combined.stderr))
            actual = json.loads(audited.stdout)
            diagnostic = actual.pop("adc_lane_permutation")
            self.assertEqual(actual, json.loads(baseline.stdout))
            self.assertEqual(diagnostic, json.loads(combined.stdout)["adc_lane_permutation"])
            self.assertEqual(ordered, json.loads(combined.stdout)["adc_address_relabel"][
                "matched_cross_capture_cross_address_pairs"])
            self.assertNotIn("private", json.dumps(diagnostic))
            self.assertNotIn("same_chip", json.dumps(diagnostic))
            self.assertIn("neither identifies a common lane mapping", diagnostic.pop("interpretation"))
            self.assertEqual(diagnostic, {
                "eligible_cross_capture_cross_address_pairs": len(eligible),
                "ordered_matching_pairs": ordered,
                "lane_multiset_matching_pairs": unordered,
                "lane_multiset_only_matching_pairs": unordered - ordered,
            })
