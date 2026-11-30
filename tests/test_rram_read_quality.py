from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.preflight_rram_read_quality import aperture_elapsed_status


class ReadQualityTest(unittest.TestCase):
    def run_audit(self, plan, measured, *, profiles=False, apertures=None, windows=None, ordered=False,
                  elapsed=None):
        with tempfile.TemporaryDirectory() as directory:
            plan_path, reads_path = (Path(directory) / name for name in ("plan.csv", "reads.csv"))
            suffix = ",profile" if profiles else ""
            plan_path.write_text("pair,expected_range" + suffix + "\n" + plan)
            reads_path.write_text("pair,role,status,range" + suffix + "\n" + measured)
            header = "pair,role,clock,epoch,start_tick,end_tick"
            options = []
            for name, content, tail in (("apertures", apertures, ""), ("status-windows", windows, ",status")):
                if content is not None:
                    path = Path(directory) / (name + ".csv")
                    path.write_text(header + tail + "\n" + content)
                    options.extend(("--" + name, str(path)))
            return subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1] /
                 "tools/preflight_rram_read_quality.py"), "--plan", str(plan_path),
                 "--quality", str(reads_path), *(["--require-profile"] if profiles else []),
                 *(["--require-ordered-apertures"] if ordered else []),
                 *(["--aperture-elapsed-band-ticks", *elapsed] if elapsed is not None else []),
                 *options], text=True, capture_output=True)

    def test_fixed_denominator_and_nonexclusive_flags(self):
        got = self.run_audit(
            "A,R1\nB,R1\nC,R1\nD,R1\nE,R1\n",
            "A,late,settled,R1\nA,early,settled,R1\n"
            "B,early,compliance,R1\nB,late,overrange,R2\n"
            "C,early,unknown,unknown\n"
            "D,early,settling,R2\nD,late,settling,R2\n",
        )
        self.assertEqual(got.returncode, 1, got.stderr)
        self.assertEqual(json.loads(got.stdout), {
            "planned_pairs": 5, "pairs_matching_status_and_range": 1,
            "pairs_by_reason_nonexclusive": {
                "missing_read": 2, "unknown_status": 1, "compliance": 1, "overrange": 1,
                "settling": 1, "unknown_range": 1, "unexpected_range": 2, "range_changed": 1,
            },
        })

    def test_clean_pair_and_invalid_substitutions(self):
        plan = "A,R1\n"
        clean = "A,early,settled,R1\nA,late,settled,R1\n"
        self.assertEqual(self.run_audit(plan, clean).returncode, 0)
        for log in (clean + "A,late,settled,R1\n", clean.replace("A,late", "B,late"),
                    clean.replace("settled", "range-is-fine"),
                    clean.replace("A,late,settled,R1", "A,late,settled,R1,0.002")):
            with self.subTest(log=log):
                got = self.run_audit(plan, log)
                self.assertEqual(got.returncode, 2)
                self.assertEqual(got.stdout, "")

    def test_cooccurring_status_bits_count_once_per_pair(self):
        plan = "A,R1\nB,R1\n"
        evidence = ("A,early,compliance+overrange,R1\n"
                    "A,late,settling+compliance,R1\n"
                    "B,early,settled,R1\nB,late,settled,R1\n")
        report = self.run_audit(plan, evidence)
        self.assertEqual(report.returncode, 1, report.stderr)
        counts = json.loads(report.stdout)
        self.assertEqual(counts["pairs_matching_status_and_range"], 1)
        reasons = counts["pairs_by_reason_nonexclusive"]
        self.assertEqual([reasons[key] for key in ("compliance", "overrange", "settling")],
                         [1, 1, 1])
        for invalid in ("settled+compliance", "unknown+compliance", "compliance+compliance", "overrange+"):
            bad = evidence.replace("compliance+overrange", invalid)
            self.assertEqual(self.run_audit(plan, bad).returncode, 2)

    def test_matching_range_and_status_do_not_prove_read_profile(self):
        plan = "A,R1,fast\nB,R1,fast\nC,R1,fast\nD,R1,fast\n"
        trace = ("A,early,settled,R1,fast\nA,late,settled,R1,fast\n"
                 "B,early,settled,R1,fast\nB,late,settled,R1,slow\n"
                 "C,early,settled,R1,UNKNOWN\nC,late,settled,R1,fast\n"
                 "D,early,settled,R1,fast\n")
        got = self.run_audit(plan, trace, profiles=True)
        self.assertEqual(got.returncode, 1, got.stderr)
        report = json.loads(got.stdout)
        self.assertEqual(report["pairs_matching_status_and_range"], 3)
        self.assertEqual(report["pairs_matching_status_range_and_profile"], 1)
        self.assertEqual(report["pairs_by_profile_status"],
                         {"complete": 1, "missing_read": 1, "unknown_profile": 1, "different_profile": 1})
        self.assertNotIn("slow", got.stdout)
        self.assertEqual(self.run_audit("A,R1,fast\n", "".join(trace.splitlines(True)[:2]),
                                        profiles=True).returncode, 0)

    def test_native_apertures_expose_point_status_false_passes(self):
        plan = "".join(f"{key},R1\n" for key in "ABCDEFG")
        reads = "".join(f"{key},{role},settled,R1\n" for key in "ABCDEFG" for role in ("early", "late"))
        apertures = "".join(f"{key},{role},clk,e,10,20\n" for key in "ABCDEFG"
                            for role in ("early", "late") if (key, role) != ("E", "late"))
        windows = "".join(f"{key},early,clk,e,10,20,settled\n" for key in "ABCDEFG")
        windows += (
            "A,late,clk,e,15,21,settled\nA,late,clk,e,9,15,settled\n"
            "A,late,clk,e,20,21,overrange\n"  # right-only contact ignored
            "B,late,clk,e,10,12,settled\nB,late,clk,e,12,13,overrange+compliance\n"
            "B,late,clk,e,13,20,settled\n"
            "C,late,clk,e,10,14,settled\nC,late,clk,e,15,20,settled\n"
            "D,late,clk,old,10,20,settled\n"
            "E,late,clk,e,10,20,settled\n"
            "F,late,clk,e,10,16,settled\nF,late,clk,e,14,20,unknown\n"
            "G,late,clk,e,10,20,settled\n"
        )
        self.assertEqual(self.run_audit(plan, reads).returncode, 0)
        got = self.run_audit(plan, reads, apertures=apertures, windows=windows)
        self.assertEqual(got.returncode, 1, got.stderr)
        report = json.loads(got.stdout)
        self.assertEqual(report["planned_pairs"], 7)
        self.assertEqual(report["pairs_matching_status_and_range"], 7)
        self.assertEqual(report["pairs_matching_with_full_aperture_status"], 2)
        self.assertEqual(report["pairs_by_aperture_reason_nonexclusive"], {
            "missing_aperture": 1, "incompatible_timebase": 1, "unobserved_aperture": 2,
            "overlapping_status_windows": 1, "unknown_status": 1, "compliance": 1,
            "overrange": 1, "settling": 0,
        })
        self.assertNotIn("clk", got.stdout)
        self.assertNotIn("old", got.stdout)

    def test_aperture_ticks_preserve_large_exact_boundary_and_profile_checks(self):
        a = 2**53 + 1
        apertures = (f"P,early,clk,e,{a},{a+2}\nP,late,clk,e,{a+4},{a+7}\n")
        windows = (f"P,early,clk,e,{a-1},{a+1},settled\n"
                   f"P,early,clk,e,{a+1},{a+2},settled\n"
                   f"P,late,clk,e,{a+4},{a+7},settled\n")
        plan = "P,R1,p\n"
        reads = "P,early,settled,R1,p\nP,late,settled,R1,p\n"
        for read, windows_row, code in (
            (reads, windows, 0),
            (reads.replace("late,settled,R1,p", "late,settled,R1,other"), windows, 1),
            (reads, windows.replace(f"{a+1},{a+2}", f"{a+2},{a+3}"), 1),
        ):
            got = self.run_audit(plan, read, profiles=True, apertures=apertures, windows=windows_row)
            self.assertEqual(got.returncode, code, got.stderr)
            self.assertEqual(json.loads(got.stdout)["pairs_matching_with_full_aperture_status"], 1-code)

    def test_aperture_inputs_fail_closed_without_emitting_partial_report(self):
        plan = "P,R1\n"
        reads = "P,early,settled,R1\nP,late,settled,R1\n"
        ap = "P,early,clock,e,10,20\nP,late,clock,e,10,20\n"
        win = "P,early,clock,e,10,20,settled\nP,late,clock,e,10,20,settled\n"
        for apertures, windows in ((ap, None), (None, win), (ap + ap, win),
                                   (ap.replace(",10,20", ",10,10"), win),
                                   (ap.replace(",10,20", ",+10,20"), win),
                                   (ap.replace(",clock,", ",UNKNOWN,"), win),
                                   (ap, win.replace("P,early", "Q,early")),
                                   (ap, win.replace("settled", "unknown+compliance"))):
            with self.subTest(apertures=apertures, windows=windows):
                got = self.run_audit(plan, reads, apertures=apertures, windows=windows)
                self.assertEqual((got.returncode, got.stdout), (2, ""))


    def test_ordered_aperture_gate_distinguishes_native_timing_from_coverage(self):
        a = 2**53 + 1
        fixtures = {
            "touch": (("c", "e", a, a+2), ("c", "e", a+2, a+4)),
            "gap": (("c", "e", a, a+2), ("c", "e", a+3, a+5)),
            "overlap": (("c", "e", a, a+2), ("c", "e", a+1, a+4)),
            "duplicate": (("c", "e", a, a+2), ("c", "e", a, a+2)),
            "reverse": (("c", "e", a+2, a+4), ("c", "e", a, a+2)),
            "other_clock": (("c", "e", a, a+2), ("d", "e", a+2, a+4)),
            "other_epoch": (("c", "e", a, a+2), ("c", "old", a+2, a+4)),
            "missing": (("c", "e", a, a+2), None),
            "fault": (("c", "e", a, a+2), ("c", "e", a+2, a+4)),
            "profile": (("c", "e", a, a+2), ("c", "e", a+2, a+4)),
        }
        plan, reads, apertures, windows = [], [], [], []
        for key, timing in fixtures.items():
            plan.append(f"{key},R1,fast\n")
            for role, stamp in zip(("early", "late"), timing):
                profile = "slow" if key == "profile" and role == "late" else "fast"
                reads.append(f"{key},{role},settled,R1,{profile}\n")
                if stamp is None:
                    continue
                clock, epoch, start, end = stamp
                row = f"{key},{role},{clock},{epoch},{start},{end}"
                apertures.append(row + "\n")
                status = "overrange" if key == "fault" and role == "late" else "settled"
                windows.append(row + f",{status}\n")
        inputs = {"profiles": True, "apertures": "".join(reversed(apertures)),
                  "windows": "".join(windows)}
        prior = self.run_audit("".join(plan), "".join(reads), **inputs)
        got = self.run_audit("".join(plan), "".join(reads), ordered=True, **inputs)
        self.assertEqual(got.returncode, 1, got.stderr)
        report = json.loads(got.stdout)
        self.assertEqual(report.pop("pairs_by_aperture_order"), {
            "ordered_nonoverlapping": 4, "missing_aperture": 1,
            "incomparable_aperture_timebases": 2, "reversed_order": 1,
            "overlapping_apertures": 2,
        })
        self.assertEqual(report.pop("pairs_matching_with_ordered_aperture_status"), 2)
        self.assertEqual(report["pairs_matching_with_full_aperture_status"], 7)
        self.assertEqual(report, json.loads(prior.stdout))
        self.assertNotIn(str(a), got.stdout)
        self.assertNotIn("other_epoch", got.stdout)

    def test_ordered_aperture_gate_exit_status_and_dependency(self):
        plan = "P,R1\n"
        reads = "P,early,settled,R1\nP,late,settled,R1\n"
        for late, expected in (("20,21", 0), ("19,21", 1)):
            early_row = "P,early,c,e,10,20"
            late_row = "P,late,c,e," + late
            apertures = f"{early_row}\n{late_row}\n"
            windows = f"{early_row},settled\n{late_row},settled\n"
            self.assertEqual(self.run_audit(plan, reads, apertures=apertures, windows=windows).returncode, 0)
            result = self.run_audit(plan, reads, apertures=apertures, windows=windows, ordered=True)
            self.assertEqual(result.returncode, expected, result.stderr)
        missed = self.run_audit(plan, reads, ordered=True)
        self.assertEqual((missed.returncode, missed.stdout), (2, ""))
        self.assertIn("requires --apertures and --status-windows", missed.stderr)


    def test_elapsed_gate_exposes_chronology_counterexample_and_preserves_denominator(self):
        origin = 2**53 + 1
        roster = {
            "in": (0, 5, 105, 110, "c"),
            "ambiguous": (0, 10, 105, 115, "c"),  # effective age spans (95, 115)
            "open-edge": (0, 4, 90, 100, "c"),  # age 100 not attainable
            "out": (0, 5, 120, 125, "c"),
            "missing": (0, 5, None, None, "c"),
            "different": (0, 5, 105, 110, "d"),
            "fault": (0, 5, 105, 110, "c"),
        }
        plan, measured, apertures, windows = [], [], [], []
        for pair, (a, b, c, d, late_clock) in roster.items():
            plan.append(f"{pair},R1\n")
            for role, clock, start, end in (("early", "c", a, b), ("late", late_clock, c, d)):
                measured.append(f"{pair},{role},settled,R1\n")
                if start is not None:
                    row = f"{pair},{role},{clock},e,{origin+start},{origin+end}"
                    apertures.append(row + "\n")
                    status = "overrange" if pair == "fault" and role == "late" else "settled"
                    windows.append(row + f",{status}\n")
        args = ("".join(plan), "".join(measured))
        kwargs = dict(apertures="".join(apertures), windows="".join(windows), ordered=True)
        chronology = self.run_audit(*args, **kwargs)
        elapsed = self.run_audit(*args, **kwargs, elapsed=("100", "110"))
        report = json.loads(elapsed.stdout)
        self.assertEqual(elapsed.returncode, 1)
        self.assertEqual(report["planned_pairs"], len(roster))
        self.assertEqual(report.pop("pairs_matching_within_elapsed_aperture_status"), 1)
        self.assertEqual(report.pop("pairs_by_aperture_elapsed_band"), {
            "within_band": 2, "outside_band": 2, "ambiguous_band": 1,
            "missing_aperture": 1, "incomparable_aperture_timebases": 1,
        })
        self.assertEqual(report["pairs_matching_with_ordered_aperture_status"], 4)
        self.assertEqual(report, json.loads(chronology.stdout))
        self.assertNotIn(str(origin), elapsed.stdout)

    def test_elapsed_gate_exit_and_fail_closed(self):
        plan = "P,R1\n"
        reads = "P,early,settled,R1\nP,late,settled,R1\n"
        rows = ("P,early,c,e,0,5", "P,late,c,e,105,110")
        sidecars = dict(apertures="".join(row+"\n" for row in rows),
                        windows="".join(row+",settled\n" for row in rows))
        self.assertEqual(self.run_audit(plan, reads, **sidecars, elapsed=("100", "110")).returncode, 0)
        self.assertEqual(self.run_audit(plan, reads, **sidecars, elapsed=("101", "110")).returncode, 1)
        for options in ({"elapsed": ("0", "10")},
                        {**sidecars, "elapsed": ("110", "109")},
                        {**sidecars, "elapsed": ("0.5", "120")},
                        {**sidecars, "elapsed": ("0", str(10**19))}):
            cp = self.run_audit(plan, reads, **options)
            self.assertEqual((cp.returncode, cp.stdout), (2, ""))

    def test_elapsed_classification_matches_pairwise_half_tick_enumeration(self):
        apertures = [(a, b) for a in range(5) for b in range(a+1, 6)]
        bands = [(a, b) for a in range(7) for b in range(a, 7)]
        source = ("clk", "epoch")
        for (a, b), (c, d) in product(apertures, repeat=2):
            # All endpoints of the symbolic difference set are integral.
            # Half-tick resolution observes both any boundary and any open slab.
            differences = {late - early for early in range(2*a, 2*b)
                           for late in range(2*c, 2*d)}
            for lo, hi in bands:
                observations = {2*lo <= diff <= 2*hi for diff in differences}
                want = "within_band" if observations == {True} else (
                    "outside_band" if observations == {False} else "ambiguous_band")
                got = aperture_elapsed_status((source, a, b), (source, c, d), (lo, hi))
                self.assertEqual(got, want, (a, b, c, d, lo, hi))
