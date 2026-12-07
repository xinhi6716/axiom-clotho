from fractions import Fraction
from hashlib import sha256
from copy import deepcopy
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.decode_observed_latched_event_censor import decode


def plan(reads=(("a", ("1/10", "1/5")), ("b", ("1/3", "1/2")),
                ("c", ("3/4", "4/5")), ("end", (1, "11/10")))):
    return {"arm": "dwell", "administrative_end_s": 1,
            "reads": [{"read_id": rid, "aperture_s": list(interval)}
                      for rid, interval in reads]}


def receipt(**rows):
    return {"arm": "dwell", "rows": [{"read_id": rid, "flag": flag}
                                     for rid, flag in rows.items()]}


class LatchedEvent(unittest.TestCase):
    def test_joint_horizons_match_literal_single_event_worlds(self):
        for windows in (((0, 0), (1, 1), (2, 2), (3, 3)),
                        ((0, "1/3"), ("1/2", "3/4"), ("3/2", 2), (3, 4))):
            ids = ("a", "b", "c", "late")
            original = plan(tuple(zip(ids, windows)))
            for secondaries in (["1/2", 2], [2, 3], ["1/2", 2, 3], [2]):
                frozen = dict(original, secondary_horizons_s=secondaries)
                horizons = sorted(map(Fraction, [1, *secondaries]))
                landmarks = sorted({*horizons, *(Fraction(t) for w in windows for t in w)})
                atoms = sorted({*landmarks, *( (a+b)/2 for a,b in zip(landmarks,landmarks[1:]) ),
                               landmarks[-1]+1})
                for flags in itertools.product((True,False,None), repeat=4):
                    r = receipt(**dict(zip(ids, flags)))
                    got = decode(frozen, r)
                    joint = got.pop("joint_horizon_event_diagnostic")
                    self.assertEqual(got, decode(original,r))
                    self.assertEqual(joint["horizons_s"], list(map(str,horizons)))
                    if got["state"] == "CONTRADICTION":
                        self.assertEqual((joint["status"],joint["feasible_patterns"]),
                                         ("HOLD_CONTRADICTION",None))
                        self.assertIsNone(joint["finite_event_atoms"])
                        self.assertIsNone(joint["no_event_possible"])
                        continue
                    expected = []
                    for t in atoms:
                        if all(flag is None or (t<=Fraction(hi) if flag else t>Fraction(lo))
                               for flag,(lo,hi) in zip(flags,windows)):
                            labels = ["BEFORE_END" if t<h else "AT_END" if t==h else "AFTER_END"
                                      for h in horizons]
                            if labels not in expected:
                                expected.append(labels)
                    if True not in flags:
                        expected.append(["NO_EVENT_EVER"]*len(horizons))
                    self.assertEqual(joint["status"],"JOINT_SUPPORT")
                    self.assertEqual(joint["feasible_patterns"],expected)

                    finite = joint["finite_event_atoms"]
                    self.assertEqual(joint["no_event_possible"],True not in flags)
                    self.assertEqual([x["pattern"] for x in finite],
                                     [x for x in expected if x[0]!="NO_EVENT_EVER"])
                    for t in atoms:
                        actual = []
                        for a in finite:
                            lo = Fraction(a["lower_s"])
                            hi = None if a["upper_s"] is None else Fraction(a["upper_s"])
                            if (lo < t or lo == t and a["lower_inclusive"]) and (
                                    hi is None or t < hi or t == hi and a["upper_inclusive"]):
                                actual.append(a["pattern"])
                        labels = ["BEFORE_END" if t<h else "AT_END" if t==h else "AFTER_END"
                                  for h in horizons]
                        valid = all(flag is None or (t<=Fraction(hi) if flag else t>Fraction(lo))
                                    for flag,(lo,hi) in zip(flags,windows))
                        self.assertEqual(actual,[labels] if valid else [])

    def test_timed_joint_atoms_clip_at_captured_edges_without_no_result(self):
        p,r = self.timed(plan((("origin",(0,0)),("clear",(1,2)),
                               ("nominal",(3,3)),("first",(4,5)))),
                         receipt(origin=False,clear=False,nominal=None,first=True),
                         {"origin":[0,0],"clear":["3/2","7/4"],"nominal":None,
                          "first":["17/4","9/2"]})
        p.update(administrative_end_s=3,secondary_horizons_s=["3/2",4,5],
                 required_clear_origin_read_id="origin")
        key = "joint_horizon_event_diagnostic"
        def bounds(diag):
            return [(a["lower_s"],a["lower_inclusive"],a["upper_s"],a["upper_inclusive"])
                    for a in diag["finite_event_atoms"]]
        diag = decode(p,r)[key]
        self.assertEqual(bounds(diag),[("3/2",False,"3",False),("3",True,"3",True),
                                     ("3",False,"4",False),("4",True,"4",True),
                                     ("4",False,"9/2",True)])
        self.assertFalse(diag["no_event_possible"])
        r["rows"] = [row for row in r["rows"] if row["read_id"] != "first"]
        tail = decode(p,r)[key]
        self.assertEqual(bounds(tail)[:4],bounds(diag)[:4])
        self.assertEqual(bounds(tail)[-3:],[("4",False,"5",False),("5",True,"5",True),
                                          ("5",False,None,False)])
        self.assertTrue(tail["no_event_possible"])

    def test_joint_horizons_qualification_and_validation(self):
        p = plan((("clear",(0,0)),("late",(2,2))))
        binding = dict(program_episode_id="prog",capture_source_id="orig",elapsed_origin_id="clock")
        p.update(acquisition_binding=binding,required_clear_origin_read_id="clear",
                 secondary_horizons_s=["1/2",2])
        for row in p["reads"]:
            row["acquisition_id"] = row["read_id"]
        r = dict(receipt(clear=False,late=True),acquisition_binding=binding)
        for row,t in zip(r["rows"],(0,2)):
            row.update(acquisition_id=row["read_id"],elapsed_origin_id="clock",
                       captured_aperture_s=[t,t])
        out = decode(p,r)
        self.assertEqual(out["status"], "HOLD")
        self.assertIn(["AFTER_END","AFTER_END","AT_END"],
                      out["joint_horizon_event_diagnostic"]["feasible_patterns"])
        for t, status in (("clear","HOLD_UNQUALIFIED_BASELINE"),
                          ("late","HOLD_UNQUALIFIED_TIMING")):
            broken = deepcopy(r)
            next(row for row in broken["rows"] if row["read_id"] == t)["elapsed_origin_id"] = "other"
            out = decode(p,broken)
            self.assertEqual(out["status"],"HOLD")
            self.assertEqual(out["joint_horizon_event_diagnostic"]["status"],status)
            self.assertIsNone(out["joint_horizon_event_diagnostic"]["feasible_patterns"])
        for bad in ([],None,[0],[1],["1/2","2/4"],[3,2],[True],list(range(2,35))):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                decode(dict(p,secondary_horizons_s=bad),r)

    def test_left_and_interval_use_conservative_aperture_edges(self):
        left = decode(plan(), receipt(b=True))
        self.assertEqual((left["state"], left["lower_exclusive_s"],
                          left["upper_inclusive_s"]), ("LEFT", None, "1/2"))
        interval = decode(plan(), receipt(c=True, b=False, a=None))
        self.assertEqual((interval["state"], interval["lower_exclusive_s"],
                          interval["upper_inclusive_s"]), ("INTERVAL", "1/3", "4/5"))
        self.assertEqual([x["receipt_present"] for x in interval["reads"]],
                         [True, True, True, False])
        self.assertEqual([x["flag"] for x in interval["reads"]], [None, False, True, None])

    def test_terminal_aperture_and_future_read(self):
        r = decode(plan(), receipt(end=False))
        self.assertEqual((r["state"], r["lower_exclusive_s"]), ("RIGHT_ADMINISTRATIVE", "1"))
        r = decode(plan(), receipt(c=False, end=True))
        self.assertEqual((r["state"], r["lower_exclusive_s"]), ("UNRESOLVED", None))
        self.assertEqual((r["observed_lower_exclusive_s"], r["observed_upper_inclusive_s"]),
                         ("3/4", "11/10"))
        r = decode(plan((("b", ("2/3", "4/3")),)), receipt(b=False))
        self.assertEqual(r["state"], "UNRESOLVED")
        r = decode(plan((("b", (1, 1)),)), receipt(b=True))
        self.assertEqual((r["state"], r["upper_inclusive_s"]), ("LEFT", "1"))

    def test_future_negative_and_later_positive_do_not_change_censoring_time(self):
        p = plan((("a", ("6/5", "4/3")), ("b", (2, 2))))
        r = decode(p, receipt(b=True, a=False))
        self.assertEqual(r["state"], "RIGHT_ADMINISTRATIVE")
        self.assertEqual(r["lower_exclusive_s"], "1")
        self.assertEqual(r["observed_lower_exclusive_s"], "6/5")
        self.assertEqual(r["horizon_event_possibilities"], ["AFTER_END"])
        open_end = decode(p, receipt(a=False))
        self.assertEqual(open_end["state"], "RIGHT_ADMINISTRATIVE")
        self.assertEqual(open_end["horizon_event_possibilities"], ["AFTER_END", "NO_EVENT_EVER"])

    def test_horizon_is_an_inclusive_event_boundary_not_a_negative_read(self):
        p = plan((("left", ("1/2", "1/2")), ("at", (1, 1)), ("late", (2, 2))))
        for flags, want in (
            (dict(at=True), ["BEFORE_END", "AT_END"]),
            (dict(at=False), ["AFTER_END", "NO_EVENT_EVER"]),
            (dict(left=False, late=True), ["BEFORE_END", "AT_END", "AFTER_END"]),
            (dict(), ["BEFORE_END", "AT_END", "AFTER_END", "NO_EVENT_EVER"]),
        ):
            self.assertEqual(decode(p, receipt(**flags))["horizon_event_possibilities"], want)

    def test_contradiction_cannot_pass_even_after_horizon(self):
        r = decode(plan(), receipt(a=True, c=None, end=False))
        self.assertEqual((r["status"], r["state"], r["first_reversing_read"]),
                         ("HOLD", "CONTRADICTION", "end"))
        self.assertIsNone(r["observed_upper_inclusive_s"])

    def test_all_small_latched_flag_patterns(self):
        ids = ("a", "b", "c", "end")
        for flags in itertools.product([None, False, True], repeat=4):
            if any(x is True and y is False for x, y in itertools.combinations(flags, 2)):
                want = "CONTRADICTION"
            elif flags[-1] is False:
                want = "RIGHT_ADMINISTRATIVE"
            elif True not in flags[:3]:
                want = "UNRESOLVED"
            else:
                first = flags.index(True)
                want = "INTERVAL" if False in flags[:first] else "LEFT"
            self.assertEqual(decode(plan(), receipt(**dict(zip(ids, flags))))["state"], want)

    def test_fail_closed(self):
        for p, r in [
            (plan((("a", (0, 1)), ("b", (1, 2)))), receipt()),
            (plan((("a", (1, 0)),)), receipt()),
            (plan((("a", (0, 0)), ("a", (1, 1)))), receipt()),
            (plan(), receipt(a=1)),
            (plan(), receipt(unknown=False)),
            (plan(), dict(receipt(a=False), arm="other")),
            (plan(), {"arm": "dwell", "rows": receipt(a=False)["rows"] * 2}),
        ]:
            with self.assertRaises(ValueError):
                decode(p, r)

    def test_opt_in_frozen_episode_and_per_read_acquisition(self):
        p, r = plan(), receipt(b=False, c=True, end=None)
        binding = dict(program_episode_id="program-1", capture_source_id="original-capture")
        p["acquisition_binding"] = dict(binding)
        r["acquisition_binding"] = dict(binding)
        for row in p["reads"] + r["rows"]:
            row["acquisition_id"] = "original-" + row["read_id"]
        out = decode(p, r)
        self.assertEqual(out["state"], "INTERVAL")
        self.assertEqual(out["acquisition_binding"], binding)
        self.assertEqual([row["acquisition_id"] for row in out["reads"]],
                         ["original-a", "original-b", "original-c", "original-end"])
        self.assertEqual([row["receipt_present"] for row in out["reads"]],
                         [False, True, True, True])
        self.assertIsNone(out["reads"][-1]["flag"])
        for name in binding:
            stale = deepcopy(r)
            stale["acquisition_binding"][name] = "other-episode-or-source"
            with self.assertRaisesRegex(ValueError, "acquisition binding differs"):
                decode(p, stale)
        for idx in range(len(r["rows"])):
            retry = deepcopy(r)
            retry["rows"][idx]["acquisition_id"] = "retry"
            with self.assertRaisesRegex(ValueError, "does not match frozen acquisition"):
                decode(p, retry)
        duplicate = deepcopy(p)
        duplicate["reads"][0]["acquisition_id"] = "original-end"
        with self.assertRaisesRegex(ValueError, "acquisition IDs must be unique"):
            decode(duplicate, r)
        with self.assertRaises(ValueError):
            decode(p, receipt(b=False, c=True))
        with self.assertRaises(ValueError):
            decode(plan(), r)
        self.assertNotIn("acquisition_binding", decode(plan(), receipt(b=False, c=True)))

    def timed(self, p, r, apertures):
        for obj, key in ((p, "reads"), (r, "rows")):
            obj["acquisition_binding"] = {
                "program_episode_id": "program-1", "capture_source_id": "original",
                "elapsed_origin_id": "first-program-trigger"}
            for row in obj[key]:
                row["acquisition_id"] = "original-" + row["read_id"]
                if key == "rows":
                    row["elapsed_origin_id"] = "first-program-trigger"
                    row["captured_aperture_s"] = apertures[row["read_id"]]
        return p, r

    def test_captured_aperture_can_resolve_overlapping_horizon(self):
        ambiguous = (("edge", ("9/10", "11/10")),)
        for flag, window, state, field, bound in (
                (True, ["19/20", 1], "LEFT", "upper_inclusive_s", "1"),
                (False, [1, "21/20"], "RIGHT_ADMINISTRATIVE", "lower_exclusive_s", "1"),
                (True, ["19/20", "21/20"], "UNRESOLVED", "upper_inclusive_s", None),
                (False, ["19/20", "21/20"], "UNRESOLVED", "lower_exclusive_s", None)):
            p, r = self.timed(plan(ambiguous), receipt(edge=flag), {"edge": window})
            with self.subTest(flag=flag, window=window):
                out = decode(p, r)
                self.assertEqual((out["state"], out[field]), (state, bound))
                self.assertEqual(out["reads"][0]["aperture_s"], ["9/10", "11/10"])
                self.assertEqual(out["reads"][0]["captured_aperture_s"], list(map(str, window)))

    def test_identity_does_not_override_invalid_capture_timing(self):
        p, original = self.timed(plan(), receipt(b=False, c=True),
                                 {"b": ["2/5", "1/2"], "c": ["3/4", "4/5"]})
        self.assertEqual(decode(p, original)["lower_exclusive_s"], "2/5")
        for field, bad, issue in (
                ("elapsed_origin_id", "clock-epoch-after-reset", "ELAPSED_ORIGIN_MISMATCH"),
                ("captured_aperture_s", None, "CAPTURED_APERTURE_MISSING"),
                ("captured_aperture_s", ["7/10", "3/4"], "CAPTURED_APERTURE_OUTSIDE_FROZEN_READ"),
                ("captured_aperture_s", ["3/4", "11/10"], "CAPTURED_APERTURE_OUTSIDE_FROZEN_READ")):
            r = deepcopy(original)
            r["rows"][1][field] = bad
            out = decode(p, r)
            self.assertEqual((out["status"], out["state"], out["reason"]),
                             ("HOLD", "UNRESOLVED", "FROZEN_ELAPSED_TIMING_NOT_ESTABLISHED"))
            self.assertEqual(out["reads"][2]["timing_issue"], issue)
            self.assertTrue(out["reads"][2]["flag"])
            self.assertIsNone(out["observed_upper_inclusive_s"])
            self.assertIsNone(out["first_positive_read"])
        for bad in (["1", "3/4"], [True, "4/5"], ["-1/5", "3/4"], ["3/4"]):
            r = deepcopy(original)
            r["rows"][1]["captured_aperture_s"] = bad
            with self.assertRaises(ValueError):
                decode(p, r)

    def test_timing_quarantine_retains_exact_qualified_subset_not_a_primary_label(self):
        order = ("a", "b", "c", "d")
        times = dict(zip(order, (2, 4, 6, 8), strict=True))
        for flags in itertools.product((False, True, None), repeat=4):
            for mask in range(1, 16):
                p, r = self.timed(plan(tuple((k, (t, t)) for k, t in times.items())),
                                  receipt(**dict(zip(order, flags, strict=True))),
                                  {k: [t, t] for k, t in times.items()})
                p["administrative_end_s"] = 5  # Deliberately cuts through some bounds.
                quarantined = [k for i, k in enumerate(order) if mask & (1 << i)]
                good = {times[k]: flag for k, flag in zip(order, flags, strict=True)
                        if k not in quarantined and flag is not None}
                for row in r["rows"]:
                    if row["read_id"] in quarantined:
                        row["elapsed_origin_id"] = "other-origin"
                r["rows"].reverse()
                report = decode(p, r)
                fits = [e for e in range(10)
                        if all((e <= t) == flag for t, flag in good.items())]
                lo = (str(min(fits) - 1) if fits and False in good.values() else None)
                hi = (str(max(fits)) if fits and True in good.values() else None)
                status = ("CONTRADICTION" if not fits else "OBSERVED_BOUNDS" if good
                          else "NO_QUALIFIED_OBSERVED_FLAGS")
                # Include half steps to witness the open interval (4, 5).
                fits2 = [e for e in range(20)
                         if all((e <= 2*t) == flag for t, flag in good.items())]
                possibilities = None if not fits2 else [
                    label for label, realized in (
                        ("BEFORE_END", any(e < 10 for e in fits2)),
                        ("AT_END", 10 in fits2),
                        ("AFTER_END", any(e > 10 for e in fits2)),
                        ("NO_EVENT_EVER", not any(good.values())),
                    ) if realized]
                self.assertEqual(report["qualified_subset_diagnostic"], {
                    "status": status, "quarantined_read_ids": quarantined,
                    "lower_exclusive_s": lo, "upper_inclusive_s": hi,
                    "horizon_event_possibilities": possibilities})
                self.assertIsNone(report["horizon_event_possibilities"])
                self.assertEqual((report["status"], report["state"]), ("HOLD", "UNRESOLVED"))
                for key in ("lower_exclusive_s", "upper_inclusive_s",
                            "observed_lower_exclusive_s", "observed_upper_inclusive_s"):
                    self.assertIsNone(report[key])

    def test_quarantined_bounds_do_not_bypass_mandatory_clear_origin(self):
        for flag in (None, True, False):
            p, r = self.timed(plan((("origin", (0, 0)), ("middle", (1, 1)), ("end", (2, 2)))),
                              receipt(origin=flag, middle=False, end=True),
                              {"origin": [0, 0], "middle": None, "end": [2, 2]})
            p["required_clear_origin_read_id"] = "origin"
            got = decode(p, r)
            if flag is False:
                self.assertEqual(got["qualified_subset_diagnostic"], {
                    "status": "OBSERVED_BOUNDS", "quarantined_read_ids": ["middle"],
                    "lower_exclusive_s": "0", "upper_inclusive_s": "2",
                    "horizon_event_possibilities": ["BEFORE_END", "AT_END", "AFTER_END"]})
                r["rows"][0]["elapsed_origin_id"] = "wrong-origin"
                self.assertNotIn("qualified_subset_diagnostic", decode(p, r))
            else:
                self.assertNotIn("qualified_subset_diagnostic", got)
            self.assertIsNone(got["horizon_event_possibilities"])

    def test_exact_point_read_report_agrees_with_enumerated_latent_event_times(self):
        from fractions import Fraction as F
        possible_times = tuple(F(x, 100) for x in range(131))
        ids = ("early", "edge", "late")
        for edge, flags in itertools.product(("9/10", "1", "11/10"),
                                             itertools.product((None, False, True), repeat=3)):
            points = dict(zip(ids, ("1/2", edge, "6/5")))
            p, r = self.timed(
                plan((("early", ("1/2", "1/2")), ("edge", ("9/10", "11/10")),
                      ("late", ("6/5", "6/5")))),
                receipt(**dict(zip(ids, flags))),
                {rid: [at, at] if flag is not None else None
                 for (rid, at), flag in zip(points.items(), flags)})
            feasible = [t for t in possible_times if all(
                flag is None or ((t <= F(points[rid])) == flag)
                for rid, flag in zip(ids, flags))]
            out = decode(p, r)
            self.assertEqual(out["horizon_event_possibilities"], None if not feasible else [
                label for label, realized in (
                    ("BEFORE_END", any(t < 1 for t in feasible)),
                    ("AT_END", 1 in feasible),
                    ("AFTER_END", any(t > 1 for t in feasible)),
                    ("NO_EVENT_EVER", True not in flags),
                ) if realized])
            if not feasible:
                self.assertEqual(out["state"], "CONTRADICTION")
            elif all(t > 1 for t in feasible):
                self.assertEqual(out["state"], "RIGHT_ADMINISTRATIVE")
            elif all(t <= 1 for t in feasible):
                self.assertIn(out["state"], ("INTERVAL", "LEFT"))
            else:
                self.assertEqual(out["state"], "UNRESOLVED")

    def test_explicit_null_is_not_a_timing_assertion(self):
        p, r = self.timed(plan(), receipt(c=True, end=None),
                          {"c": ["3/4", "4/5"], "end": None})
        out = decode(p, r)
        self.assertEqual(out["state"], "LEFT")
        self.assertTrue(out["reads"][-1]["receipt_present"])
        self.assertIsNone(out["reads"][-1]["timing_issue"])

    def test_optional_clear_origin_distinguishes_episode_from_existing_latch(self):
        for flag, want in ((False, ("PASS", "INTERVAL", None)),
                           (True, ("HOLD", "UNRESOLVED", "ALREADY_LATCHED_AT_ORIGIN")),
                           (None, ("HOLD", "UNRESOLVED", "CLEAR_ORIGIN_NOT_OBSERVED")),
                           ("absent", ("HOLD", "UNRESOLVED", "CLEAR_ORIGIN_NOT_OBSERVED"))):
            with self.subTest(flag=flag):
                rows = {"later": True}
                if flag != "absent":
                    rows["reset"] = flag  # Receipt array order is not acquisition chronology.
                p, r = self.timed(plan((("reset", (0, 0)), ("later", ("1/3", "1/2")))),
                                  receipt(**rows), {"reset": None if flag is None else [0, 0],
                                                    "later": ["2/5", "1/2"]})
                legacy = decode(p, r)
                self.assertEqual(legacy["status"], "PASS")
                self.assertNotIn("required_clear_origin_read_id", legacy)
                p["required_clear_origin_read_id"] = "reset"
                qualified = decode(p, r)
                self.assertEqual((qualified["status"], qualified["state"], qualified["reason"]), want)
                self.assertEqual(qualified["required_clear_origin_read_id"], "reset")
                self.assertTrue(qualified["reads"][1]["flag"])
                if flag is False:
                    self.assertEqual((qualified["lower_exclusive_s"], qualified["upper_inclusive_s"]),
                                     ("0", "1/2"))
                else:
                    self.assertIsNone(qualified["upper_inclusive_s"])
                    self.assertIsNone(qualified["observed_upper_inclusive_s"])

    def test_clear_origin_binding_does_not_accept_near_zero_or_wrong_acquisition(self):
        origin = ("reset", (0, 0))
        later = ("later", ("1/3", "1/2"))
        p, r = self.timed(plan((origin, later)), receipt(reset=False, later=True),
                          {"reset": [0, 0], "later": ["2/5", "1/2"]})
        p["required_clear_origin_read_id"] = "reset"
        for field, value in (("elapsed_origin_id", "other"), ("captured_aperture_s", None),
                             ("captured_aperture_s", [0, "1/100"])):
            invalid = deepcopy(r)
            invalid["rows"][0][field] = value
            out = decode(p, invalid)
            self.assertEqual(out["reason"], "CLEAR_ORIGIN_TIMING_NOT_ESTABLISHED")
            self.assertFalse(out["reads"][0]["flag"])
            self.assertTrue(out["reads"][1]["flag"])
        invalid = deepcopy(r)
        invalid["rows"][0]["acquisition_id"] = "later-retry"
        with self.assertRaisesRegex(ValueError, "does not match frozen acquisition"):
            decode(p, invalid)
        for invalid in (dict(p, required_clear_origin_read_id="later"),
                        dict(p, required_clear_origin_read_id="unused"),
                        dict(p, reads=[dict(p["reads"][0], aperture_s=[0, "1/100"]), p["reads"][1]])):
            with self.assertRaisesRegex(ValueError, "timed read at elapsed zero"):
                decode(invalid, r)
        with self.assertRaisesRegex(ValueError, "timed read at elapsed zero"):
            decode(dict(plan((origin, later)), required_clear_origin_read_id="reset"), receipt())

    def test_remove_one_qualified_read_matches_literal_latent_event_worlds(self):
        absent = object()
        order = ("BEFORE_END", "AT_END", "AFTER_END", "NO_EVENT_EVER")
        times = dict(zero=0, a=Fraction(1,4), b=Fraction(1,2),
                     c=1, d=Fraction(3,2), e=2)
        points = tuple((rid, (str(time), str(time))) for rid, time in times.items())
        apertures = {rid: list(aperture) for rid, aperture in points}
        latent = [Fraction(i,8) for i in range(18)] + [None]

        def world_labels(observed):
            out = set()
            for event in latent:
                if all((event is not None and event <= times[rid]) is value
                       for rid, value in observed.items()):
                    out.add("NO_EVENT_EVER" if event is None else "BEFORE_END" if event < 1
                            else "AT_END" if event == 1 else "AFTER_END")
            return out

        for flags in itertools.product((True, False, None, absent), repeat=5):
            all_rows = dict(zero=False, **{rid: flag for rid, flag in
                            zip(tuple(times)[1:], flags, strict=True) if flag is not absent})
            observed = {rid: v for rid, v in all_rows.items() if v is not None}
            p, r = self.timed(plan(points), receipt(**all_rows), apertures)
            p["required_clear_origin_read_id"] = "zero"
            plain = decode(p,r)
            p["audit_one_qualified_read_removal"] = True
            actual = decode(p,r)
            diagnostic = actual.pop("one_qualified_read_removal_diagnostic")
            self.assertEqual(actual, plain)
            nominal = world_labels(observed)
            eligible = [rid for rid in observed if rid != "zero"]
            if not nominal:
                self.assertEqual(diagnostic["status"], "HOLD_CONTRADICTION")
                self.assertIsNone(diagnostic["horizon_event_possibilities"])
                continue
            if not eligible:
                self.assertEqual(diagnostic["status"], "HOLD_NO_ELIGIBLE_READ")
                self.assertEqual(diagnostic["eligible_read_count"], 0)
                self.assertIsNone(diagnostic["horizon_event_possibilities"])
                continue
            witnesses = {}
            for omitted in eligible:
                for category in world_labels({rid: v for rid, v in observed.items()
                                              if rid != omitted}) - nominal:
                    witnesses.setdefault(category, omitted)
            self.assertEqual(diagnostic, {
                "status": "WIDENED" if witnesses else "STABLE",
                "eligible_read_count": len(eligible),
                "horizon_event_possibilities": [k for k in order if k in nominal or k in witnesses],
                "new_category_read_witnesses": witnesses})

    def test_remove_one_opt_in_rejects_unbound_and_never_uses_quarantined_reads(self):
        points = (("zero", (0,0)), ("hit", (1,1)), ("later", (2,2)))
        p, r = self.timed(plan(points), receipt(zero=False,hit=True,later=True),
                          {name:list(aperture) for name,aperture in points})
        p.update(required_clear_origin_read_id="zero", audit_one_qualified_read_removal=True)
        assert decode(p, r)["state"] == "INTERVAL"
        for idx, reason in ((0, "HOLD_UNQUALIFIED_BASELINE"),
                            (2, "HOLD_UNQUALIFIED_TIMING")):
            bad = deepcopy(r)
            bad["rows"][idx]["elapsed_origin_id"]="wrong-origin"
            out=decode(p,bad)
            self.assertEqual(out["status"],"HOLD")
            self.assertEqual(out["one_qualified_read_removal_diagnostic"]["status"],reason)
            self.assertIsNone(out["one_qualified_read_removal_diagnostic"]["horizon_event_possibilities"])
        for value in (False, None, 1, "true"):
            with self.assertRaisesRegex(ValueError,"requires true"):
                decode(dict(p,audit_one_qualified_read_removal=value), r)
        with self.assertRaisesRegex(ValueError,"required clear origin"):
            decode({k:v for k,v in p.items() if k!="required_clear_origin_read_id"}, r)

    def test_cli_clear_origin_reports_positive_baseline_without_event_label(self):
        tool = Path(__file__).resolve().parents[1] / "tools/decode_observed_latched_event_censor.py"
        p, r = self.timed(plan((("reset", (0, 0)), ("later", (1, 1)))),
                          receipt(reset=True, later=True),
                          {"reset": [0, 0], "later": [1, 1]})
        p["required_clear_origin_read_id"] = "reset"
        with tempfile.TemporaryDirectory() as d:
            files = [Path(d) / x for x in ("plan.json", "receipt.json")]
            for file, obj in zip(files, (p, r)):
                file.write_text(json.dumps(obj))
            pins = [sha256(file.read_bytes()).hexdigest() for file in files]
            run = subprocess.run(
                [sys.executable, str(tool), *map(str, files),
                 "--expected-plan-sha256", pins[0], "--expected-receipt-sha256", pins[1]],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, run.stderr)
            out = json.loads(run.stdout)
            self.assertEqual(out["reason"], "ALREADY_LATCHED_AT_ORIGIN")
            self.assertIsNone(out["upper_inclusive_s"])
            self.assertEqual(out["plan_sha256"], pins[0])
            self.assertEqual(out["receipt_sha256"], pins[1])

    def test_cli_pins_and_hold_json(self):
        tool = Path(__file__).resolve().parents[1] / "tools/decode_observed_latched_event_censor.py"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            files = [root / x for x in ("plan.json", "receipt.json")]
            for file, obj in zip(files, (plan(), receipt(a=False))):
                file.write_text(json.dumps(obj))
            pins = [sha256(file.read_bytes()).hexdigest() for file in files]
            cmd = [sys.executable, str(tool), *map(str, files),
                   "--expected-plan-sha256", pins[0], "--expected-receipt-sha256", pins[1]]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertEqual(json.loads(run.stdout)["state"], "UNRESOLVED")
            run = subprocess.run(cmd[:-1] + ["0" * 64], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertEqual(run.stdout, "")

    def test_combined_joint_removal_literal_single_event_and_omissions(self):
        from fractions import Fraction as F
        key = "joint_horizon_one_qualified_read_removal_diagnostic"
        times = dict(origin=0,p=2,q=4,r=6,s=7)
        lands = [1,3,5,7]
        def worlds(used):
            patterns = []
            for t in [F(k,2) for k in range(17)]+[None]:
                if all((t is not None and t <= times[rid]) == flag
                       for rid,flag in used.items() if flag is not None):
                    p = ["NO_EVENT_EVER" if t is None else "BEFORE_END" if t < h
                         else "AT_END" if t == h else "AFTER_END" for h in lands]
                    if p not in patterns:
                        patterns.append(p)
            return patterns
        for states in itertools.product((True,False,None,"missing"),repeat=4):
            used = {"origin":False,**{k:v for k,v in zip(tuple(times)[1:],states)
                                      if v != "missing"}}
            p,r = self.timed(plan(tuple((k,(t,t)) for k,t in times.items())),
                             receipt(**used),{k:[t,t] for k,t in times.items()})
            p.update(administrative_end_s=3,secondary_horizons_s=[1,5,7],
                     required_clear_origin_read_id="origin",
                     audit_one_qualified_read_removal=True)
            r["rows"].reverse()
            report = decode(p,r)
            actual = report.pop(key)
            intact = worlds(used)
            eligible = [k for k in times if k!="origin" and used.get(k) is not None]
            self.assertEqual(actual["horizons_s"],["1","3","5","7"])
            if not intact or not eligible:
                self.assertEqual(actual["status"],"HOLD_CONTRADICTION" if not intact
                                 else "HOLD_NO_ELIGIBLE_READ")
                self.assertIsNone(actual["feasible_patterns"])
                self.assertEqual(actual["newly_feasible_pattern_witnesses"],[])
                continue
            new = {}
            for rid in eligible:
                for pat in worlds({k:v for k,v in used.items() if k!=rid}):
                    if pat not in intact:
                        new.setdefault(tuple(pat),rid)
            expected = [pat for pat in worlds({}) if pat in intact or tuple(pat) in new]
            self.assertEqual(actual["status"],"WIDENED" if new else "STABLE")
            self.assertEqual(actual["eligible_read_count"],len(eligible))
            self.assertEqual(actual["feasible_patterns"],expected)
            witnesses = actual["newly_feasible_pattern_witnesses"]
            self.assertEqual([(w["pattern"],w["omitted_read_id"]) for w in witnesses],
                [(patt,new[tuple(patt)]) for patt in expected if tuple(patt) in new])
            for w in witnesses:
                rid = w["omitted_read_id"]
                t = w["event_time_s"]
                if t is None:
                    self.assertEqual(w["event_kind"],"NO_EVENT_EVER")
                    labels = ["NO_EVENT_EVER"]*len(lands)
                else:
                    self.assertEqual(w["event_kind"],"FINITE_EVENT")
                    t = F(t)
                    self.assertGreaterEqual(t,0)
                    labels = ["BEFORE_END" if t < h else "AT_END" if t == h
                              else "AFTER_END" for h in lands]
                self.assertEqual(labels,w["pattern"])
                for k,flag in used.items():
                    if flag is not None:
                        self.assertEqual(t is not None and t <= times[k],
                                         flag if k != rid else not flag)
            del p["audit_one_qualified_read_removal"]
            report.pop("one_qualified_read_removal_diagnostic")
            self.assertEqual(report,decode(p,r))

    def test_bad_timing_or_bad_origin_prohibits_joint_removal_patterns(self):
        for bad in ("origin","late"):
            p,r = self.timed(plan((("origin",(0,0)),("late",(2,2)))),
                             receipt(origin=False,late=True),
                             {"origin":[0,0],"late":[2,2]})
            p.update(required_clear_origin_read_id="origin",
                     audit_one_qualified_read_removal=True,secondary_horizons_s=[2])
            next(x for x in r["rows"] if x["read_id"]==bad)["elapsed_origin_id"]="wrong"
            got=decode(p,r)
            diag=got["joint_horizon_one_qualified_read_removal_diagnostic"]
            self.assertEqual(got["status"],"HOLD")
            self.assertEqual(diag["status"],"HOLD_UNQUALIFIED_BASELINE" if bad=="origin"
                             else "HOLD_UNQUALIFIED_TIMING")
            self.assertIsNone(diag["feasible_patterns"])
