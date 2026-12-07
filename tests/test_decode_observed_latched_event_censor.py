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
