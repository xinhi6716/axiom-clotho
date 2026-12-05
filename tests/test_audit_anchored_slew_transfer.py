import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_anchored_slew_transfer import MODEL, METRIC, audit

SCOPE = {"coordinate_id": "slope-v1", "setup_id": "passive-a", "reference_plane_id": "plane-a"}


def observation(k, x, lo, hi):
    return {"capture_id": k, "x": x, "bias": [lo, hi]}


def freeze(anchors=None):
    return {"model": MODEL, "metric": METRIC, "scope": SCOPE.copy(), "lipschitz": 1,
            "anchors": [observation("start", 0, 0, 0)] if anchors is None else anchors}


def evaluation(held=(), a=1, b=2):
    return {"scope": SCOPE.copy(), "held": list(held), "target_a": a, "target_b": b}


class AnchoredSlewTest(unittest.TestCase):
    def test_sharp_coupled_not_cartesian_and_no_refit(self):
        expected = {"target_a": ["-1", "1"], "target_b": ["-2", "2"],
                    "target_b_minus_a": ["-1", "1"]}
        self.assertEqual(audit(freeze(), evaluation())["anchor_only_support"], expected)
        h = [observation("held", 1, 1, 1)]
        out = audit(freeze(), evaluation(h))
        self.assertEqual(out["anchor_only_support"], expected)
        self.assertEqual(out["status"], "HELD_COMPATIBLE_NOT_VALIDATED")
        self.assertTrue(out["held_jointly_compatible"])
        self.assertEqual(audit(freeze(), evaluation(a=1, b=1))["anchor_only_support"]
                         ["target_b_minus_a"], ["0", "0"])

    def test_each_held_can_pass_while_jointly_impossible(self):
        h = [observation("h1", 1, 1, 1), observation("h2", "11/10", "-11/10", "-11/10")]
        out = audit(freeze(), evaluation(h))
        self.assertTrue(all(row["compatible_individually"] for row in out["held"]))
        self.assertFalse(out["held_jointly_compatible"])
        self.assertEqual(out["status"], "HOLD_HELD_CONTRADICTION")

    def test_off_grid_frozen_bias_falsifier(self):
        anchors = [observation(str(x), x, "-1/16", "1/16") for x in (-1, 0, 1)]
        out = audit(freeze(anchors), evaluation([observation("held", "1/2", "11/16", "13/16")]))
        self.assertEqual(out["held"][0]["anchor_support"], ["-9/16", "9/16"])
        self.assertFalse(out["held"][0]["compatible_individually"])

    def test_direct_world_enumeration(self):
        ranges = ((-1, -1), (-1, 0), (0, 1), (1, 1))
        path = [w for w in itertools.product(range(-3, 4), repeat=4)
                if all(abs(x-y) <= 1 for x, y in zip(w, w[1:]))]
        for l, r in itertools.product(ranges, repeat=2):
            values = [w[2]-w[1] for w in path if l[0] <= w[0] <= l[1] and r[0] <= w[3] <= r[1]]
            f = freeze([observation("l", 0, *l), observation("r", 3, *r)])
            out = audit(f, evaluation())["anchor_only_support"]["target_b_minus_a"]
            self.assertEqual(out, [str(min(values)), str(max(values))])

    def test_validate_frozen_and_scopes(self):
        for frozen, want in (
                ({**freeze(), "metric": "euclidean"}, "metric"),
                ({**freeze(), "lipschitz": -1}, "nonnegative"),
                (freeze([]), "inconsistent"),
                (freeze([observation("a", 0, -1, -1), observation("b", 0, 1, 1)]), "inconsistent")):
            with self.subTest(want=want), self.assertRaisesRegex(ValueError, want):
                audit(frozen, evaluation())
        with self.assertRaisesRegex(ValueError, "distinct"):
            audit(freeze(), evaluation([observation("start", 1, 1, 1)]))
        e = evaluation()
        e["scope"]["reference_plane_id"] = "plane-b"
        with self.assertRaisesRegex(ValueError, "scope"):
            audit(freeze(), e)

    def test_frozen_held_plan_preserves_denominator_and_coordinates(self):
        h1, h2 = observation("h1", 1, 1, 1), observation("h2", "11/10", "-11/10", "-11/10")
        f = {**freeze(), "held_plan": [{"capture_id": h["capture_id"], "x": h["x"]}
                                     for h in (h1, h2)]}
        partial = audit(f, evaluation([h1]))
        self.assertTrue(partial["held_jointly_compatible"])  # Observed subset only.
        self.assertEqual(partial["status"], "HOLD_HELD_PLAN_INCOMPLETE")
        self.assertEqual(partial["held_plan"],
                         {"expected": 2, "observed": 1, "missing_capture_ids": ["h2"]})
        self.assertEqual(audit(f, evaluation([h1, h2]))["status"], "HOLD_HELD_CONTRADICTION")
        self.assertEqual(audit(f, evaluation([h1, {**h2, "bias": [1, 1]}]))["status"],
                         "HELD_COMPATIBLE_NOT_VALIDATED")
        for changed in ({**h1, "capture_id": "unplanned"}, {**h1, "x": "9/10"}):
            with self.assertRaisesRegex(ValueError, "differs from frozen"):
                audit(f, evaluation([changed]))
        for bad_plan in ([], [f["held_plan"][0]] * 2, [{"capture_id": "start", "x": 0}]):
            with self.assertRaisesRegex(ValueError, "frozen held plan"):
                audit({**f, "held_plan": bad_plan}, evaluation())

    def test_cli_binds_both_receipts(self):
        tool = Path(__file__).resolve().parents[1] / "tools" / "audit_anchored_slew_transfer.py"
        with tempfile.TemporaryDirectory() as tmp:
            fp, ep = (Path(tmp) / name for name in ("freeze.json", "evaluation.json"))
            raw = [json.dumps(obj).encode() for obj in
                   (freeze(), evaluation([observation("h", 1, 1, 1)]))]
            for path, data in zip((fp, ep), raw):
                path.write_bytes(data)
            pins = [hashlib.sha256(data).hexdigest() for data in raw]
            cmd = [sys.executable, str(tool), str(fp), str(ep),
                   "--frozen-sha256", pins[0], "--evaluation-sha256", pins[1]]
            good = subprocess.run(cmd, capture_output=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            strict = subprocess.run(cmd + ["--require-held-plan"], capture_output=True)
            self.assertEqual(strict.returncode, 1, strict.stderr)
            self.assertEqual(json.loads(strict.stdout)["status"], "HOLD_FROZEN_HELD_PLAN_MISSING")
            frozen = {**freeze(), "held_plan": [{"capture_id": "h", "x": 1},
                                                {"capture_id": "omitted", "x": 2}]}
            updated = json.dumps(frozen).encode()
            fp.write_bytes(updated)
            incomplete = subprocess.run(cmd[:-3] + [hashlib.sha256(updated).hexdigest()] + cmd[-2:],
                                        capture_output=True)
            self.assertEqual(incomplete.returncode, 1, incomplete.stderr)
            self.assertEqual(json.loads(incomplete.stdout)["status"], "HOLD_HELD_PLAN_INCOMPLETE")
            fp.write_bytes(raw[0])
            for p, original in zip((fp, ep), raw):
                p.write_bytes(original + b" ")
                bad = subprocess.run(cmd, capture_output=True)
                self.assertEqual(bad.returncode, 2)
                self.assertEqual(bad.stdout, b"")
                p.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
