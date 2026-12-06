"""Finite controls for the externally pinned first-observed-marker audit."""

from copy import deepcopy
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools import audit_observed_marker_precedence as app


NAMES = ("r0", "r1", "r2", "r3")
SCOPE, SOURCE = "a"*64, "b"*64
TOOL = Path(app.__file__).resolve()


def fixture(bins=(0, 0, 1, 1), marks=(1, 2, 0, 0), edges=()):
    return [
        dict(context_sha256=SCOPE, precedence_source_sha256=SOURCE,
             strictly_ordered_bins=True, row_bins=dict(zip(NAMES, bins))),
        dict(context_sha256=SCOPE, marker_bits=dict(zip(NAMES, marks))),
        dict(context_sha256=SCOPE, precedence_source_sha256=SOURCE,
             edges=[list(x) for x in edges]),
    ]


def pin(obj):
    raw = json.dumps(obj).encode()
    return raw, sha256(raw).hexdigest()


def audit(inputs):
    return app.audit(*(v for obj in inputs for v in pin(obj)))


def naive(marks, order):
    a = next(i for i, row in enumerate(order) if marks[row] in (1, 3))
    b = next(i for i, row in enumerate(order) if marks[row] in (2, 3))
    return "A_FIRST" if a < b else "B_FIRST" if a > b else "SAME_ROW"


class TestObservedPrecedence(unittest.TestCase):
    def test_equal_time_no_order_and_declared_anchor(self):
        raw = fixture()
        self.assertEqual(audit(raw)["possible_classes"], ["A_FIRST", "B_FIRST"])
        for x, y, want in [("r0", "r1", "A_FIRST"), ("r1", "r0", "B_FIRST")]:
            out = audit(fixture(edges=[(x, y)]))
            self.assertEqual((out["status"], out["certified_class"]), ("PASS", want))
            self.assertEqual(out["possible_first_row_witness"], {want: x})
        out = audit(fixture(marks=(3, 3, 2, 1)))
        self.assertEqual(out["certified_class"], "SAME_ROW")

    def test_no_surrogate_order_from_serialization_and_transitive_unmarked_rows(self):
        raw = fixture(bins=(0, 0, 0, 1), marks=(1, 0, 2, 3),
                      edges=[("r2", "r1"), ("r1", "r0")])
        want = audit(raw)
        self.assertEqual(want["certified_class"], "B_FIRST")
        raw[0]["row_bins"] = dict(reversed(list(raw[0]["row_bins"].items())))
        raw[1]["marker_bits"] = dict(reversed(list(raw[1]["marker_bits"].items())))
        raw[2]["edges"].reverse()
        actual = audit(raw)
        for key in ("certified_class", "possible_classes", "possible_first_row_witness"):
            self.assertEqual(actual[key], want[key])

    def test_holds_on_unverified_association_or_later_contradiction(self):
        options = [
            (fixture(marks=(1, 0, 0, 0)), "MISSING_MARKER"),
            (fixture(edges=[("r2", "r3"), ("r3", "r2")]), "CYCLIC_PRECEDENCE"),
            (fixture(edges=[("r3", "r0")]), "CONTRADICTS_STRICT_BIN_ORDER"),
            (fixture(edges=[("r0", "new")]), "FROZEN_ROW_ROSTER_MISMATCH"),
            (fixture(edges=[("r0", "r0")]), "CYCLIC_PRECEDENCE"),
        ]
        base = fixture()
        missing = deepcopy(base)
        missing[1]["marker_bits"].pop("r3")
        options.append((missing, "FROZEN_ROW_ROSTER_MISMATCH"))
        stale = deepcopy(base)
        stale[2]["precedence_source_sha256"] = "c"*64
        options.append((stale, "FROZEN_CONTEXT_OR_SOURCE_MISMATCH"))
        for x, why in options:
            with self.subTest(why=why):
                result = audit(x)
                self.assertEqual((result["status"], result["reason"]), ("HOLD", why))
                self.assertNotIn("certified_class", result)

    def test_refuses_unpinned_and_malformed_inputs(self):
        raw = fixture()
        pins = [v for x in raw for v in pin(x)]
        pins[3] = "c"*64
        with self.assertRaisesRegex(ValueError, "pinned"):
            app.audit(*pins)
        pins[3] = pins[1]
        with self.assertRaisesRegex(ValueError, "independent"):
            app.audit(*pins)
        raw[0]["strictly_ordered_bins"] = 1
        with self.assertRaisesRegex(ValueError, "explicitly"):
            audit(raw)
        raw = fixture(marks=(True, 1, 2, 3))
        with self.assertRaisesRegex(ValueError, "invalid marker bits"):
            audit(raw)
        raw = fixture(edges=[("r0","r1")]*2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(raw)

    def test_exhaustive_cases_against_linear_extensions(self):
        universe = list(permutations(NAMES))
        edges = [(a, b) for i, a in enumerate(NAMES) for b in NAMES[i+1:]]
        configurations = 0
        for bins in ((0,0,0,0), (0,0,1,1)):
            row_bin = dict(zip(NAMES, bins))
            for flag in product((False, True), repeat=6):
                selected = [p for i,p in enumerate(edges) if flag[i]]
                legal = [order for order in universe if
                         [row_bin[k] for k in order] == sorted(bins) and
                         all(order.index(a) < order.index(b) for a,b in selected)]
                self.assertTrue(legal)
                for marks in product(range(4), repeat=4):
                    got = audit(fixture(bins, marks, selected))
                    if not any(m&1 for m in marks) or not any(m&2 for m in marks):
                        self.assertEqual(got["reason"], "MISSING_MARKER")
                    else:
                        want = {naive(dict(zip(NAMES, marks)), o) for o in legal}
                        self.assertEqual(set(got["possible_classes"]), want)
                        self.assertEqual(got["status"], "PASS" if len(want) == 1 else "HOLD")
                    configurations += 1
        self.assertEqual(configurations, 32_768)

    def test_cli_distinct_pins_pass_hold_invalid(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp)/role for role in ("plan","markers","precedence")]
            for want, x in [(0, fixture(edges=[("r0", "r1")])), (1, fixture()), (2, fixture())]:
                cmd = [sys.executable, str(TOOL), *map(str, paths)]
                for role, path, obj in zip(("plan","markers","precedence"), paths, x):
                    raw, sha = pin(obj)
                    path.write_bytes(raw)
                    cmd.extend(["--"+role+"-sha256", sha if want != 2 else "d"*64])
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, want, proc.stderr)
                if want != 2:
                    self.assertEqual(json.loads(proc.stdout)["status"], ["PASS","HOLD"][want])


if __name__ == "__main__":
    unittest.main()
