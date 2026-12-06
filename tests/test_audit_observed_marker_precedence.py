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


def timing_fixture(ticks=("2", "3"), delays=(("0", "2"), ("0", "2")), edges=()):
    inputs = fixture(bins=(0, 1, 0, 1), marks=(1, 0, 2, 0))
    inputs[0]["row_epochs"] = dict(zip(NAMES, ("x", "x", "y", "y")))
    if edges:
        inputs[0]["epoch_bridge_source_sha256"] = "c"*64
        inputs[2].update(epoch_bridge_source_sha256="c"*64, bridge_edges=[list(x) for x in edges])
    records = [{}, {}]
    for k, row in enumerate(("r0", "r2")):
        event = dict(acquisition_id="acq-"+row, route_id="route-"+row,
                     event_semantics="ACQUISITION_START")
        records[0][row] = {**event, "receipt_tick": ticks[k]}
        records[1][row] = {**event, "min_delay": delays[k][0], "max_delay": delays[k][1]}
    return inputs, [dict(context_sha256=SCOPE, host_clock="host-1", tick_unit="ns", endpoints=r)
                    for r in records]


def timed_bytes(inputs, records):
    host, hp = pin(records[0])
    latency, lp = pin(records[1])
    inputs[0]["latency_bridge"] = dict(endpoint_order=["r0", "r2"],
                                      host_receipts_sha256=hp, latency_bounds_sha256=lp)
    return [v for document in inputs for v in pin(document)], host, latency


def timed(inputs, records):
    args, host, latency = timed_bytes(inputs, records)
    return app.audit(*args, host_receipts_raw=host, latency_bounds_raw=latency)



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

    def test_epoch_reset_does_not_order_globally_and_anchor_orders_endpoints(self):
        raw = fixture(bins=(90, 100, 1, 2), marks=(1, 0, 2, 0))
        self.assertEqual(audit(raw)["certified_class"], "B_FIRST")
        raw[0]["row_epochs"] = dict(zip(NAMES, ("x", "x", "y", "y")))
        result = audit(raw)
        self.assertEqual(result["possible_classes"], ["A_FIRST", "B_FIRST"])
        self.assertNotIn("earliest_marked_bin", result)
        # The bridge r1→r2 orders both chains transitively.
        raw[0]["epoch_bridge_source_sha256"] = "c"*64
        raw[2].update(epoch_bridge_source_sha256="c"*64, bridge_edges=[["r1", "r2"]])
        self.assertEqual(audit(raw)["certified_class"], "A_FIRST")
        # A bridge between later endpoints does not order both early markers.
        raw[2]["bridge_edges"] = [["r1", "r3"]]
        self.assertEqual(audit(raw)["possible_classes"], ["A_FIRST", "B_FIRST"])
        raw[2]["bridge_edges"].append(["r3", "r0"])
        self.assertEqual(audit(raw)["reason"], "CYCLIC_PRECEDENCE")

    def test_epoch_roster_and_anchor_source_roles(self):
        raw = fixture()
        raw[0]["row_epochs"] = dict(zip(NAMES, ("x", "x", "y", "y")))
        raw[2]["edges"] = [["r0","r2"]]
        self.assertEqual(audit(raw)["reason"], "PRECEDENCE_EDGE_ROLE_MISMATCH")
        raw[2]["edges"] = []
        raw[0]["epoch_bridge_source_sha256"] = "c"*64
        with self.assertRaisesRegex(ValueError, "unexpected marker"):
            audit(raw)
        raw[2].update(epoch_bridge_source_sha256="d"*64, bridge_edges=[["r0", "r2"]])
        self.assertEqual(audit(raw)["reason"], "FROZEN_BRIDGE_SOURCE_MISMATCH")
        raw[2]["epoch_bridge_source_sha256"] = "c"*64
        raw[2]["bridge_edges"] = [["r0","r1"]]
        self.assertEqual(audit(raw)["reason"], "PRECEDENCE_EDGE_ROLE_MISMATCH")
        raw[2]["bridge_edges"] = [["r0","r2"]]
        raw[0]["row_epochs"].pop("r3")
        self.assertEqual(audit(raw)["reason"], "FROZEN_ROW_ROSTER_MISMATCH")

    def test_epoch_bridges_against_all_legal_permutations(self):
        universe = list(permutations(NAMES))
        # Each epoch declares an independent strict bin order. Include bridge
        # cycles, which may only emerge when composed with implicit bin edges.
        bridges = [("r0","r2"), ("r2","r0"), ("r1","r3"), ("r3","r1"),
                   ("r1","r2"), ("r3","r0")]
        checked = 0
        for flags in product((False, True), repeat=len(bridges)):
            selected = [p for p, on in zip(bridges, flags) if on]
            legal = [o for o in universe if all(o.index(a) < o.index(b)
                     for a, b in [("r0","r1"), ("r2","r3"), *selected])]
            for marks in product(range(4), repeat=4):
                raw = fixture(bins=(90, 100, 1, 2), marks=marks)
                raw[0].update(row_epochs=dict(zip(NAMES, ("x","x","y","y"))),
                              epoch_bridge_source_sha256="c"*64)
                raw[2].update(epoch_bridge_source_sha256="c"*64,
                              bridge_edges=[list(p) for p in selected])
                result = audit(raw)
                if not legal:
                    self.assertEqual(result["reason"], "CYCLIC_PRECEDENCE")
                elif not any(m&1 for m in marks) or not any(m&2 for m in marks):
                    self.assertEqual(result["reason"], "MISSING_MARKER")
                else:
                    want = {naive(dict(zip(NAMES, marks)), o) for o in legal}
                    self.assertEqual(set(result["possible_classes"]), want)
                    self.assertEqual(result["status"], "PASS" if len(want) == 1 else "HOLD")
                checked += 1
        self.assertEqual(checked, 16_384)

    def test_latency_bridge_exact_asymmetric_interval_and_reverse_sign(self):
        for ticks, delays, interval, label in (
                (("1/5", "9/10"), (("1/5", "2/5"), ("1/10", "3/5")), ["3/10", "1"], "A_FIRST"),
                (("9", "3"), (("0", "2"), ("1", "3")), ["-9", "-5"], "B_FIRST"),
                # Here receive order is B first but exact corrected order is A first.
                (("2", "1"), (("2", "2"), ("0", "0")), ["1", "1"], "A_FIRST")):
            with self.subTest(ticks=ticks):
                out = timed(*timing_fixture(ticks, delays))
                self.assertEqual(out["latency_bridge"]["acquisition_b_minus_a"], interval)
                self.assertEqual(out["certified_class"], label)

    def test_latency_bridge_zero_never_orders_or_merges_and_checks_conflicts(self):
        for d in (-2, 0, 2):
            out = timed(*timing_fixture(("10", str(10+d))))
            self.assertEqual(out["possible_classes"], ["A_FIRST", "B_FIRST"])
            self.assertIsNone(out["latency_bridge"]["strict_edge"])
        for ticks, delays, contrary, reason in (
                (("10", "8"), (("0", "2"), ("0", "2")), ("r0", "r2"), "CONTRADICTS_LATENCY_ENCLOSURE"),
                (("10", "12"), (("0", "2"), ("0", "2")), ("r2", "r0"), "CONTRADICTS_LATENCY_ENCLOSURE"),
                (("10", "10"), (("0", "0"), ("0", "0")), ("r0", "r2"), "CONTRADICTS_LATENCY_ENCLOSURE"),
                (("10", "13"), (("0", "2"), ("0", "2")), ("r2", "r0"), "CYCLIC_PRECEDENCE")):
            out = timed(*timing_fixture(ticks, delays, [contrary]))
            self.assertEqual((out["status"], out["reason"]), ("HOLD", reason))
        # Indirect r2→r3→r0 already implies the opposite of the weak certificate.
        out = timed(*timing_fixture(("10", "12"), edges=[("r3", "r0")]))
        self.assertEqual(out["reason"], "CONTRADICTS_LATENCY_ENCLOSURE")
        out = timed(*timing_fixture(("10", "13"), edges=[("r0", "r2")]))
        self.assertEqual(out["certified_class"], "A_FIRST")

    def test_latency_bridge_rejects_wrong_identity_domain_or_missing_bytes(self):
        a, r = timing_fixture()
        args, host, latency = timed_bytes(a, r)
        with self.assertRaisesRegex(ValueError, "both frozen"):
            app.audit(*args, host_receipts_raw=host)
        with self.assertRaisesRegex(ValueError, "externally pinned"):
            app.audit(*args, host_receipts_raw=host+b" ", latency_bounds_raw=latency)
        for attr, value in (("host_clock", "other"), ("tick_unit", "ms"), ("context_sha256", "d"*64)):
            a, r = timing_fixture()
            r[1][attr] = value
            self.assertEqual(timed(a, r)["reason"], "FROZEN_TIMING_DOMAIN_MISMATCH")
        for attr, value, what in (
                ("event_semantics", "OUTPUT_START", "acquisition start"),
                ("acquisition_id", "other", "acquisition/route"),
                ("route_id", "other", "acquisition/route"),
                ("min_delay", "-1", "nonnegative"),
                ("max_delay", "1e80", "exact timing numeral"),
                ("max_delay", 2.0, "exact timing numeral")):
            a, r = timing_fixture()
            r[1]["endpoints"]["r0"][attr] = value
            with self.assertRaisesRegex(ValueError, what):
                timed(a, r)
        a, r = timing_fixture()
        a[0]["row_epochs"]["r2"] = "x"
        self.assertEqual(timed(a, r)["reason"], "PRECEDENCE_EDGE_ROLE_MISMATCH")

    def test_latency_certificate_exhaustive_host_offset_and_delivery_delays(self):
        inferred = naive_wrong = naive_calls = 0
        for a, b, offset, ea, eb in product(range(5), range(5), range(3), range(3), range(3)):
            u, v = a+offset+ea, b+offset+eb
            out = timed(*timing_fixture((str(u), str(v))))
            lo, hi = map(app.Fraction, out["latency_bridge"]["acquisition_b_minus_a"])
            self.assertTrue(lo <= b-a <= hi)
            if out["certified_class"] is not None:
                inferred += 1
                self.assertEqual(out["certified_class"], "A_FIRST" if b > a else "B_FIRST")
                self.assertNotEqual(a, b)
            if u != v:
                naive_calls += 1
                naive_wrong += (v > u)-(v < u) != (b > a)-(b < a)
        self.assertEqual((inferred, naive_calls, naive_wrong), (198, 564, 114))

    def test_latency_certificate_cli(self):
        with TemporaryDirectory() as tmp:
            a, r = timing_fixture(("0", "3"))
            args, host, latency = timed_bytes(a, r)
            root = Path(tmp)
            base = [sys.executable, str(TOOL)]
            opts = []
            for i, name in enumerate(("plan", "markers", "precedence")):
                path = root/name
                path.write_bytes(args[i*2])
                base.append(str(path))
                opts += ["--"+name+"-sha256", args[i*2+1]]
            for name, raw in (("host-receipts", host), ("latency-bounds", latency)):
                (root/name).write_bytes(raw)
                opts += ["--"+name, str(root/name)]
            proc = subprocess.run(base+opts, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["certified_class"], "A_FIRST")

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
