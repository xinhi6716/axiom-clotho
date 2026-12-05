from collections import Counter
from fractions import Fraction
import importlib.util
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "tools" / "audit_held_voltage_support.py"
SPEC = importlib.util.spec_from_file_location("audit_held_voltage_support", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def brute(doc):
    """Independently enumerate donors and check exact Fraction membership."""
    floor = doc["minimum_other_devices"]
    points = Counter()
    eligible = {}
    alternate = Counter()
    informative = {}
    for query in doc["held"]:
        summary = eligible.setdefault(query["device"], [])
        info = informative.setdefault(query["device"], [])
        for raw in query["voltages"]:
            if raw is None:
                points["missing_voltage"] += 1
                summary.append(False)
                info.append(False)
                alternate["not_paired"] += 1
                continue
            v = Fraction(raw)
            a, b, c = set(), set(), set()
            for row in doc["training"]:
                if row["device"] == query["device"]:
                    continue
                if any(Fraction(lo) <= v <= Fraction(hi) for lo, hi in row["intervals"]):
                    a.add(row["device"])
                    if row["slot"] == query["slot"]:
                        b.add(row["device"])
                    else:
                        c.add(row["device"])
            category = "both_supported" if len(b) >= floor else (
                "pooled_only_supported" if len(a) >= floor else "neither_supported")
            points[category] += 1
            summary.append(len(b) >= floor)
            if doc["schema_version"] == 2:
                hit = len(b) >= floor and len(c) >= doc["minimum_alternate_devices"]
                info.append(hit)
                if not summary[-1]:
                    alternate["not_paired"] += 1
                else:
                    alternate["meets_floor" if hit else "below_floor" if c else "zero"] += 1
    groups = Counter("full" if all(flags) else "partial" if any(flags) else "none"
                     for flags in eligible.values())
    if doc["schema_version"] == 2:
        coverage = Counter("full" if all(flags) else "partial" if any(flags) else "none"
                           for flags in informative.values())
        return points, groups, alternate, coverage
    return points, groups


def witness():
    return {
        "schema_version": 1,
        "voltage_unit": "V",
        "minimum_other_devices": 2,
        "training": [
            {"device": "device-a", "slot": "early", "intervals": [["0", "1"]]},
            {"device": "device-a", "slot": "late", "intervals": [["1", "3"]]},
            {"device": "device-b", "slot": "early", "intervals": [["1", "2"]]},
            {"device": "device-c", "slot": "late", "intervals": [["0", "2"]]},
        ],
        "held": [
            {"device": "held-out", "slot": "early", "voltages": ["1", "2", "5", None]},
            {"device": "device-a", "slot": "early", "voltages": ["1"]},
            {"device": "held-out", "slot": "late", "voltages": ["2"]},
        ],
    }


class VoltageSupportTests(unittest.TestCase):
    def test_fixed_external_cohort_forbids_donors_from_other_held_devices(self):
        doc = {
            "schema_version": 1, "voltage_unit": "V", "minimum_other_devices": 1,
            "training": [{"device": device, "slot": "same", "intervals": [["0", "2"]]}
                         for device in ("A", "B")],
            "held": [{"device": device, "slot": "same", "voltages": ["1"]}
                     for device in ("A", "B")],
        }
        self.assertEqual(MODULE.audit(doc)["point_support"]["both_supported"], 2)
        with self.assertRaisesRegex(ValueError, "share at least one literal device ID"):
            MODULE.audit(doc, external_cohort=True)
        for row, device in zip(doc["held"], ("C", "D"), strict=True):
            row["device"] = device
        legacy = MODULE.audit(doc)
        self.assertEqual(MODULE.audit(doc, external_cohort=True),
                         {**legacy, "cohort_mode": "DISJOINT_EXTERNAL_LITERAL_DEVICE_IDS"})
        doc["held"][1]["voltages"] = ["3"]
        got = MODULE.audit(doc, external_cohort=True)
        self.assertEqual(got["point_support"]["both_supported"], 1)
        self.assertEqual(got["point_support"]["neither_supported"], 1)

    def test_external_overlap_ignores_slots_voltage_availability_and_row_order(self):
        doc = witness()
        doc.update(schema_version=2, minimum_alternate_devices=1)
        doc["held"][1].update(slot="other-slot", voltages=[None])
        for _ in range(2):
            self.assertEqual(MODULE.audit(doc)["point_support"]["missing_voltage"], 2)
            with self.assertRaises(MODULE.ExternalCohortOverlap):
                MODULE.audit(doc, external_cohort=True)
            doc["training"].reverse()
            doc["held"].reverse()

    def test_external_cli_distinguishes_invalid_overlap_from_no_support(self):
        doc = witness()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "manifest.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            cmd = [sys.executable, str(SCRIPT), str(p), "--external-cohort"]
            got = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(got.returncode, 2)
            self.assertEqual(got.stdout, "")
            self.assertIn("share at least one literal device ID", got.stderr)
            doc["held"][1]["device"] = "independent"
            p.write_text(json.dumps(doc), encoding="utf-8")
            got = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(got.returncode, 1, got.stderr)
            self.assertEqual(json.loads(got.stdout)["cohort_mode"],
                             "DISJOINT_EXTERNAL_LITERAL_DEVICE_IDS")

    def test_exact_against_independent_membership_oracle(self):
        rng = Random(81723)
        for _ in range(650):
            def num(n):
                return ("-" if n < 0 else "") + f"{abs(n)//10}.{abs(n)%10}"

            rows, held = [], []
            for i in range(6):
                for j in range(3):
                    if i < 5 and rng.randrange(3):
                        ranges = [sorted([rng.randrange(-20, 20), rng.randrange(-20, 20)])
                                  for _ in range(rng.randrange(1, 5))]
                        rows.append({"device": f"d{i}", "slot": f"s{j}",
                                     "intervals": [list(map(num, limits)) for limits in ranges]})
                    if rng.randrange(3):
                        held.append({"device": f"d{i}", "slot": f"s{j}",
                                     "voltages": [num(rng.randrange(-20, 20)) if rng.randrange(10)
                                                  else None for _ in range(rng.randrange(1, 6))]})
            self.assertTrue(rows and held)
            d = {"schema_version": 1, "voltage_unit": "V", "minimum_other_devices": rng.randrange(1, 6),
                 "training": rows, "held": held}
            result = MODULE.audit(d)
            p, g = brute(d)
            self.assertEqual(Counter(result["point_support"]), p)
            self.assertEqual(Counter(result["paired_support_by_device"]), g)
            self.assertEqual(result["held_points"], sum(p.values()))
            self.assertEqual(result["held_devices"], sum(g.values()))
            d.update(schema_version=2, minimum_alternate_devices=rng.randrange(1, 6))
            result = MODULE.audit(d)
            p, g, alt, info = brute(d)
            self.assertEqual(Counter(result["point_support"]), p)
            self.assertEqual(Counter(result["paired_support_by_device"]), g)
            self.assertEqual(Counter(result["alternate_support"]), alt)
            self.assertEqual(Counter(result["informative_support_by_device"]), info)
            self.assertEqual(result["held_points"], sum(alt.values()))

    def test_deduplicate_and_preserve_decimal_boundaries(self):
        doc = witness()
        self.assertEqual(MODULE.audit(doc)["point_support"], {
            "both_supported": 2, "pooled_only_supported": 2, "neither_supported": 1,
            "missing_voltage": 1,
        })
        doc["held"] = [{"device": "held-out", "slot": "early",
                       "voltages": ["1", "1.000000000000000000000001"]}]
        self.assertEqual(MODULE.audit(doc)["point_support"]["both_supported"], 1)
        doc["training"] = doc["training"][:2]
        self.assertEqual(MODULE.audit(doc)["point_support"]["neither_supported"], 2)

    def test_v2_alternate_requires_distinct_others_not_pooled_minus_matched(self):
        doc = witness()
        doc.update(schema_version=2, minimum_alternate_devices=2)
        doc["training"] += [
            {"device": "device-a", "slot": "third", "intervals": [["1", "1"]]},
            {"device": "device-c", "slot": "third", "intervals": [["1", "1"]]},
            {"device": "held-out", "slot": "third", "intervals": [["0", "3"]]},
        ]
        doc["held"] = [{
            "device": "held-out", "slot": "early",
            "voltages": ["1", "1", "0.5", "1.000000000000000000000001", None],
        }]
        result = MODULE.audit(doc)
        self.assertEqual(result["alternate_support"],
                         {"meets_floor": 2, "zero": 0, "below_floor": 0, "not_paired": 3})
        self.assertEqual(result["informative_support_by_device"], {"full": 0, "partial": 1, "none": 0})
        doc["training"] = [row for row in doc["training"] if row["device"] != "device-c"]
        self.assertEqual(MODULE.audit(doc)["alternate_support"]["below_floor"], 2)
        doc["training"] = [row for row in doc["training"] if row["slot"] == "early"]
        self.assertEqual(MODULE.audit(doc)["alternate_support"]["zero"], 2)

    def test_distinct_donor_allocation_against_enumerated_role_assignments(self):
        donors = ("donor-x", "donor-y", "donor-z")
        for roles, m, n in product(product(range(4), repeat=3), range(1, 4), range(1, 4)):
            same = [dev for dev, role in zip(donors, roles, strict=True) if role & 1]
            alternate = [dev for dev, role in zip(donors, roles, strict=True) if role & 2]
            assignments = any(not set(a).intersection(b)
                              for a in combinations(same, m)
                              for b in combinations(alternate, n))
            doc = {
                "schema_version": 2, "voltage_unit": "V",
                "minimum_other_devices": m, "minimum_alternate_devices": n,
                "training": [{"device": "held", "slot": slot, "intervals": [["0", "2"]]}
                             for slot in ("same", "other")] + [
                    {"device": dev, "slot": slot, "intervals": [["1", "1"]]}
                    for slot, group in (("same", same), ("other", alternate)) for dev in group
                ],
                "held": [{"device": "held", "slot": "same",
                          "voltages": ["1", "1.0", "1.000000000000000000001", None]}],
            }
            marginal = len(same) >= m and len(alternate) >= n
            got = MODULE.audit(doc, distinct_donors=True)
            self.assertEqual(got["distinct_donor_support"], {
                "meets_floors": 2 * assignments,
                "union_below_combined_floor": 2 * (marginal and not assignments),
                "marginal_floor_not_met": 4 - 2 * marginal,
            })
            self.assertEqual(got["distinct_donor_support_by_device"], {
                "full": 0, "partial": int(assignments), "none": int(not assignments),
            })
            self.assertEqual(got["alternate_support"]["meets_floor"], 2 * marginal)
            self.assertEqual(got["held_points"], 4)

    def test_distinct_donor_cli_changes_gate_only_when_requested(self):
        doc = {
            "schema_version": 2, "voltage_unit": "V",
            "minimum_other_devices": 1, "minimum_alternate_devices": 1,
            "training": [{"device": "donor-secret", "slot": slot, "intervals": [["0", "2"]]}
                         for slot in ("same", "other")],
            "held": [{"device": "held-secret", "slot": "same", "voltages": ["1"]}],
        }
        baseline = MODULE.audit(doc, external_cohort=True)
        self.assertNotIn("distinct_donor_support", baseline)
        with tempfile.TemporaryDirectory() as tmp:
            name = Path(tmp) / "manifest.json"
            cmd = [sys.executable, "-I", str(SCRIPT), str(name), "--external-cohort"]
            for version, add_donor, strict, code in (
                    (2, False, False, 0), (2, False, True, 1),
                    (2, True, True, 0), (1, True, True, 2)):
                doc["schema_version"] = version
                if add_donor and len(doc["training"]) == 2:
                    doc["training"].append({"device": "other-secret", "slot": "other",
                                            "intervals": [["1", "2"]]})
                if version == 1:
                    del doc["minimum_alternate_devices"]
                name.write_text(json.dumps(doc), encoding="utf-8")
                got = subprocess.run(cmd + (["--distinct-donors"] if strict else []),
                                     capture_output=True, text=True, check=False)
                self.assertEqual(got.returncode, code, got.stderr)
                self.assertNotIn("secret", got.stdout + got.stderr)
                if code < 2:
                    out = json.loads(got.stdout)
                    self.assertEqual(out["cohort_mode"], "DISJOINT_EXTERNAL_LITERAL_DEVICE_IDS")
                    self.assertEqual("distinct_donor_support" in out, strict)
                    if not strict:
                        self.assertEqual(out, baseline)
                else:
                    self.assertEqual(got.stdout, "")

    def test_fixed_grid_rejects_rotating_ids_but_allows_rotating_alternate_slots(self):
        doc = dict(schema_version=2, voltage_unit="V", minimum_other_devices=1,
                   minimum_alternate_devices=1,
                   held=[dict(device="held", slot="target", voltages=["0", "0.0", "1"])])
        def row(donor, slot, *points):
            return dict(device=donor, slot=slot, intervals=[[p, p] for p in points])

        doc["training"] = [row("c", "target", "0"), row("d", "target", "1"),
                           row("d", "alt", "0"), row("c", "alt", "1")]
        flags = dict(distinct_donors=True, fixed_grid_donors=True)
        result = MODULE.audit(doc, **flags)
        self.assertEqual(result["distinct_donor_support"]["meets_floors"], 3)
        self.assertEqual(result["fixed_grid_donor_support"]["marginal_floor_not_met"], 1)

        doc["training"] = [row("c", "target", "0", "1"), row("c", "alt", "0", "1"),
                           row("e", "target", "0"), row("d", "target", "1"),
                           row("d", "alt", "0"), row("e", "alt", "1")]
        self.assertEqual(MODULE.audit(doc, **flags)["fixed_grid_donor_support"]
                         ["union_below_combined_floor"], 1)

        doc["training"] = [row("c", "target", "0", "1"),
                           row("d", "alt1", "0"), row("d", "alt2", "1")]
        self.assertEqual(MODULE.audit(doc, **flags)["fixed_grid_donor_support"]["meets_floors"], 1)
        with patch.object(MODULE, "MAX_FIXED_GRID_CHECKS", 5):
            with self.assertRaisesRegex(ValueError, "work limit"):
                MODULE.audit(doc, **flags)
        doc["held"][0]["voltages"].append(None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "roster.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            cmd = [sys.executable, str(SCRIPT), str(path), "--fixed-grid-donors", "--external-cohort"]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            result = json.loads(proc.stdout)
            self.assertEqual(result["held_points"], 4)
            self.assertEqual(result["fixed_grid_held_rows"], 1)
            self.assertEqual(result["fixed_grid_donor_support"]["unknown_grid_voltage"], 1)
            doc["held"][0]["voltages"].remove(None)
            path.write_text(json.dumps(doc), encoding="utf-8")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)

    def test_fixed_grid_exhaustive_independent_assignment_oracle(self):
        roster = ("a", "b", "c")
        masks = list(product((False, True), repeat=4))
        for a, b, c in product(masks, repeat=3):
            coverage = dict(zip(roster, (a, b, c), strict=True))
            rows = []
            for donor, values in coverage.items():
                for offset, slot in ((0, "target"), (2, "alt")):
                    intervals = [[str(v)] * 2 for v in range(2) if values[v + offset]]
                    if intervals:
                        rows.append(dict(device=donor, slot=slot, intervals=intervals))
            # An own-device donor covers everything but must not help either role.
            rows.extend(dict(device="held", slot=slot, intervals=[["0", "1"]])
                        for slot in ("target", "alt"))
            for m, n in product((1, 2), repeat=2):
                same = [set(ids) for ids in combinations(roster, m)
                        if all(coverage[who][v] for who in ids for v in range(2))]
                alt = [set(ids) for ids in combinations(roster, n)
                       if all(coverage[who][v+2] for who in ids for v in range(2))]
                want = ("marginal_floor_not_met" if not same or not alt else
                        "meets_floors" if any(not x & y for x in same for y in alt) else
                        "union_below_combined_floor")
                doc = dict(schema_version=2, voltage_unit="V", minimum_other_devices=m,
                           minimum_alternate_devices=n, training=rows,
                           held=[dict(device="held", slot="target", voltages=["0", "1"])])
                got = MODULE.audit(doc, fixed_grid_donors=True)["fixed_grid_donor_support"]
                self.assertEqual(got[want], 1)
                self.assertEqual(sum(got.values()), 1)

    def test_v2_cli_requires_alternate_support_and_canonical_positive_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = Path(tmp) / "manifest.json"
            cmd = [sys.executable, "-I", str(SCRIPT), str(name)]
            doc = witness()
            doc["held"] = [{"device": "held", "slot": "early", "voltages": ["1"]}]
            doc.update(schema_version=2)
            for floor, code in [(False, 2), ("2", 2), (0, 2), (100001, 2), (3, 1), (2, 0)]:
                doc["minimum_alternate_devices"] = floor
                name.write_text(json.dumps(doc), encoding="utf-8")
                result = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, code, result.stderr)
                if code < 2:
                    out = json.loads(result.stdout)
                    self.assertEqual(out["held_points"], 1)
                    self.assertEqual(out["point_support"]["both_supported"], 1)
                    self.assertEqual(out["alternate_support"]["meets_floor"], int(code == 0))
                    self.assertNotIn("device-a", result.stdout + result.stderr)

    def test_cli_partial_full_and_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = Path(tmp) / "manifest.json"
            cmd = [sys.executable, "-I", str(SCRIPT), str(name)]
            d = witness()
            name.write_text(json.dumps(d), encoding="utf-8")
            got = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(got.returncode, 1, got.stderr)
            self.assertNotIn("device-a", got.stdout + got.stderr)
            d["held"] = [{"device": "held-out", "slot": "early", "voltages": ["1"]}]
            name.write_text(json.dumps(d), encoding="utf-8")
            got = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(got.returncode, 0, got.stderr)
            self.assertEqual(json.loads(got.stdout)["paired_support_by_device"]["full"], 1)
            d["held"][0]["outcome"] = "must-not-appear"
            name.write_text(json.dumps(d), encoding="utf-8")
            bad = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, "")
            self.assertNotIn("must-not-appear", bad.stderr)
            name.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
            bad = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(bad.returncode, 2)
