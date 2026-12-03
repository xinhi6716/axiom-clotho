import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_forced_coloss import audit


def inputs(points, probes, anchors):
    raw = (
        ("critical_offset\n" + "".join(f"{x}\n" for x in points)).encode(),
        ("probe_offset,source_id\n" + "".join(f"{x},{s}\n" for x, s in probes)).encode(),
        ("anchor_offset\n" + "".join(f"{x}\n" for x in anchors)).encode(),
    )
    return [part for item in raw for part in (item, hashlib.sha256(item).hexdigest())]


class ForcedColossTest(unittest.TestCase):
    def test_asymmetric_forced_closure_and_nominal_gap(self):
        data = inputs([0, 1, 2, 3], [(0, "A"), (1, "A"), (1, "B"), (2, "C")], [3, 1, 0])
        small = audit(*data, "0", 1)
        self.assertEqual(small["nominal_gap_offsets_exact"], ["3"])
        self.assertEqual([r["status"] for r in small["anchors"]],
                         ["FEASIBLE", "OVER_BUDGET", "NOMINAL_GAP"])
        self.assertEqual(small["anchors"][0]["forced_newly_lost_offsets_exact"], ["0"])
        self.assertIsNone(small["anchors"][1]["forced_newly_lost_offsets_exact"])
        self.assertIsNone(small["anchors"][2]["minimal_sources_to_lose"])
        larger = audit(*data, "0", 3)
        self.assertEqual(larger["anchors"][1]["minimal_sources_to_lose"], ["A", "B"])
        self.assertEqual(larger["anchors"][1]["forced_newly_lost_offsets_exact"], ["0", "1"])

    def test_independent_exhaustive_oracle_per_layout(self):
        rng = random.Random(91017)
        points = range(-3, 4)
        for _ in range(1600):
            source = list("ABCDE")[:rng.randint(1, 5)]
            probes = {(rng.choice(points), s) for s in source}
            probes |= {(rng.choice(points), rng.choice(source)) for _ in range(rng.randrange(12))}
            cap = rng.randint(0, len(source) + 1)
            radius = rng.randrange(3)
            anchors = rng.sample(list(points), rng.randint(1, len(points)))
            coverage = {x: {s for p, s in probes if abs(p-x) <= radius} for x in points}
            lost_sets = []
            for size in range(cap+1):
                for items in combinations(source, size):
                    disabled = set(items)
                    lost_sets.append({x for x in points if coverage[x] and
                                      all(s in disabled for s in coverage[x])})
            observed = audit(*inputs(points, sorted(probes), anchors), str(radius), cap)
            for x, row in zip(sorted(anchors), observed["anchors"], strict=True):
                options = [lost for lost in lost_sets if x in lost]
                expected = sorted(set.intersection(*options)) if options else None
                self.assertEqual(row["forced_newly_lost_offsets_exact"],
                                 list(map(str, expected)) if expected is not None else None)
                self.assertEqual(row["minimal_sources_to_lose"], sorted(coverage[x]) or None)
                self.assertEqual(row["status"], "FEASIBLE" if options else
                                 "OVER_BUDGET" if coverage[x] else "NOMINAL_GAP")

    def test_pin_mismatch_bad_rows_and_duplicate_numeric(self):
        vals = inputs([0, 1], [(0, "A")], [0])
        for role in (1, 3, 5):
            altered = vals.copy()
            altered[role] = "0" * 64
            with self.assertRaisesRegex(ValueError, "independently pinned SHA"):
                audit(*altered, "0", 1)
        for inv in (inputs([0, "0.0"], [(0, "A")], [0]),
                    inputs([0], [(0, "A"), ("0.0", "A")], [0]),
                    inputs([0], [(0, "A")], [0, "+0.0"]),
                    inputs([0], [(0, "A")], [1])):
            with self.assertRaises(ValueError):
                audit(*inv, "0", 1)
        for bad in (-1, 13, True):
            with self.assertRaises(ValueError):
                audit(*vals, "0", bad)

    def test_cli_exact_closed_radius(self):
        vals = inputs(["0", "0.5"], [("0.25", "A")], ["0.5"])
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(__file__).resolve().parents[1]/"tools"/"audit_calibration_forced_coloss.py"
            args = [sys.executable, str(script), "--radius", "0.25", "--max-lost-sources", "1"]
            for key, raw, digest in zip(("critical-offsets", "probes", "anchor-offsets"),
                                        vals[::2], vals[1::2], strict=True):
                path = Path(tmp)/key
                path.write_bytes(raw)
                args.extend((f"--{key}", str(path), f"--{key}-sha256", digest))
            proc = subprocess.run(args, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(proc.stdout)["anchors"][0]["forced_newly_lost_offsets_exact"],
                             ["0", "1/2"])
            path.write_bytes(b"wrong")
            proc = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(proc.stdout, "")


if __name__ == "__main__":
    unittest.main()
