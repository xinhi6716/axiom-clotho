import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_protection_tradeoff import audit


def pinned(header, rows):
    raw = (header + "\n" + "\n".join(",".join(map(str, row)) for row in rows) + "\n").encode()
    return raw, hashlib.sha256(raw).hexdigest()


def declarations(points, probes):
    return (*pinned("critical_offset", [(p,) for p in points]),
            *pinned("probe_offset,source_id", probes))


def subsets(names, cap):
    return [s for n in range(cap + 1) for s in combinations(names, n)]


class TestProtectionTradeoff(unittest.TestCase):
    def test_assumed_protection_and_coherent_single_outage(self):
        args = declarations(range(6), [(0,"A"), (1,"A"), (2,"A"),
                                       (3,"B"), (4,"C")])
        row = audit(*args, "0", 1, 1)
        self.assertEqual(row["nominal_gap_offsets_exact"], ["5"])
        self.assertEqual(row["unprotected_worst_case_retained_count"], 2)
        self.assertEqual(row["optimal_worst_case_retained_count"], 4)
        self.assertEqual(row["protected_source_witness"], ["A"])
        self.assertEqual(row["worst_case_lost_sources_witness"], ["B"])
        self.assertEqual(row["worst_case_newly_lost_offsets_exact"], ["3"])
        self.assertEqual(audit(*args, "0", 1, 0)["protected_source_witness"], [])

    def test_independent_brute_force_oracle(self):
        rng = random.Random(418)
        for _ in range(850):
            roster = rng.sample(range(-5,7), rng.randrange(1,10))
            probes = sorted({(rng.randrange(-5,7), rng.choice("ABCDE"))
                             for _ in range(rng.randrange(1,15))})
            sources = sorted({s for _, s in probes})
            h, k, d = rng.randrange(6), rng.randrange(6), rng.randrange(3)
            sets = {p: {s for x,s in probes if abs(p-x) <= d} for p in roster}
            nominal = sorted(p for p in sets if not sets[p])

            def worst(protected):
                answers = []
                for failed in subsets([s for s in sources if s not in protected], k):
                    gone = sorted(p for p in sets if sets[p] and not sets[p].difference(failed))
                    answers.append((-len(gone), len(failed), failed, gone))
                return min(answers)

            loss, _, protected, failed, gone = min(
                (-w[0], len(protected), protected, w[2], w[3])
                for protected in subsets(sources, h) for w in [worst(protected)])
            received = audit(*declarations(roster, probes), str(d), h, k)
            self.assertEqual(received["protected_source_witness"], list(protected))
            self.assertEqual(received["worst_case_lost_sources_witness"], list(failed))
            self.assertEqual(received["worst_case_newly_lost_offsets_exact"], list(map(str,gone)))
            self.assertEqual(received["nominal_gap_offsets_exact"], list(map(str,nominal)))
            self.assertEqual(received["optimal_worst_case_retained_count"], len(roster)-len(nominal)-loss)

    def test_validation_and_cli(self):
        args = declarations([0], [(0, "A")])
        for radius, protected, losses in [("-1", 0, 1), ("0", True, 1), ("0", 0, 13)]:
            with self.assertRaises(ValueError):
                audit(*args, radius, protected, losses)
        with self.assertRaises(ValueError):
            audit(*declarations([0, "0.0"], [(0,"A")]), "0", 0, 1)
        with self.assertRaises(ValueError):
            audit(*declarations([0], [(i, f"A{i}") for i in range(13)]), "0", 1, 1)
        with tempfile.TemporaryDirectory() as temp:
            c, p = Path(temp)/"c.csv", Path(temp)/"p.csv"
            c.write_bytes(args[0]); p.write_bytes(args[2])
            command = [sys.executable, "tools/audit_calibration_protection_tradeoff.py",
                       "--critical-offsets", str(c), "--critical-sha256", args[1],
                       "--probes", str(p), "--probe-sha256", args[3],
                       "--radius", "0", "--max-protected", "1", "--max-losses", "1"]
            result = subprocess.run(command, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)["optimal_worst_case_retained_count"], 1)
            p.write_bytes(args[2] + b"\n")
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
