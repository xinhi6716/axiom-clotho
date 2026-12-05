from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_paired_class_mask_contrast import audit


CLASSES = ("FF", "FS", "SF", "SS")


def receipt(devices, worlds):
    pairs = [f"pair-{i}" for i in range(len(devices))]
    return {
        "endpoint_id": "latch-by-frozen-deadline",
        "roster": [dict(pair_id=p, device_id=g) for p, g in zip(pairs, devices)],
        "world_ids": list(worlds),
        "world_masks": {w: dict(zip(pairs, ms)) for w, ms in worlds.items()},
    }


class TestPairedClassMaskContrast(unittest.TestCase):
    def test_shared_world_prevents_incompatible_extrema(self):
        r = audit(receipt(
            ["chip-a", "chip-b"],
            {"early": [["FS"], ["FF", "SS"]], "late": [["FF", "SS"], ["FS"]]},
        ))
        self.assertEqual(r["contrast"], ["1/2", "1/2"])
        self.assertEqual(r["marginal_union_contrast"], ["0", "1"])
        self.assertEqual(r["extremizing_product_world_ids"], ["early", "early"])
        self.assertIn("OUTER_BOUND", r["scope"])

    def test_all_pairs_stay_enrolled_even_when_unresolved(self):
        r = audit(receipt(["a", "b", "c"], {"w": [["FS"], list(CLASSES), ["FF", "SS"]]}))
        self.assertEqual(r["contrast"], ["0", "2/3"])
        self.assertEqual(r["planned_pair_count"], 3)

    def test_devices_contribute_equal_weight_not_equal_rows(self):
        r = audit(receipt(["a", "a", "a", "a "], {"w": [["FS"]] * 3 + [["SF"]]}))
        self.assertEqual(r["contrast"], ["0", "0"])
        self.assertEqual(r["device_count"], 2)
        self.assertEqual(r["planned_pair_count"], 4)

    def test_empty_missing_extra_or_noncanonical_evidence_is_rejected(self):
        p = receipt(["a", "b"], {"w": [["FS"], ["FF"]], "u": [["FF"], ["FS"]]})
        for mod in (
            lambda p: p["world_masks"].pop("u"),
            lambda p: p["world_masks"].update(extra=p["world_masks"]["u"]),
            lambda p: p["world_masks"]["w"].pop("pair-1"),
            lambda p: p["world_masks"]["w"].update(extra=["SF"]),
            lambda p: p["world_masks"]["w"].update({"pair-1": []}),
            lambda p: p["world_masks"]["w"].update({"pair-1": ["FF", "FF"]}),
            lambda p: p["world_masks"]["w"].update({"pair-1": ["ff"]}),
            lambda p: p["world_masks"]["w"].update({"pair-1": [True]}),
            lambda p: p["world_masks"]["w"].update({"pair-1": [["FS"]]}),
            lambda p: p["roster"].append(p["roster"][0]),
            lambda p: p["world_ids"].append("w"),
            lambda p: p.update(endpoint_id="\n"),
            lambda p: p.update(unexpected=True),
        ):
            bad = deepcopy(p)
            mod(bad)
            with self.assertRaises(ValueError):
                audit(bad)

    def test_independent_binary_world_enumeration(self):
        rng = random.Random(77401)
        for _ in range(120):
            groups = [rng.choice("abc") for _ in range(rng.randint(1, 5))]
            worlds = {str(w): [rng.sample(CLASSES, rng.randint(1, 4)) for _ in groups]
                      for w in range(rng.randint(1, 3))}
            out = audit(receipt(groups, worlds))
            values = {}
            for world, masks in worlds.items():
                possible = []
                for events in product(*masks):
                    differences = []
                    for g in set(groups):
                        control = [x[0] == "S" for x, owner in zip(events, groups) if g == owner]
                        treated = [x[1] == "S" for x, owner in zip(events, groups) if g == owner]
                        differences.append(Fraction(sum(treated) - sum(control), len(control)))
                    possible.append(sum(differences) / len(differences))
                values[world] = min(possible), max(possible)
            self.assertEqual(out["contrast"], [
                str(min(x[0] for x in values.values())),
                str(max(x[1] for x in values.values())),
            ])
            for row in out["world_bounds"]:
                self.assertEqual(row["contrast"], list(map(str, values[row["world_id"]])))

    def test_cli_pins_bytes_and_rejects_duplicate_nested_fields(self):
        tool = Path(__file__).resolve().parents[1] / "tools/audit_paired_class_mask_contrast.py"
        p = receipt(["a"], {"w": [["FS"]]})
        proper = json.dumps(p).encode()
        duplicate = proper.replace(b'"pair-0": ["FS"]', b'"pair-0": ["FS"], "pair-0": ["FF"]')
        with TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            for raw, pin, code, key, expect in (
                (proper, sha256(proper).hexdigest(), 0, "contrast", ["1", "1"]),
                (proper, "0" * 64, 2, "status", "HOLD"),
                (duplicate, sha256(duplicate).hexdigest(), 2, "reason", "duplicate JSON field"),
            ):
                path.write_bytes(raw)
                proc = subprocess.run([sys.executable, str(tool), str(path), "--expected-sha256", pin],
                                      capture_output=True, text=True)
                self.assertEqual(proc.returncode, code, proc.stderr)
                self.assertEqual(json.loads(proc.stdout)[key], expect)


if __name__ == "__main__":
    unittest.main()
