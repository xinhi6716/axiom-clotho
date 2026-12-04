from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.fit_switch_wafer_conformal import calibrate, frozen_sha256


CLI = Path(__file__).resolve().parents[1] / "tools" / "fit_switch_wafer_conformal.py"


def receipt(n=9, m=20):
    roster, cells = [], []
    for w, c in product(range(n), range(m)):
        item = {"wafer_id": f"w{w}", "cell_id": f"c{c}"}
        roster.append(item.copy())
        x = int(c == w)
        cells.append({**item, "scores": ["0", "1", "2"], "interval": [x, x]})
    return {"alpha": "1/10", "grid": [0, 1, 2], "roster": roster, "cells": cells}


class TestWaferCalibration(unittest.TestCase):
    def test_wafer_max_rank_not_pooled_pointwise(self):
        doc = receipt()
        result = calibrate(doc, frozen_sha256(doc))
        self.assertEqual((result["status"], result["n_wafers"], result["n_cells"],
                          result["k"], result["q"]), ("CALIBRATED", 9, 180, 9, "1"))
        pooled = sorted(row["interval"][0] for row in doc["cells"])
        self.assertEqual(pooled[162], 0)
        self.assertEqual({w["score_upper"] for w in result["wafer_maxima"]}, {"1"})
        thin = receipt(8)
        r = calibrate(thin, frozen_sha256(thin))
        self.assertEqual((r["status"], r["k"], r["q"]), ("FULL_SUPPORT", 9, None))

    def test_wider_observation_only_inflates_and_keeps_denominator(self):
        doc = receipt()
        pin = frozen_sha256(doc)
        for expanded in ([1, 2], [1, None], [None, 2], [None, None], None):
            d = deepcopy(doc)
            d["cells"][0]["interval"] = expanded
            result = calibrate(d, pin)
            self.assertEqual((result["q"], result["n_cells"]), ("2", 180))
            self.assertEqual(result["unknown_interval_count"], int(expanded in ([None, None], None)))
        doc["cells"][0]["interval"] = [None, "5/4"]
        self.assertEqual(calibrate(doc, pin)["q"], "1")

    def test_roster_score_and_policy_tampering_hold(self):
        doc = receipt(3, 2)
        pin = frozen_sha256(doc)
        for corrupt in (
            lambda d: d["cells"].pop(),
            lambda d: d["cells"].__setitem__(0, d["cells"][1]),
            lambda d: d["roster"].__setitem__(0, d["roster"][1]),
            lambda d: d["cells"][0].update(cell_id="foreign"),
            lambda d: d["cells"][0].pop("interval"),
            lambda d: d["cells"][0].update(interval=["1/4", "1/2"]),
            lambda d: d["cells"][0].update(interval=[2, 1]),
            lambda d: d["cells"][0].update(interval=[3, None]),
            lambda d: d["cells"][0].update(scores=["0", "1", "3"]),
            lambda d: d.update(alpha="1/2"),
            lambda d: d.update(grid=[0, 1, 3]),
            lambda d: d.update(grid=[0, "1.0", 1]),
            lambda d: d.update(alpha=0.1),
        ):
            d = deepcopy(doc)
            corrupt(d)
            result = calibrate(d, pin)
            self.assertEqual((result["status"], result["q"]), ("HOLD", None))
        equivalent = deepcopy(doc)
        equivalent["alpha"] = "0.1"
        equivalent["cells"][0]["scores"] = ["0.0", "2/2", "2.0"]
        equivalent["roster"].reverse()
        equivalent["cells"].reverse()
        self.assertEqual(frozen_sha256(equivalent), pin)

    def test_exact_signed_scores_and_exhaustive_uncensoring(self):
        rng = random.Random(413)
        for ix in range(120):
            doc = receipt(4, 2)
            doc["alpha"] = ["1/5", "2/5", "3/5", "4/5"][ix % 4]
            completions = []
            for row in doc["cells"]:
                row["scores"] = [str(F(rng.randrange(-9, 0), 17)) for _ in doc["grid"]]
                lo = rng.randrange(3)
                hi = rng.randrange(lo, 3)
                row["interval"] = [lo, hi]
                completions.append(range(lo, hi+1))
            r = calibrate(doc, frozen_sha256(doc))
            k = {"1/5": 4, "2/5": 3, "3/5": 2, "4/5": 1}[doc["alpha"]]
            caps = []
            for latent in product(*completions):
                latent_scores = [F(row["scores"][x]) for row, x in zip(doc["cells"], latent)]
                caps.append(sorted(max(latent_scores[j:j+2]) for j in range(0, 8, 2))[k-1])
            self.assertEqual(F(r["q"]), max(caps))
            self.assertLess(F(r["q"]), 0)

    def test_accept_wide_normalized_scores(self):
        doc = receipt()
        wide_score = "1/" + "9" * 750
        for row in doc["cells"]:
            row["scores"] = ["0", wide_score, "2"]
        self.assertEqual(calibrate(doc, frozen_sha256(doc))["q"], wide_score)

    def test_cli_pin_and_duplicate_keys(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            path.write_text(json.dumps(receipt()))
            cmd = [sys.executable, str(CLI), str(path)]
            pin = subprocess.check_output(cmd + ["--print-frozen-sha256"], text=True).strip()
            run = subprocess.run(cmd + ["--frozen-sha256", pin], check=True, capture_output=True)
            self.assertEqual(json.loads(run.stdout)["q"], "1")
            path.write_text('{"alpha":"1/10","alpha":"1/2"}')
            run = subprocess.run(cmd + ["--frozen-sha256", pin], capture_output=True)
            self.assertEqual(run.returncode, 2)
            self.assertEqual(json.loads(run.stdout)["status"], "HOLD")


if __name__ == "__main__":
    unittest.main()
