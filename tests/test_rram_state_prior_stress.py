import importlib.util
from pathlib import Path
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/replay_rram_state_prior_stress.py"
SPEC = importlib.util.spec_from_file_location("state_prior", TOOL)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class RramStatePriorStress(unittest.TestCase):
    def test_group_separation_and_same_fit(self):
        self.assertFalse(set(M.TRAIN) & set(M.HELD))
        report = M.replay()
        self.assertEqual(report["train_device_count"], 20)
        self.assertEqual(report["held_devices_per_regime"], 8)
        self.assertEqual(report["fit_mae"]["additive"], report["fit_mae"]["bounded"])

    def test_out_of_support_reversal_and_interior_tie(self):
        held = M.replay()["held"]
        for good, bad, case in (("bounded", "additive", "active_rail"),
                                ("additive", "bounded", "wide_rail")):
            for g, b in zip(held[case][good]["mae_by_recipe"], held[case][bad]["mae_by_recipe"]):
                self.assertLess(g, b)
        self.assertEqual(held["interior_control"]["bounded"],
                         held["interior_control"]["additive"])
