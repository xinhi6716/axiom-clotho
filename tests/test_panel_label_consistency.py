import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.check_panel_label_consistency import audit_panel_labels


def document(panel_count, channel_count, entries):
    panels = [f"panel-{i}" for i in range(panel_count)]
    labels = [f"condition-{i}" for i in range(panel_count)]
    channels = [f"channel-{i}" for i in range(channel_count)]
    declarations = [{"panel": panel, "channel": channel,
                     "condition": None if value is None else labels[value]}
                    for (panel, channel), value in zip(itertools.product(panels, channels), entries)
                    if value != -1]
    return {"schema_version": 1, "panels": panels, "conditions": labels,
            "required_channels": channels, "declarations": declarations}


class PanelLabelConsistency(unittest.TestCase):
    def test_exhaustive_explicit_bijection_oracle(self):
        checked = 0
        for n, c in [(2, 3), (3, 2), (4, 1)]:
            assignments = list(itertools.permutations(range(n)))
            for entries in itertools.product([-1, None, *range(n)], repeat=n*c):
                feasible = any(all(value in (-1, None, assignment[i//c])
                                   for i, value in enumerate(entries))
                               for assignment in assignments)
                expectation = ("HOLD_LABEL" if not feasible else
                               "HOLD_INCOMPLETE" if -1 in entries or None in entries else
                               "LABEL_CONSISTENT")
                got = audit_panel_labels(document(n, c, entries))
                self.assertEqual(got["status"], expectation, (n, c, entries))
                self.assertEqual(got["absent_declarations"], entries.count(-1))
                self.assertEqual(got["explicit_unknown_declarations"], entries.count(None))
                checked += 1
        self.assertEqual(checked, 21017)

    def test_duplicate_voting_cannot_resolve_a_conflict(self):
        got = audit_panel_labels(document(2, 4, [0, 0, 0, 1, 1, 1, 1, 1]))
        self.assertEqual(got["status"], "HOLD_LABEL")
        self.assertEqual(got["panels_with_conflicting_labels"], 1)
        self.assertEqual(got["absent_declarations"], 0)
        got = audit_panel_labels(document(3, 2, [0, None, 0, -1, 1, 1]))
        self.assertEqual(got["status"], "HOLD_LABEL")
        self.assertEqual(got["excess_panels_reusing_agreed_labels"], 1)

    def test_reject_scope_expansion_or_outcomes(self):
        manifest = document(2, 2, [0, 0, 1, 1])
        for change in ({"condition": "unknown"}, {"panel": "panel-99"},
                       {"channel": "channel-99"}, {"outcome": 32}):
            candidate = {**manifest, "declarations": [
                {**manifest["declarations"][0], **change}, *manifest["declarations"][1:]]}
            with self.assertRaises(ValueError):
                audit_panel_labels(candidate)
        duplicate = document(2, 2, [0, -1, 1, 1])
        duplicate["declarations"].append(duplicate["declarations"][0].copy())
        with self.assertRaises(ValueError):
            audit_panel_labels(duplicate)

    def test_actual_cli_fail_closed_aggregate_only(self):
        path = Path(__file__).resolve().parents[1] / "tools" / "check_panel_label_consistency.py"
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder, "input.json")
            for entries, rc, status in (([0, 0, 1, 1], 0, "LABEL_CONSISTENT"),
                                         ([0, -1, 1, 1], 1, "HOLD_INCOMPLETE"),
                                         ([0, None, 0, 0], 1, "HOLD_LABEL")):
                manifest.write_text(json.dumps(document(2, 2, entries)), encoding="utf-8")
                result = subprocess.run([sys.executable, str(path), str(manifest)],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, rc, result.stderr)
                self.assertEqual(json.loads(result.stdout)["status"], status)
                self.assertNotIn("panel-0", result.stdout)
                self.assertNotIn("condition-0", result.stdout)
            manifest.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
            result = subprocess.run([sys.executable, str(path), str(manifest)],
                                    capture_output=True, text=True)
            self.assertEqual((result.returncode, result.stdout), (2, ""))
