import unittest

import pandas as pd

from groupbench.observed_history import evaluate_observed_history


def tables(offset=0):
    observations = pd.DataFrame({
        'trace_id': ['A', 'B'] * 4,
        'timestamp': [offset + x for x in (0, 1, 4, 5, 9, 10, 14, 15)],
        'value': [1., 2., 2., 3., 4., 6., 8., 12.],
    })
    origins = pd.DataFrame({'trace_id': ['A', 'B', 'A', 'B'], 'target_index': [2, 2, 3, 3]})
    prediction = origins.assign(prediction=[3., 4., 6., 9.])
    cutoff = origins.assign(history_index=[1] * 4)
    receipt = observations[['trace_id', 'timestamp']].assign(
        available_at=[offset + x for x in [6, 2, 6, 5, 9, 10, 14, 15]],
    )
    issue = origins.assign(issued_at=[offset + x for x in [6, 9, 6, 9]])
    return observations, origins, prediction, cutoff, receipt, issue


class HistoryReceiptContractTests(unittest.TestCase):
    def test_clock_ties_at_issue_and_frozen_cutoff_preserve_forecasts(self):
        observations, origins, prediction, cutoff, receipt, issue = tables((1 << 63) - 20)
        common = dict(origins=origins, saved_predictions=prediction, history_cutoffs=cutoff,
                      timestamp_mode='integer_ticks')
        before = evaluate_observed_history(observations, **common)
        checked = evaluate_observed_history(observations, **common, receipt_clocks=receipt,
                                            issue_clocks=issue)
        pd.testing.assert_frame_equal(before.predictions, checked.predictions)
        self.assertNotIn('history_receipt_check', before.summary)
        self.assertEqual(checked.summary['history_receipt_check']['checked_origins'], 4)
        self.assertFalse(checked.summary['history_receipt_check']['saved_model_information_set_verified'])

    def test_either_required_history_read_can_be_late(self):
        observations, origins, prediction, cutoff, receipt, issue = tables()
        base = dict(origins=origins, saved_predictions=prediction, history_cutoffs=cutoff,
                    issue_clocks=issue)
        for older_or_latest in (0, 2):
            with self.subTest(observation=older_or_latest):
                shifted = receipt.copy()
                shifted.loc[older_or_latest, 'available_at'] = 7
                with self.assertRaisesRegex(ValueError, 'not available at issue'):
                    evaluate_observed_history(observations, **base, receipt_clocks=shifted)

    def test_issue_cannot_equal_target_and_receipt_cannot_precede_measurement(self):
        observations, origins, prediction, cutoff, receipt, issue = tables()
        base = dict(origins=origins, saved_predictions=prediction, history_cutoffs=cutoff)
        matched = issue.copy()
        matched.loc[0, 'issued_at'] = 9
        with self.assertRaisesRegex(ValueError, 'strictly before'):
            evaluate_observed_history(observations, **base, receipt_clocks=receipt, issue_clocks=matched)
        early = receipt.copy()
        early.loc[3, 'available_at'] = 4
        with self.assertRaisesRegex(ValueError, 'cannot be available before'):
            evaluate_observed_history(observations, **base, receipt_clocks=early, issue_clocks=issue)

    def test_partial_mismatched_or_reordered_declarations_do_not_run(self):
        observations, origins, prediction, cutoff, receipt, issue = tables()
        base = dict(origins=origins, saved_predictions=prediction, history_cutoffs=cutoff)
        with self.assertRaisesRegex(ValueError, 'supplied together'):
            evaluate_observed_history(observations, **base, receipt_clocks=receipt)
        with self.assertRaisesRegex(ValueError, 'supplied together'):
            evaluate_observed_history(observations, **base, issue_clocks=issue)
        shifted = receipt.copy()
        shifted.loc[0, 'timestamp'] += 1
        for bad in (receipt.iloc[:-1], receipt.iloc[::-1], shifted):
            with self.assertRaisesRegex(ValueError, 'ordered observation roster'):
                evaluate_observed_history(observations, **base, receipt_clocks=bad, issue_clocks=issue)
        for bad in (issue.iloc[:-1], issue.iloc[::-1]):
            with self.assertRaisesRegex(ValueError, 'ordered frozen origin roster'):
                evaluate_observed_history(observations, **base, receipt_clocks=receipt, issue_clocks=bad)
