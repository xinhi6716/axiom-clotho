"""Synthetic one-clock lineage fixtures; no features/labels loaded."""

from dataclasses import FrozenInstanceError, replace
from decimal import localcontext
from itertools import product
from unittest import TestCase
from unittest.mock import patch

from groupbench.group_time_lineage import (
    EventRevision, FeatureLineage, ForecastRow, GroupTimeLineageError, LineageKey,
    RevisionRef, RowLineage, audit_group_time_lineage, audit_joint_forecast_timing,
    PairedWaveform, PairedWaveformChannels, PairedWaveformDeclaration, audit_split_paired_waveforms,
    NativeRowAsset, NativeRowAssignment, NativeRowMapping, audit_split_native_row_ranges,
)
from groupbench.group_time_plan import (
    ForecastLabelTiming, GroupSpan, TimeWindow, audit_group_forward_label_timing,
    plan_group_forward_windows,
)


class GroupTimeLineageTests(TestCase):
    def setUp(self):
        self.plan = plan_group_forward_windows(
            [1, "1"], group_spans=[GroupSpan(1, 1, 3, 5), GroupSpan("1", 8, 11, 15)],
            windows=[TimeWindow(8, 20)], clock_id="acquisition", time_unit="step",
        )
        self.rows = (
            ForecastRow(self.key(1, "row-a"), 3),
            ForecastRow(self.key("1", "row-b"), 10),
        )
        self.raw_train = self.event(1, "read", 0, 1, 2)
        self.raw_test = self.event("1", "read", 0, 4, 5)
        self.derived = self.event("1", "published", 0, 6, 7, parents=(self.raw_test.ref,))
        self.roots = (
            RowLineage(self.rows[0].key, (FeatureLineage("x", self.raw_train.ref),)),
            RowLineage(self.rows[1].key, (FeatureLineage("x", self.derived.ref),)),
        )
        self.revisions = (self.raw_train, self.raw_test, self.derived)

    @staticmethod
    def key(group, name):
        return LineageKey("lab", group, "episode", name)

    def event(self, group, name, ordinal, measured, available, *, status="observed", parents=()):
        return EventRevision(
            RevisionRef(self.key(group, name), ordinal), measured, available,
            "derived" if parents else status, parents,
        )

    def audit(self, **changes):
        kwargs = dict(clock_id="acquisition", time_unit="step", features=("x",),
                      rows=self.rows, lineage=self.roots, revisions=self.revisions)
        kwargs.update(changes)
        return audit_group_time_lineage(self.plan, **kwargs)

    def with_root(self, ref):
        return (self.roots[0], replace(self.roots[1], roots=(FeatureLineage("x", ref),)))

    def test_clean_declared_ancestry_is_immutable_and_has_typed_group_identity(self):
        audit = self.audit(revisions=self.revisions[::-1])
        self.assertEqual((audit.n_rows, audit.n_features, audit.n_row_revisions_checked), (2, 1, 3))
        self.assertEqual(audit.protocol, "group-forward-as-of-lineage-v1")
        with self.assertRaises(FrozenInstanceError):
            audit.n_rows = 0

    def test_nominal_and_postprocess_feature_budgets_require_different_origins(self):
        # Retain one event archive and one row roster for both declarations.
        plan = plan_group_forward_windows(
            [1, "1"], group_spans=[GroupSpan(1, 1, 4, 5), GroupSpan("1", 8, 14, 15)],
            windows=[TimeWindow(8, 16)], clock_id="acquisition", time_unit="step",
        )
        nominal = tuple(self.event(group, "nominal-spot", 0, -2, -1)
                        for group in (1, "1"))
        raw = (self.event(1, "width-read", 0, 2, 2),
               self.event("1", "width-read", 0, 11, 11))
        width = (self.event(1, "processed-width", 0, 2, 3, parents=(raw[0].ref,)),
                 self.event("1", "processed-width", 0, 11, 12, parents=(raw[1].ref,)))
        revisions = nominal + raw + width
        nominal_only = tuple(RowLineage(row.key, (FeatureLineage("spot", spot.ref),))
                             for row, spot in zip(self.rows, nominal))
        augmented = tuple(replace(binding, roots=(*binding.roots, FeatureLineage("width", w.ref)))
                          for binding, w in zip(nominal_only, width))
        before = (replace(self.rows[0], origin=1), replace(self.rows[1], origin=9))
        after = (replace(self.rows[0], origin=4), replace(self.rows[1], origin=13))

        def audit(rows, names, bindings):
            return audit_group_time_lineage(
                plan, clock_id="acquisition", time_unit="step", features=names,
                rows=rows, revisions=revisions, lineage=bindings,
            ).n_row_revisions_checked

        self.assertEqual(audit(before, ("spot",), nominal_only), 2)
        with self.assertRaisesRegex(GroupTimeLineageError, "not the latest revision"):
            audit(before, ("spot", "width"), augmented)
        self.assertEqual(audit(after, ("spot", "width"), augmented), 6)

    def test_retroactive_poison_or_deletion_strictly_after_origin_does_not_change_selection(self):
        late = self.event("1", "read", 1, 4, 13)
        deleted = self.event("1", "read", 2, 4, 14, status="deleted")
        audit = self.audit(revisions=self.revisions + (late, deleted))
        self.assertEqual(audit.n_row_revisions_checked, self.audit().n_row_revisions_checked)
        self.assertEqual(audit.n_revisions_declared, 5)
        with self.assertRaisesRegex(GroupTimeLineageError, "not the latest revision"):
            self.audit(revisions=self.revisions + (late,), lineage=self.with_root(late.ref))

    def test_retroactive_preorigin_revision_invalidates_stale_ancestry_but_new_chain_passes(self):
        newer = self.event("1", "read", 2, 4, 6)
        rebuilt = self.event("1", "published", 1, 6, 8, parents=(newer.ref,))
        with self.assertRaisesRegex(GroupTimeLineageError, "not the latest revision"):
            self.audit(revisions=self.revisions + (newer,))
        self.assertEqual(
            self.audit(revisions=self.revisions + (newer, rebuilt),
                       lineage=self.with_root(rebuilt.ref)).n_row_revisions_checked,
            3,
        )

    def test_two_hop_cached_ancestry_is_also_checked(self):
        top = self.event("1", "aggregate", 0, 7, 8, parents=(self.derived.ref,))
        config = dict(lineage=self.with_root(top.ref))
        self.assertEqual(self.audit(revisions=self.revisions + (top,), **config).n_row_revisions_checked, 4)
        # This source correction arrives after both derivations, but before the forecast.
        after_compute = self.event("1", "read", 1, 4, 9)
        with self.assertRaisesRegex(GroupTimeLineageError, "not the latest revision"):
            self.audit(revisions=self.revisions + (top, after_compute), **config)
        # Both reported derivatives preceded an ancestor's actual availability.
        future_ancestor = replace(self.raw_test, available_at=11)
        with self.assertRaisesRegex(GroupTimeLineageError, "strictly before its publication"):
            self.audit(revisions=(self.raw_train, future_ancestor, self.derived, top), **config)

    def test_deletion_before_cutoff_never_falls_back_to_previous_value(self):
        dropped = self.event("1", "read", 1, 4, 8, status="deleted")
        with self.assertRaisesRegex(GroupTimeLineageError, "not the latest revision"):
            self.audit(revisions=self.revisions + (dropped,))
        with self.assertRaisesRegex(GroupTimeLineageError, "uses a deleted event"):
            self.audit(revisions=self.revisions + (dropped,), lineage=self.with_root(dropped.ref))

    def test_origin_and_same_event_arrival_ties_are_fail_closed(self):
        at_cutoff = self.event("1", "read", 1, 4, 10)
        same_arrival = self.event("1", "read", 1, 4, 5)
        with self.assertRaisesRegex(GroupTimeLineageError, "unresolved order"):
            self.audit(revisions=self.revisions + (at_cutoff,))
        with self.assertRaisesRegex(GroupTimeLineageError, "strictly increasing"):
            self.audit(revisions=self.revisions + (same_arrival,))

    def test_forged_or_future_parent_time_fails_even_if_before_origin(self):
        for arrival in (7, 8):
            with self.subTest(arrival=arrival):
                impossible = replace(self.raw_test, available_at=arrival)
                with self.assertRaisesRegex(GroupTimeLineageError, "strictly before its publication"):
                    self.audit(revisions=(self.raw_train, impossible, self.derived))
        with self.assertRaisesRegex(GroupTimeLineageError, "before it was measured"):
            self.audit(revisions=(self.raw_train, replace(self.raw_test, measured_at=6), self.derived))

    def test_missing_foreign_duplicate_and_disguised_parents_are_refused(self):
        with self.assertRaisesRegex(GroupTimeLineageError, "outside its source, physical group or episode"):
            self.audit(lineage=self.with_root(self.raw_train.ref))
        for parent, message in (
            (self.raw_train.ref, "outside its source, physical group or episode"),
            (RevisionRef(self.key("1", "missing"), 0), "requires parents available"),
            (self.derived.ref, "requires parents available"),
        ):
            with self.subTest(parent=parent), self.assertRaisesRegex(GroupTimeLineageError, message):
                self.audit(revisions=(*self.revisions[:2], replace(self.derived, parents=(parent,))))
        with self.assertRaisesRegex(GroupTimeLineageError, "Duplicate event revision"):
            self.audit(revisions=(*self.revisions, self.raw_test))

    def test_ordered_complete_bindings_and_origin_in_span(self):
        with self.assertRaisesRegex(GroupTimeLineageError, "out-of-order"):
            self.audit(lineage=self.roots[::-1])
        with self.assertRaisesRegex(GroupTimeLineageError, "bounded list or tuple"):
            self.audit(lineage=self.roots[:1])
        with self.assertRaisesRegex(GroupTimeLineageError, "ordered feature list"):
            self.audit(features=("another-feature",))
        with self.assertRaisesRegex(GroupTimeLineageError, "inside its declared group span"):
            self.audit(rows=(self.rows[0], replace(self.rows[1], origin=13)))
        with self.assertRaisesRegex(GroupTimeLineageError, "signed-64-bit"):
            self.audit(rows=(replace(self.rows[0], origin=True), self.rows[1]))

    def test_wrong_clock_and_forged_fold_membership_fail(self):
        with self.assertRaisesRegex(GroupTimeLineageError, "must match the plan"):
            self.audit(clock_id="wall-time")
        fold = self.plan.folds[0]
        forged = replace(fold, train=replace(fold.train, rows=(False,)))
        self.plan = replace(self.plan, folds=(forged,))
        with self.assertRaisesRegex(GroupTimeLineageError, "canonical"):
            self.audit()

    def test_walk_checks_work_bound_before_duplicate_elision(self):
        nodes = (self.raw_train, self.raw_test, self.derived)
        with patch("groupbench.group_time_lineage._MAX_CHECKS", 4):
            self.assertEqual(self.audit().n_row_revisions_checked, 3)
            with self.assertRaisesRegex(GroupTimeLineageError, "ancestry exceeds"):
                self.audit(
                    features=("a", "b"),
                    lineage=tuple(RowLineage(row.key, (FeatureLineage("a", roots.roots[0].root),
                                                       FeatureLineage("b", roots.roots[0].root)))
                                  for row, roots in zip(self.rows, self.roots)),
                    revisions=nodes,
                )

    def test_frozen_timing_detects_an_omitted_newer_correction(self):
        correction = replace(self.raw_test, ref=replace(self.raw_test.ref, ordinal=1),
                             available_at=9)
        roster = [(item.ref, item.measured_at, item.available_at)
                  for item in (*self.revisions, correction)]
        self.assertFalse(self.audit().frozen_timing_roster_matched)
        with self.assertRaisesRegex(GroupTimeLineageError, 'exactly match the frozen'):
            self.audit(expected_revision_timing=roster)
        with self.assertRaisesRegex(GroupTimeLineageError, 'latest revision'):
            self.audit(revisions=(*self.revisions, correction), expected_revision_timing=roster)

    def test_frozen_timing_detects_retiming_even_when_ancestry_still_passes(self):
        roster = [(x.ref, x.measured_at, x.available_at) for x in self.revisions]
        valid = self.audit(expected_revision_timing=roster[::-1], revisions=self.revisions[::-1])
        self.assertTrue(valid.frozen_timing_roster_matched)
        for measured, available in ((self.raw_test.measured_at - 1, self.raw_test.available_at),
                                    (self.raw_test.measured_at, self.raw_test.available_at + 1)):
            changed = replace(self.raw_test, measured_at=measured, available_at=available)
            self.assertEqual(self.audit(revisions=(self.raw_train, changed, self.derived)),
                             self.audit())
            with self.assertRaisesRegex(GroupTimeLineageError, 'clocks differ'):
                self.audit(revisions=(self.raw_train, changed, self.derived),
                           expected_revision_timing=roster)

    def test_frozen_timing_validates_exact_typed_keys_and_ticks(self):
        roster = [(x.ref, x.measured_at, x.available_at) for x in self.revisions]
        entry = roster[0]
        for bad in ([], roster + [entry], [list(entry), *roster[1:]],
                    [(entry[0], True, entry[2]), *roster[1:]],
                    [(entry[0], entry[2]+1, entry[2]), *roster[1:]],
                    [(replace(entry[0], event=replace(entry[0].event, group='1')),
                      *entry[1:]), *roster[1:]],
                    {entry}):
            with self.subTest(roster=bad), self.assertRaises(GroupTimeLineageError):
                self.audit(expected_revision_timing=bad)


    def test_frozen_evidence_rejects_status_downgrade_and_same_clock_parent_substitution(self):
        spare = self.event("1", "alternate", 0, 4, 5)
        expected = (*self.revisions, spare)
        timing = tuple((x.ref, x.measured_at, x.available_at) for x in expected)
        for mutation, category in (
            (replace(self.derived, status="observed", parents=()), "status"),
            (replace(self.derived, parents=(spare.ref,)), "parents"),
        ):
            actual = (self.raw_train, self.raw_test, mutation, spare)
            with self.subTest(category=category):
                clock_only = self.audit(revisions=actual, expected_revision_timing=timing)
                self.assertTrue(clock_only.frozen_timing_roster_matched)
                with self.assertRaisesRegex(GroupTimeLineageError, category + " differ"):
                    self.audit(revisions=actual, expected_revision_timing=timing,
                               expected_revision_evidence=expected)

    def test_frozen_evidence_binds_unused_revisions_and_accepts_parent_permutation(self):
        spare = self.event("1", "alternate", 0, 4, 5)
        unused = self.event("1", "unused", 0, 4, 5)
        published = replace(self.derived, parents=(self.raw_test.ref, spare.ref))
        expected = (published, unused, spare, self.raw_test, self.raw_train)
        actual = (*expected[1:], replace(published, parents=published.parents[::-1]))
        got = self.audit(revisions=actual, expected_revision_evidence=expected)
        self.assertTrue(got.frozen_revision_evidence_matched)
        self.assertTrue(got.frozen_timing_roster_matched)
        self.assertFalse(self.audit().frozen_revision_evidence_matched)
        with self.assertRaisesRegex(GroupTimeLineageError, "exactly match"):
            self.audit(revisions=actual[1:], expected_revision_evidence=expected)
        with self.assertRaisesRegex(GroupTimeLineageError, "clocks differ"):
            self.audit(revisions=actual,
                       expected_revision_evidence=(expected[0], replace(unused, available_at=6), *expected[2:]))

    def test_joint_audit_passes_through_frozen_revision_evidence(self):
        labels = [ForecastLabelTiming(0, 1, 3, 4, 5),
                  ForecastLabelTiming(1, "1", 10, 11, 15)]
        self.assertTrue(self.joint(labels, expected_revision_evidence=self.revisions)
                        .feature_lineage.frozen_revision_evidence_matched)
        changed = (*self.revisions[:2], replace(self.derived, status="observed", parents=()))
        with self.assertRaisesRegex(GroupTimeLineageError, "status differs"):
            self.joint(labels, revisions=changed, expected_revision_evidence=self.revisions)

    def joint(self, labels, **overrides):
        kwargs = dict(clock_id="acquisition", time_unit="step", horizon=1,
                      features=("x",), rows=self.rows, lineage=self.roots,
                      revisions=self.revisions, labels=labels)
        kwargs.update(overrides)
        return audit_joint_forecast_timing(self.plan, **kwargs)

    def test_joint_uses_identical_origins_and_preserves_component_diagnostics(self):
        labels = [ForecastLabelTiming(0, 1, 3, 4, 5),
                  ForecastLabelTiming(1, "1", 10, 11, 15)]
        roster = tuple((x.ref, x.measured_at, x.available_at) for x in self.revisions)
        got = self.joint(labels, expected_revision_timing=roster)
        self.assertEqual(got.feature_lineage, self.audit(expected_revision_timing=roster))
        self.assertEqual(got.label_timing, audit_group_forward_label_timing(
            self.plan, clock_id="acquisition", time_unit="step", horizon=1, labels=labels))
        self.assertEqual(got.label_timing.n_tested_labels, 1)
        self.assertTrue(got.feature_lineage.frozen_timing_roster_matched)

    def test_separately_valid_metadata_can_incorporate_post_origin_features(self):
        later = self.event("1", "late-measurement", 0, 9, 9)
        roots = self.with_root(later.ref)
        revisions = self.revisions + (later,)
        labels = [ForecastLabelTiming(0, 1, 3, 4, 5),
                  ForecastLabelTiming(1, "1", 8, 9, 15)]
        self.assertEqual(self.audit(lineage=roots, revisions=revisions).n_rows, 2)
        self.assertEqual(audit_group_forward_label_timing(
            self.plan, clock_id="acquisition", time_unit="step", horizon=1, labels=labels).n_rows, 2)
        with self.assertRaisesRegex(GroupTimeLineageError, 'origins? differ.*position 1'):
            self.joint(labels, lineage=roots, revisions=revisions)

    def test_joint_does_not_bypass_clock_row_and_catalog_rules(self):
        labels = [ForecastLabelTiming(0, 1, 3, 4, 5),
                  ForecastLabelTiming(1, "1", 10, 11, 15)]
        with self.assertRaisesRegex(ValueError, 'typed groups'):
            self.joint([labels[0], replace(labels[1], group=1)])
        with self.assertRaisesRegex(ValueError, 'every plan row'):
            self.joint(labels[:1])
        with self.assertRaisesRegex(GroupTimeLineageError, 'clock and unit'):
            self.joint(labels, clock_id="different")
        with self.assertRaisesRegex(GroupTimeLineageError, 'exactly match'):
            self.joint(labels, expected_revision_timing=[
                (self.raw_train.ref, self.raw_train.measured_at, self.raw_train.available_at)])


class PairedWaveformAuditTests(TestCase):
    channels = PairedWaveformChannels("same sweep procedure", "sweep", "index", "V", "A")
    roles = ("train", "calibration", "evaluation")

    def fixture(self, records):
        plan, values = [], []
        for i, (role, currents) in enumerate(records):
            name = f"private-{i}"
            plan.append(PairedWaveformDeclaration(name, self.channels, role, (0, 1)))
            values.append(PairedWaveform(
                name, self.channels, tuple((tick, "921", token) for tick, token in enumerate(currents)),
            ))
        return plan, values

    def test_exact_decimal_equivalence_without_context_rounding_and_no_value_output(self):
        plan, values = self.fixture((
            ("train", ("1.12345678912345678e-8888", "-0")),
            ("evaluation", ("112345678912345678e-8905", "+0.00")),
            ("calibration", ("1.12345678912345679e-8888", "0")),
        ))
        with localcontext() as context:
            context.prec = 1
            context.Emin = -4
            result = audit_split_paired_waveforms(plan, values[::-1])
        self.assertEqual(result["n_samples"], 6)
        self.assertEqual(result["n_duplicate_classes"], 1)
        self.assertEqual(result["n_duplicate_waveforms"], 2)
        self.assertEqual(result["shared_by_role_pair"]["train_evaluation"], 1)
        self.assertEqual(result["shared_by_role_pair"]["all_three"], 0)
        self.assertTrue(result["cross_role_exact_duplicates_present"])
        self.assertFalse(result["physical_identity_verified"])
        for hidden in ("private-", "921", "1234567"):
            self.assertNotIn(hidden, repr(result))

    def test_same_voltage_grid_near_match_or_permuted_current_not_duplicate(self):
        plan, values = self.fixture((
            ("train", ("1", "2")), ("evaluation", ("2", "1")),
            ("evaluation", ("1", "2.00000000000000000001")),
        ))
        report = audit_split_paired_waveforms(plan, values)
        self.assertEqual(report["n_duplicate_classes"], 0)
        self.assertFalse(report["cross_role_exact_duplicates_present"])

    def test_identity_requires_same_roles_of_channels_scope_clock_units_and_ticks(self):
        plan, values = self.fixture((("train", ("1", "2")), ("evaluation", ("1", "2"))))
        for field, value in (("scope", "different"), ("clock_id", "different"),
                             ("time_unit", "ms"), ("voltage_unit", "mV"), ("current_unit", "mA")):
            channels = replace(self.channels, **{field: value})
            with self.subTest(field=field):
                self.assertFalse(audit_split_paired_waveforms(
                    [plan[0], replace(plan[1], channels=channels)],
                    [values[0], replace(values[1], channels=channels)],
                )["cross_role_exact_duplicates_present"])
                with self.assertRaisesRegex(GroupTimeLineageError, "metadata"):
                    audit_split_paired_waveforms(plan, [values[0], replace(values[1], channels=channels)])
        shifted = ((1, "921", "1"), (2, "921", "2"))
        self.assertFalse(audit_split_paired_waveforms(
            [plan[0], replace(plan[1], ticks=(1, 2))], [values[0], replace(values[1], samples=shifted)],
        )["cross_role_exact_duplicates_present"])

    def test_malformed_and_incomplete_declarations_and_values_fail_closed(self):
        plan, values = self.fixture((("train", ("1", "2")), ("evaluation", ("1", "2"))))
        for invalid in ((plan[:1], values[:1]), (plan, values[:1]), (plan, values[:1] * 2),
                        (plan[:1] * 2, values), (plan, (values[0], replace(values[1], waveform_id="else"))),
                        (plan, (values[0], replace(values[1], samples=((0, "1", "2"),)))),
                        (plan, (values[0], replace(values[1], samples=values[1].samples[::-1]))),
                        (plan, (values[0], replace(values[1], samples=((0, "1"), (1, "2", "2"))))),
                        ([plan[0], replace(plan[1], role="testing")], values),
                        ([plan[0], replace(plan[1], ticks=(0, True))], values),
                        ([plan[0], replace(plan[1], ticks=(0, 0))], values),
                        ([plan[0], replace(plan[1], ticks=(0,))], values)):
            with self.subTest(invalid=invalid), self.assertRaises(GroupTimeLineageError):
                audit_split_paired_waveforms(*invalid)
        for token in ("NaN", "Inf", " 0", "0_0", "１", "1e-12345", "0" * 65, b"0", 0.0, True, None):
            with self.subTest(token=token), self.assertRaisesRegex(GroupTimeLineageError, "decimal"):
                modified = replace(values[0], samples=((0, token, "2"), values[0].samples[1]))
                audit_split_paired_waveforms(plan, [modified, values[1]])
        with patch("groupbench.group_time_lineage._MAX_WAVEFORM_SAMPLES", 3):
            with self.assertRaisesRegex(GroupTimeLineageError, "bounded complete"):
                audit_split_paired_waveforms(plan, values)

    def test_role_classes_match_independent_pairwise_oracle_exhaustively(self):
        # Four declared waveforms, always with train/evaluation represented.
        # Each has one of three distinct exact currents on the same grid.
        shape = (("1", "2"), ("2", "1"), ("1", "3"))
        for roles in product(self.roles, repeat=4):
            if not {"train", "evaluation"} <= set(roles):
                continue
            for values in product(range(3), repeat=4):
                plan, rows = self.fixture(tuple((role, shape[value]) for role, value in zip(roles, values)))
                report = audit_split_paired_waveforms(plan, rows)
                dup_members = [[i for i, v in enumerate(values) if v == possible] for possible in range(3)]
                dup_members = [group for group in dup_members if len(group) > 1]
                distinct_roles = [{roles[i] for i in group} for group in dup_members]
                self.assertEqual(report["n_duplicate_classes"], len(dup_members))
                self.assertEqual(report["n_duplicate_waveforms"], sum(map(len, dup_members)))
                self.assertEqual(report["n_cross_role_classes"], sum(len(s) > 1 for s in distinct_roles))
                for key, pair in (("train_calibration", {"train", "calibration"}),
                                  ("train_evaluation", {"train", "evaluation"}),
                                  ("calibration_evaluation", {"calibration", "evaluation"}),
                                  ("all_three", set(self.roles))):
                    self.assertEqual(report["shared_by_role_pair"][key], sum(pair <= s for s in distinct_roles))


class NativeRowRangeTests(TestCase):
    def test_translated_overlap_adjacency_and_copy_deduplication(self):
        assets = [
            NativeRowAsset("X", 10),
            NativeRowAsset("prelude", 9),
            NativeRowAsset("A", 17, (
                NativeRowMapping(0, 9, "prelude", 0),
                NativeRowMapping(9, 17, "X", 0),
            )),
            NativeRowAsset("B", 16, (NativeRowMapping(0, 16, "A", 0),)),
            NativeRowAsset("copy", 2, (
                NativeRowMapping(0, 1, "B", 13),
                NativeRowMapping(1, 2, "X", 4),
            )),
        ]
        train = NativeRowAssignment("train-row", "X", 2, 5, "train")
        cal = NativeRowAssignment("cal-row", "copy", 0, 2, "calibration")
        eval_row = NativeRowAssignment("eval-row", "B", 13, 16, "evaluation")
        audit = audit_split_native_row_ranges(assets, assignments=(train, cal, eval_row))
        self.assertEqual(audit["native_rows_by_role"], {"train": 3, "calibration": 1, "evaluation": 3})
        self.assertEqual(audit["native_rows_shared"], {
            "train_calibration": 1, "train_evaluation": 1,
            "calibration_evaluation": 1, "all_three": 1,
        })
        self.assertEqual(audit["native_rows_used"], 5)
        self.assertTrue(audit["cross_role_native_rows_present"])
        self.assertFalse(audit["independent_ancestry_verified"])
        adjacent = audit_split_native_row_ranges(
            assets, assignments=(train, replace(eval_row, start=14))
        )
        self.assertFalse(adjacent["cross_role_native_rows_present"])
        unrelated = audit_split_native_row_ranges(
            assets, assignments=(train, replace(eval_row, asset="prelude", start=2, stop=5))
        )
        self.assertEqual(unrelated["native_rows_used"], 6)
        self.assertFalse(unrelated["cross_role_native_rows_present"])

    def test_against_independent_per_row_expansion(self):
        roots = (NativeRowAsset("X", 2), NativeRowAsset("Y", 2))
        source_rows = tuple(product(("X", "Y"), range(2)))
        roles = ("train", "calibration", "evaluation")
        cases = 0
        for first in product(source_rows, repeat=2):
            a = NativeRowAsset("A", 2, tuple(
                NativeRowMapping(i, i + 1, root, row)
                for i, (root, row) in enumerate(first)
            ))
            for second in product(tuple(product(("X", "Y", "A"), range(2))), repeat=2):
                b = NativeRowAsset("B", 2, tuple(
                    NativeRowMapping(i, i + 1, parent, row)
                    for i, (parent, row) in enumerate(second)
                ))
                reference = {"X": source_rows[:2], "Y": source_rows[2:], "A": first}
                reference["B"] = tuple(reference[parent][row] for parent, row in second)
                for left, right in product(((0, 1), (0, 2), (1, 2)), repeat=2):
                    selected = (("B", left), ("A", (0, 2)), ("B", right))
                    expected = [set(reference[key][slice(*bounds)]) for key, bounds in selected]
                    audit = audit_split_native_row_ranges(
                        (a, b, *roots), assignments=tuple(
                            NativeRowAssignment(role, key, *bounds, role)
                            for (key, bounds), role in zip(selected, roles)
                        )
                    )
                    self.assertEqual(audit["native_rows_by_role"], dict(zip(roles, map(len, expected))))
                    self.assertEqual(audit["native_rows_shared"], {
                        "train_calibration": len(expected[0] & expected[1]),
                        "train_evaluation": len(expected[0] & expected[2]),
                        "calibration_evaluation": len(expected[1] & expected[2]),
                        "all_three": len(expected[0] & expected[1] & expected[2]),
                    })
                    self.assertEqual(audit["native_rows_used"], len(set.union(*expected)))
                    cases += 1
        self.assertEqual(cases, 5184)

    def test_large_rasters_do_not_expand_per_row(self):
        extent = 2**63 - 1
        assets = [NativeRowAsset("native", extent), NativeRowAsset("copy", extent, (
            NativeRowMapping(0, extent, "native", 0),
        ))]
        result = audit_split_native_row_ranges(assets, assignments=(
            NativeRowAssignment("a", "native", 0, extent, "train"),
            NativeRowAssignment("b", "copy", 1, extent, "evaluation"),
        ))
        self.assertEqual(result["native_rows_shared"]["train_evaluation"], extent - 1)
        self.assertEqual(result["native_rows_used"], extent)

    def test_rejects_partial_or_untrustworthy_mapping_and_splits(self):
        source = NativeRowAsset("X", 5)
        mapped = NativeRowAsset("A", 4, (NativeRowMapping(0, 4, "X", 0),))
        train = NativeRowAssignment("a", "X", 0, 3, "train")
        eval_row = NativeRowAssignment("b", "A", 1, 4, "evaluation")
        bad = (
            (source, replace(mapped, mappings=(NativeRowMapping(1, 4, "X", 0),))),
            (source, replace(mapped, mappings=(NativeRowMapping(0, 3, "X", 0),))),
            (source, replace(mapped, mappings=(NativeRowMapping(0, 2, "X", 0),
                                               NativeRowMapping(1, 4, "X", 1)))),
            (source, replace(mapped, mappings=(NativeRowMapping(0, 4, "X", 2),))),
            (source, replace(mapped, mappings=(NativeRowMapping(0, 4, "unknown", 0),))),
            (source, mapped, NativeRowAsset("C", 1, (NativeRowMapping(0, 1, "C", 0),))),
            (source, mapped, source),
            (source, mapped, NativeRowAsset("empty", 0)),
            (source, mapped, NativeRowAsset("a\x00", 1)),
            (source, replace(mapped, mappings=(NativeRowMapping(False, 4, "X", 0),))),
        )
        for assets in bad:
            with self.subTest(assets=assets), self.assertRaises(GroupTimeLineageError):
                audit_split_native_row_ranges(assets, assignments=(train, eval_row))
        for assignments in (
            (train, replace(eval_row, assignment_id="a")),
            (train, replace(eval_row, role=[])),
            (train, replace(eval_row, stop=5)),
            (train, replace(eval_row, start=-1)),
            (train, replace(eval_row, asset="unknown")),
            (train, replace(eval_row, role="calibration")),
        ):
            with self.subTest(assignments=assignments), self.assertRaises(GroupTimeLineageError):
                audit_split_native_row_ranges((source, mapped), assignments=assignments)
        with patch("groupbench.group_time_lineage._MAX_CHECKS", 0):
            with self.assertRaisesRegex(GroupTimeLineageError, "work budget"):
                audit_split_native_row_ranges((source, mapped), assignments=(train, eval_row))


class OrderedCoordinateAssociationTests(TestCase):
    def setUp(self):
        from groupbench.group_time_lineage import (
            CoordinateAxis, CoordinateWindow, audit_ordered_coordinate_association,
        )
        self.axis = CoordinateAxis("frequency", "mHz", "declared VNA lattice")
        self.window = CoordinateWindow
        self.audit = audit_ordered_coordinate_association

    def check_grid(self, reference, observations, optional=(), **updates):
        assumptions = dict(reference_axis=self.axis, observation_axis=self.axis,
                           association_authority="frozen external mapping",
                           optionally_unmatched=optional)
        return self.audit(reference, observations, **(assumptions | updates))

    def test_equal_endpoints_and_size_do_not_cure_wrong_interior(self):
        expected = (0, 10, 20)
        wrong = [self.window(x, x, x) for x in (0, 11, 20)]
        self.assertEqual(self.check_grid(expected, wrong)["status"], "impossible")
        exact = [self.window(x, x, x) for x in expected]
        self.assertEqual(self.check_grid(expected, exact)["status"], "unique")

    def test_optional_ambiguity_and_required_slots(self):
        reference = (0, 10, 20, 30)
        windows = [self.window(0, 0, 0), self.window(15, 10, 20), self.window(30, 30, 30)]
        ambiguous = self.check_grid(reference, windows, (1, 2))
        self.assertEqual(ambiguous["status"], "ambiguous")
        self.assertEqual(ambiguous["association_count_capped_at_two"], 2)
        self.assertEqual(ambiguous["unmatched_reference_count"], 1)
        self.assertFalse(ambiguous["association_authority_independently_verified"])
        self.assertNotIn("association_authority", ambiguous)
        self.assertEqual(self.check_grid(reference, windows, (1,))["status"], "unique")
        self.assertEqual(self.check_grid(reference, windows)["status"], "impossible")

    def test_invalid_declarations_and_resource_limit(self):
        from groupbench.group_time_lineage import CoordinateAxis, GroupTimeLineageError
        reference = (0, 5)
        windows = (self.window(0, 0, 0),)
        cases = [
            ((0, 0), windows, (), {}),
            ((True, 5), windows, (), {}),
            (reference, (self.window(1, 0, 0), self.window(1, 5, 5)), (), {}),
            (reference, (self.window(1, 5, 0),), (), {}),
            (reference, (self.window(1, 5, 1 << 63),), (), {}),
            (reference, windows, (1, 1), {}),
            (reference, windows, (True,), {}),
            (reference, windows, (2,), {}),
            (reference, windows, (), {"association_authority": None}),
            (reference, windows, (), {"observation_axis": CoordinateAxis(
                "frequency", "MHz", "declared VNA lattice")}),
            (reference, windows, (), {"observation_axis": CoordinateAxis(
                "frequency", "mHz", "different origin")}),
            (tuple(range(1001)), tuple(self.window(i, i, i) for i in range(1000)),
             (1000,), {}),
        ]
        for a, b, optional, updates in cases:
            with self.subTest(updates=updates, n=len(a)):
                with self.assertRaises(GroupTimeLineageError):
                    self.check_grid(a, b, optional, **updates)

    def test_exhaustive_increasing_injection_oracle(self):
        from itertools import combinations, product
        reference = (0, 2, 4)
        bounds = ((-1, -1), (0, 0), (0, 2), (0, 4), (1, 3), (2, 4), (4, 4), (5, 7))
        cases = 0
        for m in (1, 2, 3):
            for spec in product(bounds, repeat=m):
                windows = tuple(self.window(i, *bound) for i, bound in enumerate(spec))
                for mask in product((False, True), repeat=len(reference)):
                    optional = tuple(i for i, allowed in enumerate(mask) if allowed)
                    result = self.check_grid(reference, windows, optional)
                    valid = [
                        mapping for mapping in combinations(range(len(reference)), m)
                        if all(allowed or i in mapping for i, allowed in enumerate(mask))
                        and all(lo <= reference[i] <= hi for i, (lo, hi) in zip(mapping, spec))
                    ]
                    self.assertEqual(result["association_count_capped_at_two"], min(len(valid), 2))
                    self.assertEqual(result["unmatched_reference_count"], len(reference) - m
                                     if valid else None)
                    cases += 1
        self.assertEqual(cases, 4672)
