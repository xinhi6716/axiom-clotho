"""Audit declared as-of feature lineage, without values, fitting or I/O."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, fields, is_dataclass
from typing import Literal

from .group_time_plan import (
    ForecastLabelTiming, ForwardLabelTimingAudit, ForwardWindowFold,
    GroupForwardWindowPlan, GroupIdentity, GroupSpan, MAX_TICK, MIN_TICK,
    audit_group_forward_label_timing, plan_group_forward_windows,
)

_MAX_ROWS = 20_000
_MAX_WINDOWS = 64
_MAX_FEATURES = 64
_MAX_REVISIONS = 100_000
_MAX_EDGES = 200_000
_MAX_CHECKS = 1_000_000


class GroupTimeLineageError(ValueError):
    """An incomplete, inconsistent or unsupported declaration."""


@dataclass(frozen=True, slots=True)
class LineageKey:
    """Caller-declared source, physical group, episode, and row/event ID."""

    source: str
    group: GroupIdentity
    episode: str
    id: str


@dataclass(frozen=True, slots=True)
class RevisionRef:
    event: LineageKey
    ordinal: int


@dataclass(frozen=True, slots=True)
class EventRevision:
    ref: RevisionRef
    measured_at: int
    available_at: int
    status: Literal["observed", "derived", "deleted"]
    parents: tuple[RevisionRef, ...] = ()


@dataclass(frozen=True, slots=True)
class ForecastRow:
    key: LineageKey
    origin: int


@dataclass(frozen=True, slots=True)
class FeatureLineage:
    feature: str
    root: RevisionRef


@dataclass(frozen=True, slots=True)
class RowLineage:
    key: LineageKey
    roots: tuple[FeatureLineage, ...]


@dataclass(frozen=True, slots=True)
class GroupTimeLineageAudit:
    protocol: Literal["group-forward-as-of-lineage-v1"]
    n_rows: int
    n_features: int
    n_revisions_declared: int
    n_row_revisions_checked: int
    frozen_timing_roster_matched: bool = False


def _fail(message):
    raise GroupTimeLineageError(message)


def _items(value, *, name, maximum, minimum=1):
    if type(value) not in (tuple, list) or not minimum <= len(value) <= maximum:
        _fail(f"{name} requires an explicit bounded list or tuple.")
    return tuple(value)


def _name(value, name):
    if type(value) is not str or not 1 <= len(value) <= 256 or not value.strip() or value.strip() != value:
        _fail(f"{name} requires a nonblank unpadded string of at most 256 characters.")


def _tick(value):
    if type(value) is not int or not MIN_TICK <= value <= MAX_TICK:
        _fail("Lineage clock coordinates require built-in signed-64-bit integer ticks.")


def _key(value):
    if type(value) is not LineageKey:
        _fail("Lineage keys require a LineageKey.")
    for name in ("source", "episode", "id"):
        _name(getattr(value, name), f"Lineage key {name}")
    _group(value.group)


def _group(value):
    if type(value) is str:
        if not 1 <= len(value) <= 256 or not value.strip():
            _fail("String physical-group identities require nonblank strings of at most 256 characters.")
    elif type(value) is not int or not MIN_TICK <= value <= MAX_TICK:
        _fail("Physical-group identities require a built-in string or signed-64-bit integer.")


def _ref(value):
    if type(value) is not RevisionRef:
        _fail("Lineage links require a RevisionRef.")
    _key(value.event)
    if type(value.ordinal) is not int or not 0 <= value.ordinal <= MAX_TICK:
        _fail("Revision ordinals require nonnegative built-in signed-64-bit integers.")


def _scope(key):
    return key.source, key.group, key.episode


def _same_plan_fields(left, right):
    if type(left) is not type(right):
        return False
    if is_dataclass(right):
        return all(_same_plan_fields(getattr(left, field.name), getattr(right, field.name))
                   for field in fields(right))
    if type(right) is tuple:
        return len(left) == len(right) and all(_same_plan_fields(a, b) for a, b in zip(left, right))
    return left == right


def _checked_plan(plan):
    if type(plan) is not GroupForwardWindowPlan:
        _fail("Expected a whole-group forward window plan.")
    groups = _items(plan.row_groups, name="Plan row groups", maximum=_MAX_ROWS)
    spans = _items(plan.group_spans, name="Plan spans", maximum=len(groups))
    folds = _items(plan.folds, name="Plan folds", maximum=_MAX_WINDOWS)
    if (any(type(value) is not tuple for value in (plan.row_groups, plan.group_spans, plan.folds))
            or len(folds) * (len(groups) + len(spans)) > _MAX_CHECKS):
        _fail("Plan containers or window-by-row/group work are unsupported.")
    _name(plan.clock_id, "Plan clock ID")
    _name(plan.time_unit, "Plan time unit")
    for group in groups:
        _group(group)
    for span in spans:
        if type(span) is not GroupSpan:
            _fail("Expected a GroupSpan.")
        _group(span.group)
    if any(type(fold) is not ForwardWindowFold for fold in folds):
        _fail("Invalid forward-window fold.")
    try:
        # Memberships in a user-constructed dataclass are not trusted.
        rebuilt = plan_group_forward_windows(
            plan.row_groups, group_spans=plan.group_spans,
            windows=tuple(fold.window for fold in folds), gap=plan.gap,
            time_unit=plan.time_unit, clock_id=plan.clock_id,
        )
    except ValueError:
        _fail("The forward-window plan cannot be reconstructed.")
    if not _same_plan_fields(plan, rebuilt):
        _fail("The plan differs from canonical forward-window reconstruction.")
    return rebuilt


def _catalog(revisions, scopes):
    by_ref = {}
    by_event = {}
    edges = 0
    for item in revisions:
        if type(item) is not EventRevision:
            _fail("Evidence records require EventRevision.")
        _ref(item.ref)
        if _scope(item.ref.event) not in scopes:
            _fail("Evidence contains an undeclared source, physical group or episode.")
        _tick(item.measured_at)
        _tick(item.available_at)
        if item.measured_at > item.available_at:
            _fail("A revision cannot become available before it was measured.")
        if type(item.status) is not str or item.status not in ("observed", "derived", "deleted"):
            _fail("A revision has an unsupported status.")
        parents = _items(item.parents, name="Parent revisions", maximum=_MAX_EDGES - edges, minimum=0)
        edges += len(parents)
        if (item.status == "derived") != bool(parents):
            _fail("Derived revisions require parents; observed and deleted revisions cannot have parents.")
        for parent in parents:
            _ref(parent)
        if len(set(parents)) != len(parents):
            _fail("A derived revision repeats a parent.")
        if item.ref in by_ref:
            _fail("Duplicate event revision.")
        by_ref[item.ref] = item, parents
        by_event.setdefault(item.ref.event, []).append(item)

    timelines = {}
    for event, versions in by_event.items():
        versions.sort(key=lambda item: item.ref.ordinal)
        for prev, current in zip(versions, versions[1:]):
            if prev.measured_at != current.measured_at or prev.available_at >= current.available_at:
                _fail("An event requires one measured tick and strictly increasing revision availability.")
        timelines[event] = ([item.available_at for item in versions], versions)
    return by_ref, timelines


def _check_frozen_revision_timing(roster, by_ref):
    roster = _items(roster, name="Frozen revision timing roster", maximum=_MAX_REVISIONS)
    expected = {}
    for entry in roster:
        if type(entry) is not tuple or len(entry) != 3:
            _fail("Frozen timing entries require (RevisionRef, measured tick, available tick).")
        ref, measured, available = entry
        _ref(ref)
        _tick(measured)
        _tick(available)
        if measured > available:
            _fail("A frozen revision cannot become available before it was measured.")
        if ref in expected:
            _fail("Duplicate revision in the frozen timing roster.")
        expected[ref] = (measured, available)
    if expected.keys() != by_ref.keys():
        _fail("Declared revisions must exactly match the frozen timing roster.")
    for ref, ticks in expected.items():
        revision, _ = by_ref[ref]
        if ticks != (revision.measured_at, revision.available_at):
            _fail("Revision clocks differ from the frozen timing roster.")


def audit_group_time_lineage(
    plan: GroupForwardWindowPlan, *, clock_id: str, time_unit: str,
    features: tuple[str, ...], rows: tuple[ForecastRow, ...],
    lineage: tuple[RowLineage, ...], revisions: tuple[EventRevision, ...],
    expected_revision_timing: tuple[tuple[RevisionRef, int, int], ...] | None = None,
) -> GroupTimeLineageAudit:
    """Check declared selected revisions against their row's historical snapshot.

    Every plan row, ordered independently of the evidence, must have one root
    per declared feature, with cutoff inside its plan group span. A selected
    root or ancestor must be the last version strictly before that cutoff;
    a revision at the cutoff is unresolved. Each used parent must strictly
    precede its child's availability and share source, group, and episode.
    Optionally bind the entire catalog to an independently frozen sequence
    of (ref, measured_at, available_at) tuples. This detects omissions and
    clock changes against that declaration, not independent clock provenance,
    status or ancestry authenticity. Without this input, an omitted correction
    is not detectable. No sync between independent clocks, labels, values,
    fit or I/O.
    """
    plan = _checked_plan(plan)
    _name(clock_id, "Clock ID")
    _name(time_unit, "Time unit")
    if clock_id != plan.clock_id or time_unit != plan.time_unit:
        _fail("Lineage clock and unit must match the plan.")
    features = _items(features, name="Features", maximum=_MAX_FEATURES)
    for feature in features:
        _name(feature, "Feature names")
    if len(set(features)) != len(features):
        _fail("Feature names must be unique.")
    size = len(plan.row_groups)
    rows = _items(rows, name="Rows", minimum=size, maximum=size)
    lineage = _items(lineage, name="Row lineage", minimum=size, maximum=size)
    revisions = _items(revisions, name="Event revisions", maximum=_MAX_REVISIONS)
    if size * len(features) > _MAX_CHECKS:
        _fail("Declared feature cells exceed the audit work bound.")

    spans = {span.group: span for span in plan.group_spans}
    keys = set()
    roots_by_row = []
    for group, row, binding in zip(plan.row_groups, rows, lineage):
        if type(row) is not ForecastRow or type(binding) is not RowLineage:
            _fail("Each row requires ForecastRow and RowLineage records.")
        _key(row.key)
        _key(binding.key)
        if row.key != binding.key or row.key.group != group or row.key in keys:
            _fail("Duplicate, out-of-order or mismatched forecast row.")
        keys.add(row.key)
        _tick(row.origin)
        if not spans[group].start <= row.origin <= spans[group].end:
            _fail("Forecast origin must lie inside its declared group span.")
        roots = _items(binding.roots, name="Feature roots", minimum=len(features), maximum=len(features))
        for feature, root in zip(features, roots):
            if type(root) is not FeatureLineage:
                _fail("Feature roots require named FeatureLineage records.")
            _name(root.feature, "Feature lineage name")
            if root.feature != feature:
                _fail("Feature lineage names do not match the ordered feature list.")
            _ref(root.root)
        roots_by_row.append(tuple(root.root for root in roots))

    by_ref, timelines = _catalog(revisions, {_scope(key) for key in keys})
    if expected_revision_timing is not None:
        _check_frozen_revision_timing(expected_revision_timing, by_ref)
    checks = visited_count = 0
    for row, roots in zip(rows, roots_by_row):
        pending = list(roots)
        seen = set()
        while pending:
            ref = pending.pop()
            checks += 1
            if checks > _MAX_CHECKS:
                _fail("Lineage ancestry exceeds the audit work bound.")
            if ref in seen:
                continue
            if _scope(ref.event) != _scope(row.key):
                _fail("A feature refers outside its source, physical group or episode.")
            if ref not in by_ref:
                _fail("A feature or ancestor revision is missing from the declaration.")
            item, parents = by_ref[ref]
            ticks, versions = timelines[ref.event]
            i = bisect_left(ticks, row.origin)
            if i < len(ticks) and ticks[i] == row.origin:
                _fail("An event revision at the forecast cutoff has unresolved order.")
            if i == 0 or versions[i - 1].ref != ref:
                _fail("A feature or ancestor is not the latest revision visible before its cutoff.")
            if item.status == "deleted":
                _fail("A feature or ancestor uses a deleted event.")
            for parent in parents:
                if (parent not in by_ref
                        or by_ref[parent][0].available_at >= item.available_at):
                    _fail("A derived feature requires parents available strictly before its publication.")
            pending.extend(parents)
            seen.add(ref)
            visited_count += 1

    return GroupTimeLineageAudit(
        "group-forward-as-of-lineage-v1", size, len(features), len(revisions), visited_count,
        frozen_timing_roster_matched=expected_revision_timing is not None,
    )



@dataclass(frozen=True, slots=True)
class JointForecastTimingAudit:
    """Validated feature and label metadata at identical ordered origins."""

    feature_lineage: GroupTimeLineageAudit
    label_timing: ForwardLabelTimingAudit


def audit_joint_forecast_timing(
    plan: GroupForwardWindowPlan, *, clock_id: str, time_unit: str,
    features: tuple[str, ...], rows: tuple[ForecastRow, ...],
    lineage: tuple[RowLineage, ...], revisions: tuple[EventRevision, ...],
    horizon: int, labels: list[ForecastLabelTiming] | tuple[ForecastLabelTiming, ...],
    expected_revision_timing: tuple[tuple[RevisionRef, int, int], ...] | None = None,
) -> JointForecastTimingAudit:
    """Check that the feature cutoff and label horizon use the same origin.

    Each component checks every row against the same forward plan and clock.
    Then their origins must agree exactly by canonical row position. Label
    timing does not carry an independent physical row identity; callers must
    supply correctly bound label metadata. No target values, fit or scoring
    are involved, and matching declarations cannot verify acquisition facts.
    """
    feature_report = audit_group_time_lineage(
        plan, clock_id=clock_id, time_unit=time_unit, features=features, rows=rows,
        lineage=lineage, revisions=revisions, expected_revision_timing=expected_revision_timing,
    )
    label_report = audit_group_forward_label_timing(
        plan, clock_id=clock_id, time_unit=time_unit, horizon=horizon, labels=labels,
    )
    for position, (feature_row, label_row) in enumerate(zip(rows, labels)):
        if feature_row.origin != label_row.forecast_origin:
            _fail(f"Feature cutoff and label forecast origin differ at row position {position}.")
    return JointForecastTimingAudit(feature_report, label_report)


def audit_split_raw_ancestors(nodes, *, row_assignments, raw_origin_aliases=None):
    """Count transitive shared raw origins across independently fixed splits.

    Nodes are (node ID, None for a raw observation or nonempty tuple of
    parent IDs for a derivation). Assignments are (row ID, node ID, role),
    using train, calibration, or evaluation. Every contributing physical
    observation and all derivation edges must be independently recorded.
    Optionally supply a separately frozen, complete (raw node ID, canonical
    origin ID) roster to count duplicate exports of a declared observation
    under distinct raw IDs. Even unused raw nodes need exactly one explicit
    mapping. Shared membership is counted once per canonical origin after
    unioning roles. No aliases or shared calibration exceptions are inferred.
    Counts cannot establish completeness or independence of disjoint roots.
    The report contains aggregates, no IDs, outcomes or fits.
    """
    def id_ok(value):
        return (type(value) is str and 1 <= len(value) <= 256 and value == value.strip()
                and all(ord(c) >= 32 and ord(c) != 127 and not 0xD800 <= ord(c) <= 0xDFFF
                        for c in value))

    if type(nodes) not in (tuple, list) or not 1 <= len(nodes) <= _MAX_REVISIONS:
        _fail("Raw ancestry graph must be a bounded nonempty sequence.")
    parents, child_counts, total_edges = {}, {}, 0
    for entry in nodes:
        if type(entry) is not tuple or len(entry) != 2 or not id_ok(entry[0]):
            _fail("Ancestry node must declare an ID and raw or derived parents.")
        key, upstream = entry
        if key in parents:
            _fail("Duplicate ancestry node ID.")
        if upstream is not None:
            if type(upstream) is not tuple or not 1 <= len(upstream) <= _MAX_EDGES - total_edges:
                _fail("Derived nodes require a nonempty bounded parent tuple.")
            if not all(map(id_ok, upstream)) or len(set(upstream)) != len(upstream):
                _fail("Derived nodes require distinct valid parent IDs.")
            total_edges += len(upstream)
        parents[key] = upstream
        child_counts[key] = 0
    for upstream in parents.values():
        for p in upstream or ():
            if p not in child_counts:
                _fail("Ancestry graph contains an undeclared parent.")
            child_counts[p] += 1

    alias_by_raw = {}
    if raw_origin_aliases is not None:
        raw_nodes = {key for key, upstream in parents.items() if upstream is None}
        if (type(raw_origin_aliases) not in (tuple, list)
                or len(raw_origin_aliases) != len(raw_nodes)):
            _fail("Canonical origin roster must match the complete raw node inventory.")
        for entry in raw_origin_aliases:
            if (type(entry) is not tuple or len(entry) != 2 or not all(map(id_ok, entry))
                    or entry[0] not in raw_nodes or entry[0] in alias_by_raw):
                _fail("Canonical origin roster requires one valid origin for each distinct raw node.")
            raw_id, origin_id = entry
            alias_by_raw[raw_id] = origin_id

    if type(row_assignments) not in (tuple, list) or not 1 <= len(row_assignments) <= _MAX_ROWS:
        _fail("Ancestry audit needs a bounded nonempty split roster.")
    roles = {"train": 1, "calibration": 2, "evaluation": 4}
    masks = dict.fromkeys(parents, 0)
    row_ids, row_counts = set(), dict.fromkeys(roles, 0)
    for entry in row_assignments:
        if type(entry) is not tuple or len(entry) != 3 or not all(map(id_ok, entry)):
            _fail("Split roster entries require row ID, node ID and role.")
        row_id, key, role = entry
        if row_id in row_ids or key not in masks or role not in roles:
            _fail("Split roster has a duplicate row, unknown node, or invalid role.")
        row_ids.add(row_id)
        row_counts[role] += 1
        masks[key] |= roles[role]
    if not row_counts["train"] or not row_counts["evaluation"]:
        _fail("Split roster needs both training and evaluation rows.")

    # Visit descendants first, so each parent receives all role bits once
    # its last child is processed. Multiple paths through a diamond do not
    # duplicate counts, and an unused cycle still makes the graph invalid.
    stack = [key for key, n in child_counts.items() if not n]
    visited = 0
    root_masks = [0] * 8
    canonical_masks = {}
    while stack:
        key = stack.pop()
        visited += 1
        upstream = parents[key]
        if upstream is None:
            root_masks[masks[key]] += 1
            if raw_origin_aliases is not None:
                canonical = alias_by_raw[key]
                canonical_masks[canonical] = canonical_masks.get(canonical, 0) | masks[key]
            continue
        for p in upstream:
            masks[p] |= masks[key]
            child_counts[p] -= 1
            if not child_counts[p]:
                stack.append(p)
    if visited != len(parents):
        _fail("Ancestry graph contains a cycle.")

    def scope_counts(counts):
        return {
            "by_role": {
                name: sum(count for mask, count in enumerate(counts) if bit & mask)
                for name, bit in roles.items()
            },
            "shared": {
                "train_calibration": counts[3] + counts[7],
                "train_evaluation": counts[5] + counts[7],
                "calibration_evaluation": counts[6] + counts[7],
                "all_three": counts[7],
            },
            "used": sum(counts[1:]),
        }

    raw = scope_counts(root_masks)
    result = {
        "assigned_rows": row_counts,
        "raw_ancestors_by_role": raw["by_role"],
        "raw_ancestors_shared": raw["shared"],
        "raw_ancestors_used": raw["used"],
        "independent_ancestry_verified": False,
    }
    if raw_origin_aliases is not None:
        combined = [0] * 8
        for mask in canonical_masks.values():
            combined[mask] += 1
        result["canonical_origin_audit"] = {
            "declared_raw_nodes": len(alias_by_raw),
            "declared_origins": len(canonical_masks),
            **scope_counts(combined),
        }
    return result
