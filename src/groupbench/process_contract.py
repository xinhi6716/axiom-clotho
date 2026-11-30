"""Opt-in process declaration checks, not scientific validation or ML admission.

No I/O, fitting, repairs, row dropping, physical inference or source retrieval.
Only caller-declared roles, identities, availability and bounded exact arithmetic
are checked. Output contains fixed codes and positions, never input values.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
import unicodedata

from .quantity_contract import QuantityDeclaration, normalize_decimal_tokens


MAX_RECORDS = 20_000
MAX_FEATURES = 100
MAX_ISSUES = 1_000
MAX_CYCLES = 1_000_000_000
MAX_QUARANTINE_SCOPES = 1_000
MAX_SCOPE_REFERENCES = 20_000
_ROLES = frozenset({"substrate", "stage", "precursor_vessel", "reactor"})
_BASES = frozenset({"measured", "setpoint", "reported_unspecified"})
_METHODS = frozenset({"steady_growth_slope", "total_thickness_div_cycles"})
_FEATURE_ROLES = frozenset({"process_setting", "material_identity", "postprocess_measurement",
                            "computed_target", "identifier", "unknown"})
_AVAILABILITY = frozenset({"before_process", "after_process", "unknown"})
_ABSOLUTE_ZERO = {"K": Fraction(0), "degC": Fraction(-27315, 100)}
_LENGTH_UNITS = {"angstrom": 1, "nm": 10}
_GROWTH_UNITS = {"angstrom/cycle": 1, "nm/cycle": 10}
_UNKNOWN_IDENTITIES = frozenset({"unknown", "unreported", "not_reported"})
_TOKEN = QuantityDeclaration("scalar", "decimal_token", "literal", "caller_declared", "dimensionless", "1")


def _text(value):
    return (type(value) is str and 1 <= len(value) <= 256 and value == value.strip()
            and not any(unicodedata.category(c) in ("Cc", "Cs") for c in value))


def _member(value, choices):
    return type(value) is str and value in choices


def _identity(value):
    return _text(value) and value.casefold() not in _UNKNOWN_IDENTITIES


def _fraction(token):
    # Reuse the established 256-character / 64-digit / exponent-200 contract.
    # Fraction preserves exactness regardless of the global Decimal context.
    return Fraction(normalize_decimal_tokens([token], _TOKEN)[0])


@dataclass(frozen=True)
class ProcessFeatureDeclaration:
    column: str
    role: str
    availability: str


@dataclass(frozen=True)
class ALDExperimentalContract:
    temperature_role: str
    temperature_basis: str
    target_method: str
    target_column: str
    features: tuple[ProcessFeatureDeclaration, ...] = ()
    derived_target_tolerance_angstrom_per_cycle: str = "0"

    def __post_init__(self):
        if (not _member(self.temperature_role, _ROLES)
                or not _member(self.temperature_basis, _BASES)
                or not _member(self.target_method, _METHODS) or not _text(self.target_column)):
            raise ValueError("Contract requires explicit supported temperature role/basis, experimental target method and bounded target column.")
        if type(self.features) is not tuple or len(self.features) > MAX_FEATURES:
            raise ValueError("Contract features must be a tuple of at most 100 declarations.")
        seen = set()
        for feature in self.features:
            if (type(feature) is not ProcessFeatureDeclaration or not _text(feature.column)
                    or not _member(feature.role, _FEATURE_ROLES)
                    or not _member(feature.availability, _AVAILABILITY)):
                raise ValueError("Feature declarations require bounded columns and supported role/availability values.")
            if feature.column in seen:
                raise ValueError("Selected feature declarations must have unique columns.")
            seen.add(feature.column)
        try:
            tolerance = _fraction(self.derived_target_tolerance_angstrom_per_cycle)
        except ValueError:
            raise ValueError("Derived-target tolerance must be bounded nonnegative decimal text in angstrom/cycle.") from None
        if tolerance < 0:
            raise ValueError("Derived-target tolerance must be bounded nonnegative decimal text in angstrom/cycle.")


@dataclass(frozen=True)
class ThicknessCycleDerivation:
    thickness: str
    thickness_unit: str
    cycle_count: int
    source_id: str
    source_version: str
    source_locator: str
    condition_id: str


@dataclass(frozen=True)
class ALDObservation:
    source_id: str | None
    source_version: str | None
    source_locator: str | None
    condition_id: str | None
    temperature: str
    temperature_unit: str
    temperature_role: str
    temperature_basis: str
    temperature_condition_id: str | None
    target: str
    target_unit: str
    target_method: str
    target_condition_id: str | None
    observation_kind: str
    evidence_scope: str
    batch_id: str | None
    replicate_id: str | None
    derivation: ThicknessCycleDerivation | None = None


def preview_ald_contract(records, *, contract, check_absolute_temperature=False,
                         check_nonnegative_derived_thickness=False,
                         check_consistent_temperature_setpoints=False):
    """Return declaration conflicts for a bounded list/tuple of observations.

    Inputs and frozen declarations are rechecked on every call. Missing or
    unsupported metadata is flagged, never guessed. A conflict-free report is
    not evidence that declarations are true, source-verified or independent.
    No output row subset or model-ready table is produced. With the explicit
    temperature check, a finite valid token strictly below absolute zero in
    its declared unit is flagged. The independent thickness check flags strictly
    negative declared total thickness and its derived average; it does not
    constrain steady slopes or mutate values. The setpoint consistency check
    compares exact temperatures within a declared source/version/condition.
    It never equates measured temperatures. The default remains declaration-only.
    """
    if type(check_absolute_temperature) is not bool:
        raise ValueError("check_absolute_temperature must be an explicit bool.")
    if type(check_nonnegative_derived_thickness) is not bool:
        raise ValueError("check_nonnegative_derived_thickness must be an explicit bool.")
    if type(check_consistent_temperature_setpoints) is not bool:
        raise ValueError("check_consistent_temperature_setpoints must be an explicit bool.")
    if type(contract) is not ALDExperimentalContract:
        raise ValueError("An explicit ALDExperimentalContract is required.")
    ALDExperimentalContract.__post_init__(contract)
    if type(records) not in (list, tuple) or not 1 <= len(records) <= MAX_RECORDS:
        raise ValueError("Observations must be a nonempty list or tuple of at most 20,000 records.")
    if any(type(record) is not ALDObservation for record in records):
        raise ValueError("Every observation must be an ALDObservation, not an inferred mapping or arbitrary object.")
    tolerance = _fraction(contract.derived_target_tolerance_angstrom_per_cycle)
    issues, counts, flagged_rows, flagged_features = [], Counter(), set(), set()

    def add(code, field, *, row=None, feature=None):
        counts[code] += 1
        if row is not None:
            flagged_rows.add(row)
        if feature is not None:
            flagged_features.add(feature)
        if len(issues) < MAX_ISSUES:
            issues.append({"code": code, "field": field, "row_position": row,
                           "feature_position": feature})

    for position, feature in enumerate(contract.features):
        if feature.column == contract.target_column:
            add("target_selected_as_feature", "feature.column", feature=position)
        if feature.role not in {"process_setting", "material_identity"}:
            add("feature_role_not_preprocess", "feature.role", feature=position)
        if feature.availability != "before_process":
            add("feature_not_available_before_process", "feature.availability", feature=position)

    identities = defaultdict(list)
    setpoints = defaultdict(list)
    for position, record in enumerate(records):
        valid_ids = {}
        for field in ("source_id", "source_version", "source_locator", "condition_id",
                      "temperature_condition_id", "target_condition_id"):
            valid_ids[field] = _identity(getattr(record, field))
            if not valid_ids[field]:
                add("missing_or_invalid_provenance", field, row=position)
        independence_key = {}
        for field in ("batch_id", "replicate_id"):
            value = getattr(record, field)
            if value is None or (type(value) is str and value.casefold() in _UNKNOWN_IDENTITIES):
                add("unknown_independence_metadata", field, row=position)
                independence_key[field] = None
            elif _identity(value):
                independence_key[field] = value
            else:
                add("invalid_independence_metadata", field, row=position)
        if _member(record.observation_kind, {"simulation", "theory", "unknown"}):
            add("nonexperimental_or_unknown_observation", "observation_kind", row=position)
        elif not _member(record.observation_kind, {"experimental"}):
            add("unsupported_observation_kind", "observation_kind", row=position)
        if _member(record.evidence_scope, {"abstract", "snippet", "unknown"}):
            add("limited_or_unknown_source_scope", "evidence_scope", row=position)
        elif not _member(record.evidence_scope, {"full_text"}):
            add("unsupported_evidence_scope", "evidence_scope", row=position)
        for field, expected, choices in (
            ("temperature_role", contract.temperature_role, _ROLES),
            ("temperature_basis", contract.temperature_basis, _BASES),
            ("target_method", contract.target_method, _METHODS),
        ):
            value = getattr(record, field)
            if not _member(value, choices):
                add("unknown_or_unsupported_declaration", field, row=position)
            elif value != expected:
                add("declared_role_or_method_mismatch", field, row=position)
        for field in ("temperature_condition_id", "target_condition_id"):
            if valid_ids["condition_id"] and valid_ids[field] and getattr(record, field) != record.condition_id:
                add("condition_identity_mismatch", field, row=position)
        if _member(record.temperature_basis, {"reported_unspecified"}):
            add("unknown_temperature_basis", "temperature_basis", row=position)

        temperature_unit_ok = _member(record.temperature_unit, _ABSOLUTE_ZERO)
        if not temperature_unit_ok:
            add("unsupported_temperature_unit", "temperature_unit", row=position)
        try:
            temperature = _fraction(record.temperature)
        except ValueError:
            add("invalid_decimal_token", "temperature", row=position)
        else:
            if (check_absolute_temperature and temperature_unit_ok
                    and temperature < _ABSOLUTE_ZERO[record.temperature_unit]):
                add("temperature_below_absolute_zero", "temperature", row=position)
            if (check_consistent_temperature_setpoints and temperature_unit_ok
                    and contract.temperature_basis == "setpoint"
                    and _member(record.temperature_basis, {"setpoint"})
                    and _member(record.temperature_role, {contract.temperature_role})
                    and all(valid_ids[name] for name in ("source_id", "source_version", "condition_id",
                                                        "temperature_condition_id"))
                    and record.temperature_condition_id == record.condition_id):
                key = (record.source_id, record.source_version, record.condition_id)
                setpoints[key].append((position, temperature - _ABSOLUTE_ZERO[record.temperature_unit]))
        target = None
        if not _member(record.target_unit, _GROWTH_UNITS):
            add("unsupported_growth_unit", "target_unit", row=position)
        try:
            target = _fraction(record.target)
        except ValueError:
            add("invalid_decimal_token", "target", row=position)

        if _member(record.target_method, {"total_thickness_div_cycles"}):
            if (check_nonnegative_derived_thickness and target is not None
                    and _member(record.target_unit, _GROWTH_UNITS) and target < 0):
                add("negative_derived_average", "target", row=position)
            recipe = record.derivation
            if type(recipe) is not ThicknessCycleDerivation:
                add("missing_or_invalid_derivation", "derivation", row=position)
            else:
                recipe_ids = {}
                for field in ("source_id", "source_version", "source_locator", "condition_id"):
                    recipe_ids[field] = _identity(getattr(recipe, field))
                    if not recipe_ids[field]:
                        add("missing_or_invalid_provenance", "derivation." + field, row=position)
                for field in ("source_id", "source_version", "condition_id"):
                    if valid_ids[field] and recipe_ids[field] and getattr(recipe, field) != getattr(record, field):
                        add("derivation_identity_mismatch", "derivation." + field, row=position)
                unit_ok = _member(recipe.thickness_unit, _LENGTH_UNITS)
                if not unit_ok:
                    add("unsupported_thickness_unit", "derivation.thickness_unit", row=position)
                cycles_ok = type(recipe.cycle_count) is int and 1 <= recipe.cycle_count <= MAX_CYCLES
                if not cycles_ok:
                    add("invalid_cycle_count", "derivation.cycle_count", row=position)
                thickness = None
                try:
                    thickness = _fraction(recipe.thickness)
                except ValueError:
                    add("invalid_decimal_token", "derivation.thickness", row=position)
                if check_nonnegative_derived_thickness and thickness is not None and unit_ok and thickness < 0:
                    add("negative_total_thickness", "derivation.thickness", row=position)
                if target is not None and _member(record.target_unit, _GROWTH_UNITS) and thickness is not None and unit_ok and cycles_ok:
                    expected = thickness * _LENGTH_UNITS[recipe.thickness_unit] / recipe.cycle_count
                    actual = target * _GROWTH_UNITS[record.target_unit]
                    if abs(actual - expected) > tolerance:
                        add("derived_target_arithmetic_mismatch", "target", row=position)
        elif record.derivation is not None:
            add("derivation_not_applicable_to_method", "derivation", row=position)

        # Locators and source versions do not create a new physical sample.
        # Unknown replicates share a key and remain explicitly flagged above.
        if (valid_ids["source_id"] and valid_ids["condition_id"]
                and len(independence_key) == 2):
            key = (record.source_id, record.condition_id,
                   independence_key["batch_id"], independence_key["replicate_id"])
            identities[key].append(position)
    for positions in identities.values():
        if len(positions) > 1:
            for position in positions:
                add("repeated_declared_observation_identity", "declared_identity", row=position)

    for declarations in setpoints.values():
        if len({kelvin for _, kelvin in declarations}) > 1:
            for position, _ in declarations:
                add("conflicting_temperature_setpoints", "temperature", row=position)

    total = sum(counts.values())
    return {
        "schema_version": "1.0", "kind": "ald_declaration_preview",
        "action": "validation_only_no_data_changes", "training_admission": "not_performed",
        "status": "declaration_issues_found" if total else "no_declared_conflicts",
        "n_rows": len(records), "n_selected_features": len(contract.features),
        "n_rows_with_issues": len(flagged_rows),
        "n_feature_declarations_with_issues": len(flagged_features), "issue_count": total,
        "issue_counts": dict(sorted(counts.items())), "issues": issues,
        "issues_truncated": total > len(issues), "max_returned_issues": MAX_ISSUES,
        "limitations": [
            "Caller declarations are not verified against source documents or physical reality.",
            "Availability declarations do not prove freedom from leakage or causal validity.",
            "Exact declared identities do not establish independent samples or detect source aliases.",
            "Arithmetic agreement does not establish steady-state growth, measurement uncertainty or accuracy.",
            "No rows are repaired, dropped, admitted to training, or assigned inferred groups.",
        ],
    }


@dataclass(frozen=True)
class ObservationEvidenceKey:
    """Metadata only; no quantity values or implied specimen identity."""

    source_id: str
    recipe_group_id: str
    endpoint_name: str


@dataclass(frozen=True)
class QuarantineScope:
    """One caller-declared unresolved conflict, not a general source issue.

    The named endpoints apply to every named recipe group in this source.
    None means the endpoint mapping is unknown, never an empty quarantine.
    Split nonrectangular scopes into separate declarations.
    """

    source_id: str
    recipe_group_ids: tuple[str, ...]
    endpoint_names: tuple[str, ...] | None


def preview_evidence_quarantine(observations, *, unresolved_scopes):
    """Check whether exact declared quarantined quantities remain in inventory.

    This checks the supplied inventory regardless of downstream ML admission.
    Scope selection and endpoint mapping are explicit caller decisions. It does
    not read values, resolve evidence, infer aliases, remove rows, or establish
    provenance, paired specimens, independent samples or training eligibility.
    """
    if type(observations) not in (list, tuple) or len(observations) > MAX_RECORDS:
        raise ValueError("Observation metadata must be a list or tuple of at most 20,000 rows.")
    if type(unresolved_scopes) not in (list, tuple) or len(unresolved_scopes) > MAX_QUARANTINE_SCOPES:
        raise ValueError("Unresolved scopes must be an explicit list or tuple of at most 1,000 declarations.")

    # Validate everything before constructing any report. No arbitrary object,
    # iterator, mapping, or dataclass subclass can supply inferred identities.
    missing = object()  # Distinct from an explicitly unknown endpoint mapping.
    for row in observations:
        if (type(row) is not ObservationEvidenceKey
                or not all(_identity(getattr(row, field, missing)) for field in
                           ("source_id", "recipe_group_id", "endpoint_name"))):
            raise ValueError("Observation evidence keys require bounded explicit source, recipe group and endpoint identities.")
    references = 0
    for scope in unresolved_scopes:
        if type(scope) is not QuarantineScope or not _identity(getattr(scope, "source_id", missing)):
            raise ValueError("Each unresolved scope requires a QuarantineScope with an explicit source identity.")
        for field in ("recipe_group_ids", "endpoint_names"):
            values = getattr(scope, field, missing)
            if field == "endpoint_names" and values is None:
                continue
            if (type(values) is not tuple or not 1 <= len(values) <= MAX_SCOPE_REFERENCES
                    or not all(_identity(value) for value in values)):
                raise ValueError("Scope members must be nonempty bounded tuples of explicit identities; only endpoint mapping may be None.")
            if len(set(values)) != len(values):
                raise ValueError("Members within each scope declaration must be unique.")
            references += len(values)
            if references > MAX_SCOPE_REFERENCES:
                raise ValueError("The total declared group and endpoint references must not exceed 20,000.")

    # Index only observed keys. Never expand a group x endpoint Cartesian product.
    indexed = defaultdict(lambda: defaultdict(list))
    for position, row in enumerate(observations):
        indexed[(row.source_id, row.recipe_group_id)][row.endpoint_name].append(position)

    issues, counts = [], Counter()
    matched_keys, potential_groups = set(), set()
    matched_rows = potential_rows = unmapped_scopes = 0

    for scope_position, scope in enumerate(unresolved_scopes):
        if scope.endpoint_names is None:
            unmapped_scopes += 1
            counts["scope_endpoint_mapping_not_established"] += 1
            if len(issues) < MAX_ISSUES:
                issues.append({"code": "scope_endpoint_mapping_not_established",
                               "field": "scope.endpoint_names",
                               "scope_position": scope_position, "row_position": None})
            for group in scope.recipe_group_ids:
                group_key = (scope.source_id, group)
                if group_key in indexed and group_key not in potential_groups:
                    potential_groups.add(group_key)
                    potential_rows += sum(map(len, indexed[group_key].values()))
            continue
        endpoints = set(scope.endpoint_names)
        for group in scope.recipe_group_ids:
            group_key = (scope.source_id, group)
            observed = indexed.get(group_key)
            if not observed:
                continue
            items = observed.items()
            if len(endpoints) * 4 <= len(observed):
                # Narrow declarations need not rescan all observed endpoints.
                # Keep the insertion order used in capped issue previews.
                items = sorted(((endpoint, observed[endpoint]) for endpoint in endpoints
                                if endpoint in observed), key=lambda item: item[1][0])
            for endpoint, positions in items:
                if endpoint not in endpoints:
                    continue
                key = (*group_key, endpoint)
                count = len(positions)
                if key not in matched_keys:
                    matched_keys.add(key)
                    matched_rows += count
                # Keep exact match counts across overlapping scopes without
                # visiting a row again just to count it after the preview cap.
                counts["quarantined_observation_present"] += count
                remaining = MAX_ISSUES - len(issues)
                if remaining:
                    issues.extend({"code": "quarantined_observation_present",
                                   "field": "observation_evidence_key",
                                   "scope_position": scope_position, "row_position": position}
                                  for position in positions[:remaining])

    total = sum(counts.values())
    status = ("quarantine_violation_found" if matched_rows else
              "mapping_not_established" if unmapped_scopes else "no_declared_quarantine_matches")
    return {
        "schema_version": "1.0", "kind": "evidence_quarantine_preview",
        "action": "audit_only_no_data_changes", "training_admission": "not_performed",
        "status": status, "n_observation_rows": len(observations),
        "n_unresolved_scopes": len(unresolved_scopes), "n_unmapped_scopes": unmapped_scopes,
        "n_rows_with_quarantine_matches": matched_rows,
        "n_rows_in_unmapped_scope_groups": potential_rows,
        "issue_count": total, "issue_counts": dict(sorted(counts.items())), "issues": issues,
        "issues_truncated": total > len(issues), "max_returned_issues": MAX_ISSUES,
        "limitations": [
            "Only supplied unresolved scopes and exact identities are checked; registry completeness and source truth are not verified.",
            "Scope membership and endpoint mapping are caller declarations, not inferred from text or quantity values.",
            "Unmapped scope groups indicate potential relevance, not confirmed quarantined quantities or safe remaining rows.",
            "Counts describe metadata rows and declared conflict matches, not independent specimens or scientifically admissible samples.",
            "No rows are repaired, removed, admitted to training, or linked as paired physical specimens.",
        ],
    }


@dataclass(frozen=True)
class BondedTrackAttempt:
    """Disposition and height for one declared track, not an inferred outcome."""

    attempt_id: str
    bonding: str
    height_mm: str | None = None


@dataclass(frozen=True)
class BondedTrackSummary:
    attempted: int
    bonded: int
    failed_bond: int
    unknown_bond: int
    measured_bonded_height: int
    mean_measured_bonded_height_mm: Fraction | None
    bonding_fraction_bounds: tuple[Fraction, Fraction]
    qualified_fraction_bounds: tuple[Fraction, Fraction]


def summarize_bonded_track_attempts(attempt_ids, records, *, height_window_mm):
    """Describe bonding and meeting a frozen height requirement over all attempts.

    Only a bonded track with measured height can be confirmed to meet the closed window.
    A confirmed lack of bond is a failure for this composite endpoint, not a
    measured height of zero. Missing assessment contributes an unknown, and
    omitted IDs fail rather than being silently treated as missing. Units,
    metrology, and physical identities are caller declarations. The exact
    finite-roster bounds are not confidence intervals.
    """
    if (type(attempt_ids) not in (tuple, list) or type(records) not in (tuple, list)
            or not 1 <= len(attempt_ids) <= MAX_RECORDS or len(records) != len(attempt_ids)
            or any(not _identity(i) for i in attempt_ids)
            or len(set(attempt_ids)) != len(attempt_ids)):
        raise ValueError("Provide the complete, unique declared track roster and one record per attempt.")
    if type(height_window_mm) not in (list, tuple) or len(height_window_mm) != 2:
        raise ValueError("Height window needs its ordered lower and upper limits in mm.")
    lo, hi = map(_fraction, height_window_mm)
    if lo < 0 or lo > hi:
        raise ValueError("Height window must be ordered and nonnegative.")
    pending = set(attempt_ids)
    bonded = failed = unknown = measured = hits = 0
    total_height = Fraction(0)
    for record in records:
        if (type(record) is not BondedTrackAttempt or not _identity(record.attempt_id)
                or record.attempt_id not in pending or not _member(record.bonding, ("bonded", "failed", "unknown"))):
            raise ValueError("Track records must match the exact declared attempts and supported dispositions.")
        pending.remove(record.attempt_id)
        if record.bonding != "bonded":
            if record.height_mm is not None:
                raise ValueError("An unbonded or unclassified attempt may not supply bonded-track height.")
            if record.bonding == "failed":
                failed += 1
            else:
                unknown += 1
            continue
        bonded += 1
        if record.height_mm is not None:
            height = _fraction(record.height_mm)
            if height < 0:
                raise ValueError("Measured bonded-track height must be nonnegative.")
            measured += 1
            total_height += height
            hits += lo <= height <= hi
    n = len(attempt_ids)
    return BondedTrackSummary(n, bonded, failed, unknown, measured,
                              total_height / measured if measured else None,
                              (Fraction(bonded, n), Fraction(bonded + unknown, n)),
                              (Fraction(hits, n), Fraction(hits + (bonded - measured) + unknown, n)))


@dataclass(frozen=True)
class TwoFactorDesignSupport:
    """Structural support only; all returned level positions are zero-based."""

    n_records: int
    n_distinct_cells: int
    design_rank: int
    full_design_rank: int
    within_cell_residual_df: int
    distinct_cell_additivity_df: int
    # Counts in declaration position order, with unrepresented cells omitted.
    cell_counts: tuple[tuple[int, int, int], ...]
    # Each component is (factor A level positions, factor B level positions).
    # Unrepresented levels appear as their own singleton components.
    components: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]


def audit_two_factor_additive_design(records, *, a_levels, b_levels) -> TwoFactorDesignSupport:
    """Inspect recorded factor support without response values or model fitting.

    Declare each factor's levels as ordered, unique, non-placeholder strings.
    Each ordered record is a pair (A level, B level), one per response-bearing
    record; repeated pairs do not establish independent experimental runs.
    The caller is responsible for fixing the eligible records before scoring.

    Sign-reversing the B columns makes the additive design the incidence
    matrix of a bipartite graph. Its exact rank is vertices minus connected
    components, including declared but unobserved vertices. A within-factor
    level contrast is estimable exactly when both levels share a component.
    Distinct-cell additivity degrees of freedom count independent cycles.
    Within-cell residual degrees of freedom count repeated *records*, not
    independent repeats or evidence for an error model. This audit cannot
    establish randomization, causality, effect magnitude or extrapolation.
    """
    def index(levels):
        if (type(levels) not in (list, tuple) or not 1 <= len(levels) <= MAX_RECORDS
                or any(not _identity(level) for level in levels)
                or len(levels) != len(set(levels))):
            raise ValueError("Factor levels must be ordered, unique declared identifiers.")
        return {level: position for position, level in enumerate(levels)}

    a, b = index(a_levels), index(b_levels)
    if type(records) not in (list, tuple) or not 1 <= len(records) <= MAX_RECORDS:
        raise ValueError("Design records must be a bounded nonempty ordered sequence.")

    offset = len(a)
    vertices = offset + len(b)
    parent = list(range(vertices))
    size = [1] * vertices

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    counts = Counter()
    for record in records:
        if (type(record) not in (list, tuple) or len(record) != 2
                or type(record[0]) is not str or record[0] not in a
                or type(record[1]) is not str or record[1] not in b):
            raise ValueError("Each design record must pair two declared factor levels.")
        i, j = a[record[0]], b[record[1]]
        counts[i, j] += 1
        if counts[i, j] != 1:
            continue
        x, y = root(i), root(offset + j)
        if x != y:
            if size[x] < size[y]:
                x, y = y, x
            parent[y] = x
            size[x] += size[y]

    components = {}
    for i in range(vertices):
        left, right = components.setdefault(root(i), ([], []))
        if i < offset:
            left.append(i)
        else:
            right.append(i - offset)
    rank = vertices - len(components)
    n, distinct = len(records), len(counts)
    return TwoFactorDesignSupport(
        n, distinct, rank, vertices - 1, n - distinct, distinct - rank,
        tuple((i, j, counts[i, j]) for i, j in sorted(counts)),
        tuple((tuple(left), tuple(right)) for left, right in components.values()),
    )


@dataclass(frozen=True)
class TwoFactorContrastSupport:
    """Exact single-cell fragility under the stated additive design."""

    status: str
    # Each entry is (zero-based A position, B position, recorded count).
    essential_cells: tuple[tuple[int, int, int], ...]


def audit_two_factor_contrast_fragility(
    records, *, a_levels, b_levels, within_factor, from_level, to_level
) -> TwoFactorContrastSupport:
    """Identify each distinct observed cell whose loss breaks a level contrast.

    Uses exactly the structural additive-design assumptions of
    audit_two_factor_additive_design. Removing a cell means removing all its
    records, so repetition in a cell is not an alternate design path.
    'single_cell_loss_robust' means any one distinct cell can be deleted
    without making this contrast inestimable. It says nothing about joint
    removals, causal effects, measurement precision or subject independence.
    """
    support = audit_two_factor_additive_design(records, a_levels=a_levels, b_levels=b_levels)
    offset, source, target = _contrast_endpoints(
        a_levels, b_levels, within_factor, from_level, to_level
    )
    n = offset + len(b_levels)
    graph = [[] for _ in range(n)]
    for cell, (i, j, _) in enumerate(support.cell_counts):
        graph[i].append((offset + j, cell))
        graph[offset + j].append((i, cell))

    # Iterative depth-first bridge search (long alternating designs need no
    # recursion). For a bridge, the child's DFS discovery interval is exactly
    # the component cut off from source when the edge is removed.
    enter = [-1] * n
    low = [-1] * n
    enter[source] = low[source] = 0
    clock = 1
    stack = [(source, -1, iter(graph[source]))]
    cuts = []
    while stack:
        vertex, parent_cell, edges = stack[-1]
        edge = next(edges, None)
        if edge is None:
            stack.pop()
            if stack:
                parent = stack[-1][0]
                if low[vertex] > enter[parent]:
                    cuts.append((enter[vertex], clock, parent_cell))
                low[parent] = min(low[parent], low[vertex])
            continue
        neighbor, cell = edge
        if cell == parent_cell:
            continue
        if enter[neighbor] == -1:
            enter[neighbor] = low[neighbor] = clock
            clock += 1
            stack.append((neighbor, cell, iter(graph[neighbor])))
        else:
            low[vertex] = min(low[vertex], enter[neighbor])

    if enter[target] == -1:
        return TwoFactorContrastSupport("not_estimable", ())
    essential = tuple(
        support.cell_counts[cell]
        for cell in sorted(cell for lo, hi, cell in cuts if lo <= enter[target] < hi)
    )
    return TwoFactorContrastSupport(
        "single_cell_loss_fragile" if essential else "single_cell_loss_robust", essential
    )


def _contrast_endpoints(a_levels, b_levels, within_factor, from_level, to_level):
    if not _member(within_factor, ("A", "B")):
        raise ValueError("Contrast factor must be A or B.")
    offset = len(a_levels)
    levels = a_levels if within_factor == "A" else b_levels
    start_at = 0 if within_factor == "A" else offset
    if (not _identity(from_level) or not _identity(to_level) or from_level == to_level
            or from_level not in levels or to_level not in levels):
        raise ValueError("Contrast needs two distinct declared levels of one factor.")
    return offset, start_at + levels.index(from_level), start_at + levels.index(to_level)


@dataclass(frozen=True)
class TwoFactorContrastCellCut:
    """Smallest whole-cell removal that breaks the declared additive contrast."""

    initially_estimable: bool
    minimum_cells_to_disconnect: int
    # One minimum cut; entries are zero-based A position, B position, row count.
    one_minimum_cut: tuple[tuple[int, int, int], ...]


def audit_two_factor_contrast_cell_cut(
    records, *, a_levels, b_levels, within_factor, from_level, to_level
) -> TwoFactorContrastCellCut:
    """Return an exact whole-cell deletion threshold and one attaining cut.

    Same structural assumptions as audit_two_factor_additive_design. Each
    distinct cell is one unit-capacity undirected edge irrespective of its
    recorded count. Already-disconnected contrasts have threshold zero; for
    connected ones, fewer deletions cannot disconnect. A single cut does not
    enumerate all critical combinations, prove physical independence, or give
    any effect, uncertainty or metrology estimate. This opt-in check accepts
    at most 2,048 distinct cells to bound the cost of path augmentation.
    """
    support = audit_two_factor_additive_design(records, a_levels=a_levels, b_levels=b_levels)
    if support.n_distinct_cells > 2048:
        raise ValueError("Contrast cut supports at most 2048 distinct design cells.")
    offset, source, target = _contrast_endpoints(
        a_levels, b_levels, within_factor, from_level, to_level
    )
    n = offset + len(b_levels)
    graph = [[] for _ in range(n)]
    residual = []
    for i, j, _ in support.cell_counts:
        k = len(residual)
        graph[i].append((offset + j, k))
        graph[offset + j].append((i, k ^ 1))
        residual.extend((1, 1))

    # This residual representation gives every undirected cell capacity one
    # in either orientation. Canceling a previous flow increases the reverse
    # residual to two; the absolute net flow on every original cell stays ≤1.
    flow = 0
    while True:
        route = [None] * n
        route[source] = (-1, -1)
        queue = deque([source])
        while queue and route[target] is None:
            parent = queue.popleft()
            for vertex, edge in graph[parent]:
                if residual[edge] > 0 and route[vertex] is None:
                    route[vertex] = (parent, edge)
                    queue.append(vertex)
        if route[target] is None:
            # The exhausted search is the source-side residual partition.
            break
        vertex = target
        while vertex != source:
            parent, edge = route[vertex]
            residual[edge] -= 1
            residual[edge ^ 1] += 1
            vertex = parent
        flow += 1

    cut = tuple(cell for cell in support.cell_counts
                if (route[cell[0]] is None) != (route[offset + cell[1]] is None))
    if len(cut) != flow:
        raise RuntimeError("Internal contrast flow and cut disagree.")
    return TwoFactorContrastCellCut(flow > 0, flow, cut)
