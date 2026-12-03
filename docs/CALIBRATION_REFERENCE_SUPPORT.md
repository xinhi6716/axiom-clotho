# Bounded-fault scalar reference support

Run the independent audit before interpreting model assessment on a common
scalar calibration correction. Save the expected hash, physical offset range,
and maximum invalid certificate count before examining held outcomes.

```bash
python tools/audit_calibration_reference_support.py \
    --references references.csv --references-sha256 "$FROZEN_SHA256" \
    --offset-low -2 --offset-high 2 --max-invalid 1
```

The reference CSV must contain unique nonblank IDs and closed finite bounds:

```csv
reference,offset_lower,offset_upper
left,-2,-1
wide,-2,2
right,1,2
```

For R certificates the support retains offsets inside the hard offset range
and satisfying at least R−k certificates. It is the exact union of all
R−k certificate intersections clipped to the declared range; a sorted
endpoint sweep computes it in O(R log R) time and O(R) memory. The output
preserves singletons and disjoint pieces instead of filling gaps. In the
example it gives `[["-2", "-1"], ["1", "2"]]`, not `[["-2", "2"]]`.
A successful report with status `EMPTY_REFERENCE_SUPPORT` means the reference
evidence, declared range, and fault budget are mutually inconsistent.
Malformed inputs or a hash mismatch exit 2 with no result.

This is a deterministic assumption about fault domains, not a statistical
confidence level. Different IDs alone do not make the bounds independent:
several measurements on the same apparatus may share a failure mode. Use
traceable, separately justified certificates and an externally defensible
fault budget; do not tune the budget from held-out losses. A probabilistic
uncertainty interval cannot be substituted for a hard bound without changing
the guarantee. The tool does not establish reference correctness, infer
unseen-device coverage, or inspect any model outcomes.

To audit a particular proposed correction, add `--probe-offset DECIMAL`.
The optional JSON probe separates hard-domain membership from the number
of failed certificates or physical failure units. It reports the sorted
failed IDs, their count and the resulting admissibility. A contradictory
failure unit appears once at every probe. Failure at a proposed offset
does not itself identify a malfunctioning reference. No probe changes the
budget, its evidence, or the reported support.

If an externally justified implementation tolerance applies, add
`--perturbation-radius DECIMAL` to report the centers for which every
offset in the closed symmetric neighborhood remains inside the frozen
support. For each component `[a,b]` and radius `r`, this emits
`[a+r,b-r]` only if `b-a >= 2r`. It includes exact-fit singletons,
respects the hard range, never fills a hole, and does not require the
same certificates to pass at every offset. The underlying support and
its status do not change. With `--probe-offset`, the report shows
whether the whole neighborhood fits as well as whether the point alone
is admissible. This checks the stated deterministic budget, not the
probability of calibration drift.

### Mandatory reference anchors within the existing budget

Use repeatable `--require-valid ID` when the design prespecifies some frozen
references that must agree. In grouped mode name the **failure unit**, not a
member reference; every certificate associated with that unit must agree.
A nominated unit still participates in the original fault budget. Its
intersection with the existing support is required as an additional constraint;
disconnected pieces stay distinct, and incompatible nominations can leave empty
support even with a permissive budget. Unknown or repeated nominations are input
errors. The report includes sorted `required_valid_ids` and, for an optional
probe, `failed_required_ids`. A within-budget probe can still be inadmissible
when it fails a mandatory anchor. Any requested perturbation neighborhood is
computed on the constrained support. Without this option the report is unchanged.

The command does not establish that an anchor is physically privileged or
justify selecting one after seeing which offset/model it favors.

### One cohort for the entire perturbation neighborhood

With `--perturbation-radius`, add `--fixed-perturbation-cohort` to distinguish
two stability questions. The ordinary neighborhood result permits the units
counted as faulty to change with the offset. The additional
`fixed_cohort_center_support_exact` requires at least the original number of
valid references or failure units to cover the entire neighborhood together;
every mandatory unit must cover it too. For example, with hard domain
`[-1, 1]`, left and right certificates `[-1, 0]` and `[0, 1]`, and one
allowed fault, center zero has pointwise support at radius one, but no
certificate covers its entire neighborhood.

At a probe center, `probe_fixed_cohort_failed_ids` names the units that fail
anywhere in the neighborhood, independently of whether the neighborhood
fits the hard domain. `probe_fixed_cohort_admissible` applies both the hard
domain and all reference constraints. This audit does not designate which
references are physically faulty.

### Use as a pipeline gate

For a shell pipeline or test harness, pass `--require-admissible` to receive
the same JSON on both pass and rejection, but exit with code 1 on a valid
audit that has no admissible offset or rejects the requested probe. If a
radius is specified, the gate applies to the neighborhood rather than to
the unperturbed support. With fixed cohort requested it applies to that
stricter result. Input errors, including a hash mismatch, still exit 2
without a JSON result. Without the flag, ordinary audit results still exit 0.

### Maximum symmetric implementation margin

Use `--maximum-perturbation-radius` to audit the largest possible closed
neighborhood, separately for pointwise support and for one fixed cohort.
It needs no requested radius and does not change a requested probe, the
budget, or the pipeline exit criterion. The result reports one optimal
exact window, its midpoint and half-width. It breaks ties at the lowest
left endpoint. A null means no feasible offset; radius zero means a
feasible singleton. For the fixed cohort result the JSON includes every
unit covering the reported window and all nominated anchors must be among
them. Pointwise support can stitch adjacent intervals, so it does not claim
a common cohort. For the left/right example, the pointwise radius is one,
whereas the fixed-cohort radius is one half with witness `[-1,0]`.
The maximum is an engineering margin under the frozen assumed budget,
not a recommendation to pick tolerances after evaluating test data.

### Minimum fault budget at a declared radius

With an explicit `--perturbation-radius`, an optional
`--minimum-fixed-cohort-fault-budget` diagnostic reports the mathematical
minimum allowed failures needed to keep one common cohort over that
neighborhood. It returns every closed center component at that minimum.
When a probe is supplied, it also reports the separate minimum for that
exact center. Both results preserve the hard domain and the mandatory
reference IDs: impossible constraints give null, not an all-fail budget.
The diagnostic counts the original reference/failure units, including
internally contradictory groups. Its additional-budget fields are gaps to
the supplied budget, not changes to it. Neither admission nor
`--require-admissible` changes unless its existing options are changed.
Do not relax a frozen budget based on this audit.

For a policy that permits different references to be invalid at different
offsets, `--minimum-pointwise-fault-budget` reports the smallest possible
worst-point failure count within the requested closed neighborhood, all
optimal centers, and the corresponding budget at the optional probe. It
uses the same frozen units, hard domain and mandatory IDs as the fixed
diagnostic. Passing pointwise with a smaller budget than fixed cohort
identifies a rotating set of agreeing references, not an interchangeable
physical calibration cohort. For example with references `[-1,0]` and
`[0,1]`, radius one over `[-1,1]) needs one pointwise failure versus
two fixed-cohort failures. The diagnostic can be requested alone or
alongside the fixed-budget diagnostic and does not change exit or budget.

### Reproducible witness at the requested neighborhood

With both `--probe-offset` and `--perturbation-radius`, optionally use
`--explain-probe-neighborhood`. For a neighborhood inside the hard domain,
`probe_pointwise_witness.worst_point` reports an exact offset attaining the
largest pointwise failure count, its sorted failing IDs and whether it exceeds
the unchanged budget. Closed endpoints are checked separately from open spans;
an open-span witness is its exact midpoint. The first encountered maximizer
is used within this left-to-right endpoint/span traversal. Internally
contradictory groups count once. Separately, `failed_required_ids` names
mandatory units that fail anywhere in the whole neighborhood, even if they pass
at the chosen worst-count point. If the neighborhood lies partly outside the
hard domain, no pointwise witness is reported. This does not change the
existing admission decisions or report without the option, and does not
identify a physical cause for disagreement.

Use `--quarantine-id ID` to ask what support would survive if one frozen
reference (or an entire failure unit in grouped mode) were always invalid.
The unit stays in the denominator and consumes one slot in the same budget,
so this is not leave-one-out with a smaller reference roster. Quarantining a
mandatory anchor gives empty counterfactual support. The diagnostic includes
scalar support, and with a radius includes pointwise and fixed-cohort center
support. With a probe it also reports the counterfactual decisions. It never
changes the original report's admissibility or CLI exit status; an unknown
ID is an input error.

### Robust support when the quarantined units are unknown

Use repeatable `--quarantine-set-id ID` and `--quarantine-set-count K` together
to report offsets surviving every quarantine of up to K named frozen units.
A unit already failing does not incur a second failure. Units remain in the
original denominator and a susceptible mandatory anchor makes support empty
when K is positive. Given covering counts o and c for ordinary and susceptible
units, worst-case remaining coverage is max(o, o+c−K); no fault subsets are
enumerated in the tool. Probe and neighborhood outputs remain diagnostic only.
Fixed-cohort robustness means for every permitted quarantine there exists a
surviving cohort covering the entire window; the cohort may differ across
quarantine scenarios. Pointwise robustness also allows rotation within a
window. Neither diagnostic changes the actual acceptance gate or establishes
a physical model of which units will fail.

### Declared common-cause quarantine scenarios

Add `--quarantine-scenarios PATH --quarantine-scenarios-sha256 HEX` to evaluate
specific simultaneous failures, such as losing all certificates that depend
on a single connector. The frozen CSV header is `scenario,failure_id`.
Repeat the scenario ID for each affected unit. In grouped mode the member ID
is the failure-unit ID; otherwise it is the reference ID. Overlap between
scenarios is allowed, but duplicate scenario/member pairs and unknown members
are rejected. Pin the file before inspecting results.

For instance, the rows `left,A`, `left,B`, and `right,C` describe two
separate possibilities: loss of A and B together, or loss of C. This does
not presume all A/B/C can fail together, or that arbitrarily selected pairs
can fail. The reported support is the intersection of the exact support
sets under the declared alternatives; each forced failure still spends the
original allowance. For a perturbation radius, pointwise support can rotate
the surviving cohort with the offset; fixed-cohort support requires a single
surviving cohort over the entire window **within each scenario** (it may differ
between scenarios). Include an explicit combined scenario if simultaneous
losses of multiple blocks are plausible. A mandatory unit in any declared
block makes the diagnostic infeasible.

This is a deterministic diagnostic, not a fault probability. It leaves the
original feasibility report and `--require-admissible` exit condition unchanged.

With a declared `--probe-offset`, `probe_scenario_witness` explains each
alternative at the given closed window (the probe alone when no radius is
provided). `pointwise_worst_point` names an actual exact offset and every
unit failing there, including any forced or pre-existing failures.
`fixed_cohort` lists all units that fail anywhere over the window, even if
they fail at different offsets. `failed_required_ids_over_window` and
`in_hard_domain` distinguish hard failures from a budget shortfall:
`additional_invalid_needed` is null when relaxing the budget cannot repair
the diagnostic. No recommendation to increase the configured budget is implied.

For example, two surviving references supported on [-1, 0] and [0, 1],
plus a third forcibly quarantined reference, can cover [-1, 1] pointwise
with budget 2. A single unchanging cohort would instead need budget 3.
The witness names the failing references in both interpretations without
changing the underlying acceptance or assuming which scenario occurs.

### Plan one center before learning the failed block

With a hash-pinned scenario CSV and an explicit `--perturbation-radius`,
`--minimum-scenario-quarantine-fault-budget` reports the exact minimum
allowance and every optimal center in `minimum_shared_center_fault_budget`.
It minimizes the worst fault count across the declared alternatives at
**one shared center**. Fault counts retain all original units. A pointwise
cohort can vary across offsets; a fixed cohort stays the same across the
whole window **within** an alternative, but may differ between alternatives.
The result is not a requirement for one cohort shared by all alternatives.
Neither mode can waive the hard domain or a mandatory reference.

For example, let L cover `[-2,-1]` and R cover `[1,2]`, with two alternative
blocks losing L or R and radius 0.25. If you learn which block failed before
choosing the center, each block separately needs only one fault allowance,
but its optimal centers are in disjoint regions. Planning the center in
advance needs allowance for two failures. This operational diagnostic
does not alter the requested budget, exit gate, or qualification of the
underlying physical scenarios.

### Minimum executable probe cover

With `--probe-grid GRID.csv --probe-grid-sha256 SHA --probe-grid-max-distance D`,
plan the fewest executable offsets needed to put every offset in the reported
target within absolute distance `D` of a selected probe. The pinned UTF-8
grid has one `offset` header followed by exact decimal offsets; duplicate
values, including aliases such as `1` and `1.00`, are errors. Only candidates
inside the target support may be selected. The target is the nominal scalar
support without a radius, or the requested pointwise/fixed-cohort center
support with one. If pinned quarantine scenarios are also supplied, the
target must survive each scenario at the original declared budget.

For a disconnected target, no probes are required in the gaps. For example,
target `[-4,-2] ∪ [2,4]`, executable grid `{-3,0,3}` and distance `1` select
`-3` and `3`; zero is outside support and never selected. With `3` removed,
the diagnostic returns `UNCOVERED_SUPPORT` with frontier `2`. A frontier
may be a covered boundary when no interval extends coverage farther; it is
not always itself an uncovered offset. If the target is empty it reports
`EMPTY_TARGET_SUPPORT` instead of treating a zero-probe plan as success.
Greedy chooses the rightmost candidate covering the first unprocessed
boundary, extending coverage at least as far as any other candidate that
could cover it, so exchanging a choice cannot increase the minimum count.

This plan does not issue instrument commands, validate distance as an error
model, prove discrimination between hypotheses, or change the original
`--require-admissible` gate. The physical reach and executable values must
be established before running the planner; the file hash establishes byte
identity, not that provenance.

When a hardware slot has already been reserved, use a pinned two-column grid
instead: `offset,reservation`, with each row marked `mandatory` or `optional`.
All mandatory offsets must lie inside the same admissible target. An out-of-
support mandatory offset returns `INADMISSIBLE_MANDATORY_PROBE`; it is never
silently discarded. An empty target still has status `EMPTY_TARGET_SUPPORT`.
The planner keeps every reservation, then minimizes only the additional
probes. For `[-4,-2] ∪ [2,4]` and distance 1, reserving −4 and 3 still needs
the optional probe −3, even though −3 is at the edge of the already-covered
portion. The output gives mandatory offsets, rejected reservations, additional
offsets and both total and additional counts. These fields are present only
for the two-column format. A finite union of closed optional windows covers
the remaining target exactly when it covers its closure, so the existing
interval greedy step still minimizes additions after reserved coverage is
subtracted. The pinned file binds the assignments, not a hardware booking;
the planner still does not control equipment or modify eligibility gates.

When the number of available slots is the constraint, add
`--probe-grid-max-total-probes K` alongside the same pinned grid and declared
maximum distance. The separate `minimax_under_probe_cap` diagnostic returns
the smallest achievable worst-case distance and an executable schedule using
at most K total probes, including all mandatory reservations. The original
distance and admission gate are unchanged; compare the optimum with the
declared distance via `meets_requested_maximum_distance`. For the example
`[-4,-2] ∪ [2,4]` with grid `{-3,0,3}`, a one-slot cap has optimum 7
and cannot meet a distance limit of 1. Two slots attain 1. Zero lies outside
the target and cannot be chosen to improve either plan.

For a fixed selection, the worst nearest-probe distance over the target is
attained at a component endpoint or at the midpoint between two neighboring
selected probes inside the target. Therefore the optimum is represented
exactly on a lattice with twice the common denominator. An integer binary
search uses the minimum-count greedy cover as its feasibility test; no
floating tolerance, continuous probe placement, or subset search is used.
A nonempty target needs at least one slot; a cap below the number of
reservations is separately infeasible. This diagnostic does not select a
tolerance or assert that a larger distance is physically acceptable.

### Audit a fixed reservation roster after one lost probe

Add `--probe-grid-audit-reservations` to audit the mandatory rows of the
SHA-256-pinned grid without selecting any optional replacements. It answers:
on the existing target support, with all offsets and targets held fixed,
what is the largest distance to the nearest remaining mandatory probe
after any one distinct mandatory probe is lost? A finite result gives the
exact rational distance, a target offset attaining it, a particular lost
probe and the nearest survivor as a checkable witness. The maximum is
computed on the target components, not their convex hull.

For target `[-4,-2] ∪ [2,4]`, mandatory probes at −3 and 3 cover the
target within distance 1 before any loss. Losing −3 leaves offset −4 at
distance 7 from 3. The report therefore fails a distance-1 loss audit
even if unused optional candidates could replace the lost probe later.
Exactly one scheduled probe leaves no survivor; no finite distance is
reported for that case or for invalid reservations. This is a geometric
single-loss diagnostic, not a probability, a new admission gate, or
certification of independent physical failures. A failure can remove
several probes sharing a source, which is outside this check.

### Check loss of a source that supplies several reserved probes

Pass `--probe-source-groups groups.csv --probe-source-groups-sha256 HASH`
along with the usual pinned probe grid and distance. The separately
frozen CSV uses header `source_id,offset`; it must assign every mandatory
offset exactly once and cannot assign an optional or unknown offset.
Offsets are matched as exact decimals. Multiple offsets may share a source
ID, even when not contiguous in the sorted grid. This is a partition,
not a model for overlapping source chains or simultaneous multi-source
failures. Give probes a shared identifier only when independent evidence
supports a common failure source.

The diagnostic `single_source_loss_on_reserved_schedule` removes all
probes from one source together. It returns the worst exact distance, the
witness offset, the entire failed source's offsets and the nearest survivor.
If all mandatory probes share one source, no probe survives its loss and
the reported distance is null. At any target point, losing the nearest
probe's source is worst; the exact maximum is found on component endpoints
and possible surviving adjacent-probe bisectors. This does not choose
replacement probes, change the original support gate, or establish
physical failure probabilities. Loss of the source can be more costly
than losing just one physical probe; the two reports are distinct.

### Plan a minimum repair using one independent new source

With the same pinned grid and source groups, add `--plan-independent-probe-source` to
find a minimum set of optional offsets for **one new source independent of every
existing source**. It plans against losing any one source, including the proposed
new source. It does not establish physical independence, nominate hardware, change
existing probes, or alter the existing admission gate.

If the old probes cannot cover the nominal target, adding any number of probes
on a single new source cannot repair the requirement: losing that source leaves
the original gap. Otherwise, a frozen backup schedule needs to cover the union
of the residual target over all old source-loss scenarios, not a different
schedule chosen after seeing which source failed. Closed coverage intervals make
it sufficient and necessary to cover the closure of that union. On the fixed
admissible optional grid, choosing the eligible interval that reaches farthest
right at each uncovered frontier yields a minimum-count schedule. Results
distinguish an already redundant roster, a feasible minimum repair, nominal
baseline gaps and no executable repair. An uncovered boundary may be the edge
of a gap, not itself an uncovered point. This exact planning diagnostic neither
uses a probabilistic failure model nor grants permission to place probes.

Use `--audit-probe-source-loss-budget` with the same pinned source grouping to
compute how many distinct declared sources the **existing mandatory roster**
can lose while retaining full coverage at the requested radius. If the least
covered target offset has (m) distinct covering sources, every loss of at
most (m-1) sources is harmless to coverage, and removing those (m) sources
at the witness breaks coverage. When (m=0), the nominal schedule already
fails: the maximum guaranteed losses is null, not zero. At a touching boundary,
closed probe neighborhoods still cover the point; the audit also checks each
open gap between boundaries. A source covering an offset through several
probes counts exactly once. This diagnostic neither reassigns/repairs the
roster nor changes the existing admission gate or certifies physical independence.

### Required radius for a fixed coherent source-loss count

With the same pinned probe grid and source grouping, add
`--probe-source-loss-radius K` to compute the **smallest worst-case
distance** that still covers the entire fixed target support after loss of
any set of up to K declared sources. It does not add probes or change the
existing admission gate. The report includes an attaining target, failed
source roster and nearest surviving probe. If K can remove all declared
sources, no finite radius is reported.

For example, a target of [-1,1] with independently labelled probes at
-1, 0 and 1 requires radius 1/2 with no loss, 1 after one source loss,
and 2 after two. Two probes assigned to one source do not count as two
surviving alternatives. The exact search evaluates distinct-source coverage
on a rational lattice containing every target endpoint distance and
surviving Voronoi bisector distance. No physical independence, failure
probability, or calibration quality is established by this calculation.
