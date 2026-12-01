# Audit next-write data before fitting

Run `python tools/audit_rram_write_pairs.py mapped_events.csv` from a source
checkout. It uses only the Python standard library, fits no models, and prints
counts rather than measurement values or identities. It accepts an explicitly
mapped event table, not arbitrary instrument exports:

```csv
chip,cell,episode,transition,event_index,kind,voltage_V,width_s,conductance_S,protocol
chipA,cell1,ep1,t1,0,pre_read,0.2,,0.000010,example
chipA,cell1,ep1,t1,1,write,-1.2,2e-7,,example
chipA,cell1,ep1,t1,2,post_read,0.2,,0.000005,example
```

These are invented values, not device settings or experimental results. Export
chip, cell, episode, transition and event index from known acquisition lineage.
Cell names may repeat on different chips. Indices are nonnegative and increase
within each chip/cell/episode; the three records must occupy consecutive indices.
Use the original event index, not a new row number after discarding events. Other
cells' records may interleave. This strict contract rejects shared-read layouts
and ambiguous groups rather than repairing or imputing them.

Use signed nonzero voltage in volts for all roles, positive write width in
seconds for write only, and positive measured conductance in siemens for reads
only. Every transition must have one consistent declared protocol label. The two read
voltages must match exactly as declared decimal values. Explicit nonzero numbers are
bounded to magnitudes between 1e-150 and 1e150. The write
voltage is the recorded command; do not substitute a nominal sweep range or
infer timings from plots. Do not use this audit alone to verify device identity,
whether a command was delivered, read delay, or unlogged events or aliasing.
Printed chip and cell counts reflect claimed identifiers, not verified
independence, comparable conditions or cross-chip performance.

The aggregate report separates shared read strata (protocol and read voltage)
from exact action strata (also the signed write voltage and width). Both read
and write settings use exact decimal matching: equivalent spellings match, but
distinct settings that round to the same binary64 number do not. Each counts
eligible transitions in strata with at least two distinct declared chip labels.
Two labels with no shared strata mean there is no match under these keys,
not necessarily no continuous overlap. Matching neither
harmonizes units nor bins nearby settings. By default the diagnostic does not
change the exit status. Use `--require-shared-action` to also return exit 1
when there is no exact action stratum shared across at least two declared chip
labels; JSON is still emitted unchanged. This opt-in gate does not certify
physical provenance, independence, or adequate support per action.
Before fitting, reconcile protocol aliases, verify independent die IDs, and
preserve actual post-write delay and read window in the mapping receipt.

To distinguish an omitted transition from a recorded but ineligible one,
supply `--expected-transitions roster.csv` with an independently frozen,
nonempty identity-only roster: `chip,cell,episode,transition`, no other
columns and no duplicate exact identities. The audit adds redacted counts for
missing expected, unexpected captured, and present-but-ineligible expected
transitions. Any mismatch returns 1 even when every captured triplet is valid;
a malformed roster returns 2. A valid roster declares the intended collection
plan, not proof that a device was triggered or a pulse delivered. The audit
does not authenticate or freeze the roster and never imputes a missing event.
Without the option, the legacy report and exit behavior are unchanged.

The tool accepts up to 8 MiB / 100,000 records. Exit 0 means nonempty and all
declared transitions structurally eligible; 1 means zero eligible or one or more
rejected (JSON is still emitted); 2 means the file/timeline is invalid.
See [native RRAM extraction](RUST_RRAM_EXTRACTION.md) for a separate static I–V
workflow, not a next-write dataset.

## Check the assigned intervention against the captured triplet

Use `--expected-actions assigned.csv` instead of `--expected-transitions` to
compare an independently frozen action plan. The CSV includes exactly these
columns (any order, one row per planned transition):

```csv
chip,cell,episode,transition,protocol,read_voltage_V,write_voltage_V,write_width_s
```

The protocol must be identical on all three captured events; both signed read
voltages must match the planned signed read voltage. The write's signed
voltage and positive duration must match the planned settings. Equivalent
decimal spellings match, but values that only round to the same binary64
float do not. The plan contains no conductance columns. Capture metadata
checks do not verify waveforms, instrument delivery, or identity provenance.

An otherwise coherent triplet can still mismatch its assignment, for example
if two valid pulse durations were swapped while retaining the same identities.
The report distinguishes absent, unexpected, structurally ineligible and
action-mismatched transitions. Field mismatch counts can overlap. Structural
coverage remains informational; only eligible expected and exactly matched
triplets count in `expected_action_plan.matching_exact_action_coverage`, or
supply `--require-shared-action` in this mode. Optional joint-chip diagnostics
compare matched support with all frozen chips, including missing ones. Any
missing, unexpected, ineligible, or mismatched transition produces exit 1;
malformed input produces exit 2 without an aggregate report.

## Require both planned writes on the same declared cells

Shared action depth can pass with one set of cells receiving action A and a
disjoint set receiving action B. For a same-cell comparison, predeclare a
separate two-row contrast CSV containing exactly the four action columns
`protocol,read_voltage_V,write_voltage_V,write_width_s`. Both rows must
have the same protocol and exact decimal read voltage but differ in signed
write voltage or positive write width. List the intended transitions in the
frozen assignment roster independently of the contrast definition.

```shell
python tools/audit_rram_write_pairs.py mapped_events.csv \
  --expected-actions assigned.csv \
  --require-same-cell-action-contrast contrast.csv --minimum-paired-cells-per-chip 2
```

The redacted `frozen_same_cell_action_contrast` report gives planned and
eligible-and-plan-matched paired-cell counts by chip as histograms, including
zero-support chips from the frozen roster. A cell counts once per chip even
when it matches both actions in multiple episodes; an unexpected, rejected or
assignment-mismatched transition cannot add a paired cell. The default floor
is one, and the gate returns exit 1 if any frozen chip has fewer qualifying
cells than the floor. These are label-matched support counts, not verification
of device provenance, episode reset, order balance, carryover control, pulse
delivery or a causal effect. The gate does not compare measured conductances.

### Require both orders on distinct declared cells

Add `--minimum-each-order-per-chip N` to a frozen two-action same-cell
contrast. The two contrast rows define A and B in file order. For each
planned contrast episode, require exactly one planned transition per
action and a structurally eligible, exact plan match for both. Compare
write event indices only inside that same chip/cell/episode. Cross-episode
indices are not comparable. The report separates incomplete plans,
repeated actions, and missing eligible matches.

A cell supplies one exclusive order only if every planned contrast
episode on that cell resolves to that same order. Cells with both
directions are mixed and cannot supply either floor. Unresolved episodes
also prevent exclusive classification. Every chip in the full planned
action roster must supply at least N distinct exclusive cells **in each
direction**. Thus two actions can pass the ordinary same-cell check
while failing this stricter check if all cells saw A first.

This optional gate uses declared identities and captured order only. It
does not establish randomization, physical independence, washout,
matched delay, absence of carryover, or any causal effect.
