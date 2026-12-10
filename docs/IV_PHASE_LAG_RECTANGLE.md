# Is a phase comparison actually available at the same elapsed lag?

`plan-iv-phase-lag-rectangle` plans **masked access to existing recordings**, not a new waveform. An apparently better outward/return read may simply have been closer to the target. The command asks whether a registered block has four distinct trace episodes with this exact support:

| two prefix current values per episode | near lag | far lag |
|---|---|---|
| outward at the same signed probe bias | one trace | another trace |
| return at the same signed probe bias | a third trace | a fourth trace |

Each model input would see just the current at the common anchor and at the selected probe. This command never opens a current file, target, model, or instrument; it emits an auditable list of masks and the maximum number of complete **trace-disjoint** rectangles. All rows refer to one owner's repeated episodes, not four independent devices. The command does not fit or score a predictor and does not infer a causal effect.

## Run the synthetic example

From `rust/`:

```sh
cargo run --locked --offline -p clotho-cli -- plan-iv-phase-lag-rectangle \
  --input ../examples/iv-phase-lag-rectangle/synthetic-menu.json --out new-report.json
```

The output path must be new. Inputs use the closed schema shown in the full example. Every coordinate uses signed integer microvolts and every episode uses the same declared integer clock resolution in picoseconds per tick (`tick_ps`). Never round an uncertain floating measurement or resample a trace merely to manufacture exact matches. Extract only registered archived metadata that actually support these units. The byte-wise SHA-256 in the report binds the entire input including all excluded and unused episodes; it does not prove when it was frozen.

- Register the roster, owner, repeat block, fixed nominal waveform, fixture path, target event/ordinal and forecast schedule **before** seeing any currents, targets or errors. A new phase-start or waveform must not be assigned to the same fixed-waveform ID to pass this check. Each trace has its own clock origin; only local elapsed ticks are compared. `qualified_same_block_and_clock` is the owner's assertion of comparable timing, target, fixed configuration and episodes under this block; `frozen_outcome_blind_roster` is a separate assertion. Unknown or differing qualifications mean use `false` and HOLD. Prevent aliased trace IDs and select just one split externally; a unique string cannot prove physical provenance.
- `target_tick` is the predetermined target coordinate on each trace clock, not the timestamp of an outcome subsequently picked by its measured value. Require a registered target schedule and a reliable attained timing map; if the stipulated timing/identity cannot be trusted, mark the block unqualified. Do **not** put target, current, split-dependent scores, prospective stimulus commands or unregistered substitutes in the menu.
- A trace's points must be strictly increasing by ordinal and tick; the pre-registration tick precedes every point and the anchor. Every supplied point must precede both the target ordinal and the forecast issue tick (`target_tick - issue_lead_ticks`). Receipt before acquisition is rejected; missing receipt, or receipt **at** or after issue, excludes the local edge. Prefix ordinals may be sparse. Unknown fields (including currents and targets) are rejected at all three object levels.
- The anchor must exactly match the registered ordinal, signed voltage, incoming phase and target lag. A probe is a distinct later ordinal at exactly its registered signed voltage and one of two lags. The strictly increasing registered order is `0 < issue lead < near lag < far lag < anchor lag`. Time subtraction is checked. Never select a nearest event, interpolate, fill absent ordinals, or treat the opposite sign as a match.
- Phase is the **local incoming edge** between immediately adjacent acquired ordinals, with the predecessor's and endpoint's metadata both available before the forecast. Increasing absolute voltage on the same side of zero is outward; decreasing magnitude is return. A predecessor at zero can start an outward edge; a zero endpoint, plateau, polarity crossing or missing predecessor cannot establish phase. The predecessor's **voltage**, not its current, is used. No phase inference from the instrument command or sparse-row adjacency.

## Sharp count and certificate

Let `M[e]` be an episode's eligible cells after the preceding rules. For each nonempty subset `S` of the four cell types, count distinct episodes `N(S)` with `M[e] ∩ S ≠ ∅`. Then

```text
max disjoint rectangles = min_S floor(|N(S)| / |S|).
```

Necessity is immediate: each rectangle needs one distinct episode per requested cell. For sufficiency, make k copies of each of the four cell types. Any subset of slots using types S has at most k·|S| slots and exactly N(S) neighboring episodes, so Hall's matching condition holds. A deterministic augmenting-path assignment (sorted episode IDs; fixed cell order) returns witnesses. The obstruction for **one more** rectangle reports the deficient cell subset, required capacity and exact neighbor roster. It is included even if the maximum is zero.

Inspect `rectangles[].rows[].{trace_id,read_ordinals,probe_tick,issue_tick,target_tick,lag_ticks}` before measuring anything. Rows are ordered near-outward, near-return, far-outward, far-return. Marginal counts alone are not permission to run a factorial analysis. `hold_unqualified` with a null count means an assumption was not supplied; `hold_no_disjoint_rectangle` with a zero count means this qualified roster does not support the comparison.

## Falsifiers and interpretation

1. **Overlap is not replication.** The sample yields exactly one quartet: b, d, a, c. Drop b: all four cell counts remain 1, but only a can fill either of the two outward cells. It cannot fill both; one outward episode is available where two are necessary. The result is HOLD.
2. **Perfectly repeated, phase-locked trace.** Suppose six identical traces are far-outward and near-return on their common fixed clock. The cell counts are [0,6,6,0]. No amount of repeating this trajectory identifies a phase difference at fixed lag. For a numerical synthetic counterexample, a loss of 0.1 at near and 0.4 at far *regardless of phase* produces an apparent 0.3 advantage for return on the observed diagonal. A loss of 0.1 on return and 0.4 on outward *regardless of lag* yields the identical observations. The tool reports no matched comparison, not a phase win.
3. **One independent episode per cell.** On one strictly ordered time axis, one lag to one target means one acquisition tick. A single trace cannot provide two distinct phases at that very same tick. Rectangles can only use distinct, genuinely comparable registered episodes. Unequal naturally attained paths may carry nuisance differences; exact support is necessary, not sufficient for exchangeability. Never manufacture timing variation or manipulate a waveform to force this result.
4. **Prospective model comparison, if licensed and available.** Freeze the source, roster, selected masks, model, and split before opening outcomes separately. Compare opposite phases within each lag and the two lags within each phase; report the interaction and count complete rectangles *and physical owners*. Group inference/split by physical owner, not row. Do not repeatedly count the four targets as four observations from one identical state. This release contains synthetic fixtures only, no silicon evidence, no physical-state identification, and no demonstrated prediction improvement.
