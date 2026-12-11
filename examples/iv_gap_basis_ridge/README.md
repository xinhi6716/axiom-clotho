# Can the curve smoother survive a gap in its process donors?

This is a deterministic **synthetic** signed-grid prediction experiment. If
several independent owners share a fabrication setting, leaving one out may
leave its nearest twin in training. This command holds out an entire interval
of a registered pre-sweep feature at once, optionally purges nearby donors,
and compares smoothers against the same unsmoothed Ridge prediction.

From the repository root, with a built native `clotho` on PATH:

```sh
clotho fit-iv-gap-basis-ridge --input examples/iv_gap_basis_ridge/train.json --out gap-model.json
clotho predict-iv-gap-basis-ridge --artifact gap-model.json --input examples/iv_gap_basis_ridge/query.json --out gap-predictions.json
```

## Freeze the experiment before observing curves

* The outer `gap` object registers the exact pre-sweep feature name, increasing
  cutpoints (1–7), nonnegative embargo in original feature units, and a tick
  strictly before every train/query issue tick. Intervals extend to both
  infinities; a feature **equal** to a cutpoint is in the right-hand bin.
  Ties at the same setting cannot be split. Only that named feature is used
  to construct the folds, not outcomes, owner order or quantiles. Cutpoints,
  embargo, menu, event and basis must be fixed before looking at the target.
  The loader can check the declared ticks and controls; it cannot certify
  their historical provenance.
* For each fold, all owners in its bin are held out together. For a held
  feature range `[min,max]`, remove all other owners at distance **≤ embargo**
  from that closed range (including equality). Distances are compared as exact
  rationals of the reported binary64 feature values. An empty held interval or
  fewer than two surviving donor owners invalidates the entire fit, not just
  that fold. End bins normally test extrapolation; interior bins test a
  missing interval. Neither implies transfer to a different process or lot.
* For every fold, compute one new direct Ridge model from the donor owners only;
  this refits feature scalers, per-knot target transformations, and signed-grid
  heads. Multiple complete repeats are reduced to one owner curve. Evaluate
  **every** registered shrink on the same direct predictions and targets.
  A protected candidate must lose no true direct hit on the signed adjacent
  drop in **any** held bin; losses and recoveries never cancel.
* For fold `b` and shrink `s`, let `SSE[b,s]` be the sum of squared prediction
  errors over the held owners and knots. Among eligible candidates choose the
  smallest `max_b SSE[b,s] / (owners[b] × knots)` (A²), breaking exact ties
  toward smaller shrink. This differs both from per-owner OOF and pooled SSE,
  in which a dense regime can dominate a sparse one. The full-design Ridge
  fitted after selection issues the three matched curves: direct, selected,
  and fully smoothed.
* The model stores per-fold counts and `sse_cf` only, not design-owner rows or
  targets. On restore the command validates fold arithmetic, counts, exact
  scores, guard and minimax selection. In prediction output,
  `validation.candidates[].worst_block_mse_cf` is a nonnegative exact value:
  `[false, [a0, a1, ...]]`, with coefficients encoded as binary integer
  strings, representing `a0 + 1/(a1 + ...)`. Internal consistency does not
  authenticate a modified file. A query cannot contain outcome fields or add
  owners outside the independently declared held roster.

## Worked negative result

The synthetic fixture has nine distinct design owners distributed 3/3/3
across the frozen bins on `process_index`. Five held design owners have a
true adjacent drop. At the example margin 0.5 no additional donors lie in the
margin. Full smoothing lowers the worst-bin MSE from **2.62718e-10** to
**1.41679e-10 A²**, but erases all five true direct hits. Even the 25% candidate
loses two; the guarded selector chooses the direct control (0 ppm). The final
query issues one complete curve and retains the two declared holds.

As an explicit sensitivity exercise, change `gap.embargo` to 1 in **both**
input files before running to new output paths: donors remaining are **5/3/4**,
adjacent owners purged are **1/3/2**. The direct worst-bin MSE then rises to
**6.84744e-10 A²**. Do not search over margins using an evaluation outcome.
These are scores for selecting a smoother on this design population; there
is no independent measured-device test, calibrated coverage, or guarantee
for a new lot, unseen geometry or missing process.

## A counterexample to trusting neighbors at the same setting

The native integration test `repeated_setting_twins_reverse_the_selected_strength_without_a_score_weighting_artifact`
constructs nine owners: three each at index −2, 0 and 2. Inputs include the
index and its three declared one-hot setting indicators. Their signed curves
are the same six-knot contrast with setting amplitudes +1, −2 and +1,
scaled by exactly `2⁻²⁰ A`. With the drop guard disabled for this comparison,
the same Ridge α=0.01 and the same five strengths, single-owner OOF selects
**0%**, whereas whole-setting holdout selects **100%**. Full smoothing beats
direct in *each* held setting, so changing average to worst-block weighting
cannot explain this reversal. The two selectors serialize the same final
full-design direct model. The example isolates what a sibling at the same
setting can conceal; it does not establish that real devices favor smoothing.
