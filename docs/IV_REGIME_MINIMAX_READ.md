# Which recorded read is worth revealing when the fixture regime is unknown?

Two candidate channels can reverse rank when the decoder is not told the fixture regime. In the [synthetic example](../examples/iv-regime-minimax-read/ranking_reversal.json), the clean later target is the common gain `g ∈ [1,2]`. A reveals `g ± 1/4` with no local error, but the sign is set by the unobserved regime. B reveals `g + e` with the same hard error `|e| ≤ 1/8` in either regime. Both cost one reveal.

| Candidate | Worst diameter if decoder knows the regime | Worst diameter without its identity |
| --- | ---: | ---: |
| A | 0 | 1/2 |
| B | 1/4 | **1/4** |

At A's report 5/4, regime plus with gain 1 and regime minus with gain 3/2 are indistinguishable. No one-mode fit can see this ambiguity. B wins without learning the regime. Conversely, regimes with disjoint report supports cannot be confused; a single shared endpoint is enough. The score is a diameter, not a claim that every intermediate target is possible or that a regime has any particular probability.

Run from a built Clotho installation:

```sh
clotho plan-iv-regime-minimax-read \
  --input examples/iv-regime-minimax-read/ranking_reversal.json --out new-result.json
```

## What is frozen before the choice?

* `clock = [registered, issue, target]`: all shapes, laws, roles, costs and the target definition must already be fixed at registration. The clean later observation is never an input. Each mutually exclusive equal-cost candidate must be attainable with `issue < acquire_tick < available_tick < target`. This is an information-reveal comparison under the same trajectory, not a command to change stimulus or skip a physical read.
* Exactly one independently qualified mode applies throughout the selected read and clean target. A mode supplies a closed, bounded convex calibration polygon in (positive gain, signed offset), given by its vertices or generators; a segment or point is valid. No mode label is passed to the decoder. Vertices are **not** a list of disconnected point hypotheses: distinct modes should be used for separate supports. Regime and candidate IDs are checked; references and latents are fixed signed numbers, not hidden labels.
* In mode `m`, `Y = r_a g + b + l_a + bias_am + error_am`; the local error may take any value of its signed closed hard interval at any point in that mode's polygon. The unobserved clean target is `T = r_* g + b + l_*`. Gain and offset cannot vary across these two equations within a world. Different possible worlds can have different calibration, error and mode. Estimated percentiles, uncontrolled modes, drift outside these sets, interventions and unmatched paths do not meet the contract. The four qualification flags are premises supplied independently, not evidence that the fixture passed.
* All fractions are `[signed numerator, positive denominator]`. Exact outputs `*_cf` are sign and continued-fraction terms whose digits are in base 2. `best_ids` minimizes the unidentified score, retaining ties. `same_mode_only_best_ids` is the comparator that fixes the action first, supplies the hidden regime to the decoder, then takes its worst mode. `no_read_extent_cf` contains only the extreme clean targets when no report has been revealed. A late/unattainable candidate cannot win; with none eligible the tool reports HOLD. Existing output files are never replaced.

## Why the extrema are sharp

For each mode, project the product of its calibration polygon and local error interval into `(Y,T)`. This is a convex polygon: apply the affine map to all calibration vertices at both ends of the error interval, then take their planar hull. At a fixed report `y`, slice each mode's polygon **separately**. For modes `m` and `n` on their common report domain, the largest target difference is the top of the first slice minus the bottom of the second. Both functions are affine between consecutive abscissas of their vertices. The maximum is therefore attained at a projected vertex abscissa of either polygon; domain boundaries are included. No grids or mode probabilities enter. Combining polygons into one hull before slicing would create reports or target values that no mode can produce.

The winning certificate reports one common `report_cf` and two complete witnesses, each with mode, gain, offset, local signed error and clean target. At an interior edge cut all three nuisance values are obtained by exact convex interpolation within that mode. The two witnesses certify the equality of the observed report and the reported target difference, including when a mode projects to a segment or singleton. This command plans one observation; for conditional inference after two attained reports use [the separate regime-union contract](IV_REGIME_UNION.md).
