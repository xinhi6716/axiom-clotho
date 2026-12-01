# Exact median saved paired MAE advantage

`clotho_core::saved_comparison::compare_saved_grouped_mae_median` uses
the same saved regression cohort and ordered row IDs as the native
grouped range and margin functions. Supply one literal declared group
label per aligned row. No rows are dropped. Numerically equivalent text
such as `01` and `1` remains distinct. Model benefit is baseline
absolute error minus model absolute error.

Each group contributes one exact within-group mean, irrespective of
its row count. The median for an even number of groups is the
arithmetic midpoint of the two central exact means. The implementation
selects by the exact binary64-lattice rationals rather than sorting
rounded scores. It averages before any floating conversion, so two
central group effects that would separately overflow can still have a
finite median. Only the final displayed value rounds to nearest-even.
The exact comparison against zero remains available when the value
rounds to zero or is absent due to overflow. This API is descriptive:
group labels are caller declarations, not proof of device identity,
independence or cross-process generalization.

For a margin fixed before scoring, use
`compare_saved_grouped_mae_median_margin(..., margin)`. It compares the
median with the finite, nonnegative margin in the target's own unit and
returns the exact clearance order plus the once-rounded excess. Do not
compare the printed median against the margin: an exact advantage of
`1 + 2^-54` rounds to `1`, but still strictly clears a margin of `1`.
Only `Greater` clears the margin; `Equal` is a tie. This descriptive
result concerns the median, not the fraction of groups clearing the
margin or a statistical lower confidence bound.
