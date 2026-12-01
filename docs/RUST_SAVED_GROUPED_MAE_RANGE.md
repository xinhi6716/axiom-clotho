# Worst and best grouped paired MAE effects in native Rust

`clotho_core::saved_comparison::compare_saved_grouped_mae_range` accepts
the same complete ordered observed, model and baseline series as the
other saved-cohort comparators. Supply exactly one literal, bounded
group label per row in that order. Identical spelling means one group;
a label is a caller declaration, not authentication of physical identity
or independence. The comparator neither loads files nor fits a model.

For each group, define its advantage as mean baseline absolute error
minus mean model absolute error. The comparator reports the smallest
and largest exact group advantage, not the range of group sums or
differences of separately rounded scores. When signs or magnitudes
are close, it compares the integer lattice sums cross-multiplied by
each other's row counts; this is exact for the input binary64 values
and avoids floating overflow or accidental ties at this step.

The two endpoints retain the first group in roster order among exact
ties and the number of groups tied. The returned advantage is rounded
once, or absent if that rounding would overflow. Its exact sign and
group ordering remain available even when the rounded value is zero
or absent. Smaller is worse for the candidate. All groups, including
zero, negative or overflow-size effects, remain in the reported group
count. These are descriptive extrema, not quantiles, confidence
bounds, a minimum practical improvement threshold, or a claim of
cross-device/lot generalization.
