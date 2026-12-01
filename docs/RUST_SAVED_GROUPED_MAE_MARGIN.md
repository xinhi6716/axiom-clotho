# Exact native grouped MAE margin clearance

`clotho_core::saved_comparison::compare_saved_grouped_mae_margin` is a
fit-free in-memory Rust API. It takes the same strictly paired saved cohort
contract as [paired native MAE advantage](RUST_SAVED_MAE_ADVANTAGE.md).
All three row rosters must be complete, unique and equal in order, with
finite observations and predictions. Pass a literal group-label slice in
that order: one label per row; repeated labels identify the same group,
even when their rows are not adjacent. Group labels use the same bounded
nonblank, no-control-character rule as row labels. The margin is a
predeclared finite nonnegative absolute improvement in target units.

For each declared group the API compares

`sum(abs(y - baseline) - abs(y - model) - margin)`

exactly against zero over the represented binary64 inputs. A group with
strictly positive sum clears the margin, zero ties, and negative falls
below. No rounded standalone error, rounded difference, or representable
absolute distance is required. Nonzero subnormal differences and
opposite-sign distances beyond the float range can still be ordered.
Output includes above/equal/below counts with one vote per label and a
per-label row count and decision in first-appearance order. The API
does not average sizes across groups or expose an independent count of
process conditions. Every supplied group remains in the denominator.

For example, equal-sized unit counts do not follow from equal row counts:
with group sizes 4, 1, 1 and paired advantages per group 5, 1, −1,
the pooled advantage is 10/3 units. At a 1-unit margin just one of the
three groups clears it; one equals and one falls below. The API does not
infer physical independence, authenticate external group metadata, verify
a freeze, apply intervals, or test statistical significance. Keep grouping
semantics, full attempted roster and margin pre-frozen. Private labels in
output should not be published by default.
