# Native paired MAE advantage

Use `clotho_core::saved_comparison::compare_saved_mae_advantage` with the
observations, candidate predictions, and reference predictions you had
already saved. The strict in-memory contract and ordered, unique row IDs
must match exactly. The result is baseline MAE minus candidate MAE, in the
target's stated unit. A positive number favors the candidate. This adds
effect size to the distinct per-row win/tie/loss comparison: the most
frequent winner and the smaller mean error can be different.

The function subtracts exact absolute errors of the represented binary64
inputs before averaging and rounds the final result once, ties to even.
It can detect a difference hidden by a tie between separately computed
float MAEs, or cancellation between errors too large to fit in a float.
The separate exact direction remains available if the aggregate is nonzero
but rounds to unsigned zero. A final rounded infinity is an explicit
numeric overflow. No existing CLI or output schema changes.

Rows receive equal weight. If one physical device contributed more rows
or a denser voltage grid, this is not automatically a device-balanced
effect. Use a predeclared weighting or unit-level protocol for those
scientific claims. No row checking can authenticate device identity,
a fitting procedure, or what information forecasts had access to.
