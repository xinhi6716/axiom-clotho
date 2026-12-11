# Lift a saved complete-grid forecast to one shared gain family

Use `lift-iv-complete-grid-gain-line --artifact MODEL.json --input QUERY.json --out NEW.json`
with a saved complete-grid Ridge and the registered held roster. The synthetic
query goes with the training example from `examples/iv_complete_grid_ridge`.
The query uses one ordinary visible row and names exactly one proportional
reference feature; the gain band and its independent certificate must be
available before issue. A band does not prove a monitor, phase or loading is
matched, and is not estimated from the target or a hidden curve.

Replace that recorded feature r by `s*r` for one positive unknown s, shared
over every signed knot. For each fitted head, substitute that value
symbolically into the deployed affine model before target inverse scaling.
The solver uses exact rationals on the stored binary64 inputs, neither
subtracting two rounded predicted currents nor refitting. Outputs are
`s_zero_base_cf`, `s_shared_slope_cf`, exact endpoint values in gain order,
and outward binary64 marginal brackets. The mathematical line can differ by
tiny rounding from the arithmetic entry point, which evaluates finite
point predictions. The intercept at zero gain is a coordinate for the
line, not an assumption that zero gain is in the admissible region.

Do not treat marginal brackets as a Cartesian complete-curve set. An
attained unknown gain is common across all registered branch-specific
knots. This command estimates no stochastic radius and does not absorb an
unknown additive zero or noncommon loading; report HOLD on unqualified
transfer. An unrepresentable binary64 support also yields HOLD. All
clocks and gain bounds are caller-supplied evidence, not inferred from a
matching field name. No instrument control or device efficacy is implied.
