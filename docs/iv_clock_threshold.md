# Select one clock bit before a signed response forecast

`clotho plan-iv-clock-threshold --input QUERY.json --out NEW.json` ranks a
predeclared finite bank of thresholds for a single timestamp observation on a
past reference, not a future device response. Its objective is the **maximum
remaining signed response diameter over the two possible observed bits**, not
mean width, mode classification accuracy, or a probability. An unusable probe
never appears to improve by having an impossible branch artificially scored zero.

The strict `clotho.iv-clock-threshold.v1` query names `path_id`, `clock_id`,
`past_reference_id`, and `signal_unit` (A or V). It has
`declared_tick < issue_tick < probe_tick < target_tick`, explicit
`joint_attained_cells_and_meter_ambiguity_qualified`, nonnegative meter hard
`ambiguity` in lag ticks, unique registered rational `cuts`, and `cells` with
unique IDs and joint `vertices` (`lag`, `response`). All fractions are
`[signed numerator, positive denominator]`; output bounds use exact signed
continued fractions with binary coefficients. Each cell must represent a
qualified closed convex set of **attainable** lag and forecast values on that
path. Distinct cells need not be connected and may not be interpolated.

If the measured lag may differ from true lag by ±δ, low is possible when
lag ≤ cut+δ and high when lag ≥ cut−δ; both are possible at an exact tie.
For each case, a clipped convex cell reaches its projection extrema at
surviving vertices or edge intersections. Intersecting every crossing vertex
pair is sufficient: it includes all the edges, and each extra chord lies
inside the original cell. The command reports each possible mode separately
and a diameter envelope, not an assertion of continuous union support.
First in plan order breaks equal improving cut ties. Without a strict
worst-case reduction it selects no cut. It adds no information about coverage
probabilities or economics; the inputs supply, rather than establish, the
path match, timestamps and qualification.

Run the synthetic fixture:

```sh
clotho plan-iv-clock-threshold --input examples/iv_clock_threshold/separating.json --out selected.json
```

Modes with possible (past lag, future response) of (−1,23) and (1,24)
can be separated by cut zero if δ=1/4. If both instead have past lag zero,
no threshold helps even though future responses remain different. With
δ=1, the true separation is at the ambiguous boundary and no strict
improvement is claimed. None of these numbers are measured silicon.
