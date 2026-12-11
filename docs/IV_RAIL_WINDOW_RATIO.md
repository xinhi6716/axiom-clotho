# Conditional read ratio over a rail-compliant whole I–V curve

A device may be usable only if **all** registered current samples stay inside
specified rails. Given that condition, what ratios of two prescribed mean
read currents can one and the same curve attain? Checking the rails and then
reporting an *unconditional* read ratio does not answer that question.

```sh
clotho predict-iv-rail-window-ratio --input examples/iv-rail-window-ratio/query.json --out new.json
```

The frozen query includes the ordered signed curve plan, one closed hard rail
per grid knot, two disjoint nonempty inclusive windows (each within one
branch, 16 read knots combined), and a registration tick no later than the
design freeze. Non-window knots still constrain admissibility. Both windows
use the arithmetic mean of the sampled currents, not a voltage- or
time-weighted integral. The ratio is dimensionless. This is a conditional
feasible set; it does **not** say how often a curve meets the rails.

**Model.** A single parameter pair θ=(gain,zero) belongs to the plan's closed
convex calibration support. At each knot, the affine center is fᵢ(θ) and
the independent hard error radius is eᵢ=radius × scaleᵢ. The query must
independently qualify simultaneous Cartesian attainability of the errors,
not just marginal/conformal coverage; missing or false qualification withholds
the prediction. Family/path and temporal prerequisites are checked by the
ordinary curve contract. Rail limits are fixed engineering conditions, not
ranges inferred retrospectively from held currents.

**Algorithm.** Clip the shared parameter polygon by
Lᵢ−eᵢ ≤ fᵢ(θ) ≤ Uᵢ+eᵢ at **every** knot. If nothing remains, the conditioning
event is empty. Otherwise the attainable current range is
[max(Lᵢ,fᵢ−eᵢ), min(Uᵢ,fᵢ+eᵢ)]. The switch lines of these max/min expressions
from both windows partition the surviving polygon. Within each cell each
window-mean endpoint is affine. With strictly positive denominator the four
endpoint quotients are linear-fractional and attain their extrema at cell
vertices (a quotient along a segment is a positive-denominator-weighted
average of its endpoint quotients). Enumerate prior/rail vertices, intersections
with the cell lines and all interior line crossings exactly. This also handles
lower-dimensional faces and negative numerators; no parameter grid is used.
Convexity of the joint parameter/current feasible set and continuity of the
positive-denominator ratio imply every value between the returned extremes
is attainable.

**Interpretation.** Each sharp endpoint carries the shared parameter pair,
the full current vector and both window means. Signed regular continued
fractions are encoded as [negative, binary-string terms]. The comparator
independently recombines the two conditional window-mean ranges and may be
too wide. An empty event returns `hold_no_jointly_rail_feasible_curve`. A
zero or negative attainable denominator, including a single zero on a
boundary, returns `hold_denominator_not_strictly_positive` and an explicit
minimum-denominator witness, not a finite ratio. The query SHA binds the
issued result to the exact input bytes; an existing output is not replaced.

**Synthetic example.** With numerator capped at zero on four knots, its
upper mean is −(|g−2|+|z|)/4 on [1,3]×[−1,1]. The denominator rail fixes the
other read to one. Every vertex of the original rectangular support gives
−1/2, yet the true upper ratio **0** occurs at the interior crossing (2,0).
The lower endpoint is −2. Removing the denominator rail would instead allow
zero denominator; the conditional result is not a claim about those curves.
