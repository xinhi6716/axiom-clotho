# Which past-reference clock reading can distinguish future signed curves?

`clotho plan-iv-continuous-clock-probe --input examples/iv-continuous-clock/plan.json --out DESIGN.json`
ranks a finite bank of **equal-cost, one-shot continuous clock observations**.
It optimizes the worst remaining whole-curve ambiguity, not the expected
prediction error or accuracy of a mode classifier. If no candidate strictly
beats doing nothing, it selects none. Among tied improving candidates it keeps
the first registered. A physical response or measured probe result is not an
input.

Each registered vertex contains all actual reference ticks and the **entire**
future signed I–V curve. The caller must have separately qualified each
closed joint convex cell, its attainability and the exhaustive union of cells
for the stated path. Reference times are finite rationals in the same clock;
relative schedules alone cannot establish these assumptions. Cells may be
disconnected. An alternate world can choose another cell or another state in
the same cell. Within one world the same weights apply to all times and
currents. If only the vertices are actually attainable, supply them as
singleton cells instead. Do not use an independently fitted interval at each
knot as evidence for a joint convex cell.

For a candidate with true lag g = t[to] − t[from] and symmetric hard meter
error ε, two worlds can generate the *same* continuous report exactly when
|g(x) − g(z)| ≤ 2ε. Equality is attainable; their common report can be the
midpoint of the two true lags. The worst posterior diameter is therefore the
largest absolute current difference at any signed knot for such a pair of
worlds. Over each product of cells, intersect the product with this closed
slab. Each signed coordinate difference is linear and reaches its maximum
at a resulting vertex. A product edge changes only one factor. Its two slab
boundary intersections, plus original vertices remaining inside, suffice;
enumerating also non-edge chords within that factor adds feasible points
only. No sampling of reports or interpolation between different cells is
needed. A zero width slab and grid tie use the same closed test.

The fixture has three attainable worlds with lags 8, 10, 12 ticks and
responses 0, 10, 0 A at the second knot. The no-read diameter is 10 A.
Even with ±1/4 tick error these three report intervals are disjoint, so a
continuous reading reduces it to zero. The other reference is fixed and
cannot help. No single low/high cut separates the middle response from both
outer responses. With ±1 tick error the intervals touch, so the analog read
also leaves a 10 A diameter. This is a synthetic decision example, not
device or instrument validation.

## Registering and reading the design

The strict `clotho.iv-continuous-clock-probe.v1` JSON freezes the path and
clock, signed grid (A, both monotone sweep directions), ordered reference
IDs, their actual tick and response supports, and named candidate endpoint
pairs with `error_ticks`. Every number inside the support or error arrays is
a signed integer fraction `[numerator, positive denominator]`. Actual ticks
increase strictly in reference ID order and lie between `declared_tick` and
`capture_tick`. The design is declared before issue and
`issue_tick < capture_tick < target_tick`; planned reference events may be
either side of issue only when their reports were not accessible for the
decision. Boolean qualification fields are assertions, not authentication.
Do not infer that a physically unobservable past timestamp can be read, or
that a changed order is the same measurement policy.

Each certificate returns the diameter, its critical knot, both complete
trajectory witnesses, original cell IDs and two vertex indices per witness
(weights 1−w, w). It includes both true lags and one common report for the
candidate. All certificate numbers are exact signed continued fractions
with binary terms. The baseline has no report. Limits: 1–8 cells, 1–16
vertices each, 2–16 references, 4–128 knots and 1–16 candidates, an explicit
500,000 worst-case coordinate-visit budget and a 1 MiB input/output budget.
Oversized problems are rejected rather than approximated. Timing widths and
current here mean timing uncertainty and signed response in amperes; they
do not describe per-knot indicated-current error or a posterior distribution.
