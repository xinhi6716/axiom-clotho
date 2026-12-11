# Predict the joint signed terminal work and charge envelope
`predict-iv-work-charge-envelope` uses the complete prospective work query
with a distinct schema and an independently qualified time/path model.
Work is the signed integral of V times I in joules; charge is the signed
integral of I in coulombs. Both use the same gain, zero, and realized
residual at every knot. Separate coordinate extrema do not give an
attainable rectangle.

The work functional uses the exact integral of two linear signals;
charge uses the exact trapezoid of current. Each hard nodal residual
maps to a line segment in the work-charge plane. The exact result is
the convex hull of projected calibration vertices plus the Minkowski
sum of these segments. Incremental 2D hulls preserve all extreme
vertices without enumerating exponentially many noise combinations
and carry an attained gain/zero and current vector for each. Singleton,
line and polygon supports remain distinct. The axes use J then C in
each pair, encoded as signed binary continued fractions.

The [synthetic query](../examples/iv-work-charge-envelope/query.json)
has one nonzero residual radius, coupling signed work and charge. It
uses no new measurement or held label. Unknown qualified reconstruction,
acquired timing, or inadequate same-path support yields HOLD. The
result is not a statement about dissipation or switching energy alone.
