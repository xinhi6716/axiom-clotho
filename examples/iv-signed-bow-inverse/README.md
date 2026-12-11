# Three signed standards → a prospective inverse (synthetic fixture)

```sh
cargo run --manifest-path rust/Cargo.toml -p clotho-cli -- \
  issue-iv-signed-bow-inverse --input examples/iv-signed-bow-inverse/query.json --out issue.json
```

The query supplies three previously attained and independently identified standards
at physical `-S,0,+S` at separately resolved event ticks, their signed reports and hard error intervals, and a
target-free band for a later **reported raw** DUT voltage or current, obtained by
the issue time. It never supplies a future DUT reading, truth, or instrument command
as an achieved level. The response is a conditional identification interval, not
a trained accuracy result or probabilistic coverage guarantee.

**Declared transfer.** For `u=x/S ∈ [-1,1]`, let
`h(x)=a+d*u+e*(1-u²)`. `e` is in raw signal units; it is the midpoint
deviation from the endpoint chord. A finite prequalified interval for `e` must
include 0. The positive floor `minimum_gain` is per *physical* x, not u.
The constraints `d ± 2e >= S*minimum_gain` enforce the derivative floor on
the full signed interval. Three standard true responses are bounded by
`report-error_hi <= h <= report-error_lo`. All standard and target error
boxes are jointly Cartesian, closed hard sets. If errors share a latent
offset beyond this family, this is the wrong contract.

**Why the endpoints are sharp.** The three independent linear functionals
`a-d, a+e, a+d` bound a compact convex coefficient polytope. Intersect
all triples of independent boundary planes and retain only feasible vertices
(including points/segments/singular faces). For a fixed true raw level y,
every vertex map is strictly increasing. At the smallest vertex inverse all
other vertex responses are ≤ y. A convex combination of those responses
cannot cross y earlier. Reverse for the upper bound. Each extreme therefore
has an attaining coefficient vector, standard errors and DUT raw/error corner.
Continuity over the connected coefficient/raw/error product gives **every**
physical value between the endpoints, not just the two extrema. Extremizers
may be different worlds; this is one knot, not a joint multi-knot envelope.

The command refuses to crop: the full corrected raw band must be invertible
on [-S,S] for **every** allowed coefficient vector. Otherwise
`hold_outside_common_raw_domain` gives the common true-raw range (or null if
empty), not an extrapolation. `incompatible_standards` means the family has no
feasible coefficient vector at all. The nested affine control fixes e=0 but
changes no data, error, slope prior, or domain.

**Reading a certificate.** Each endpoint gives a signed increasing-root
certificate `polynomial_cf=[c0,c1,c2]` in actual physical x. The exact answer is
the unique zero of `c0+c1*x+c2*x²` on [-S,S]; `rational_x_cf` is filled whenever
that root is rational. CF values follow the native signed binary-quotient
continued-fraction format. The directed binary64 bracket is only for display;
selection uses exact signed-polynomial comparisons. Standard errors are ordered
minus, zero, plus and equal report minus h. For the sample, the three raw
standards are -1, 1/4, +1; an affine map is impossible, and a raw forecast
0 means exactly `2-sqrt(5)`, which is **negative**. Flipping only the middle
reading gives its positive mirror. With uncertain standards, both signs can
remain possible: zero nominal offset is not a sign decision.

**Physical scope.** All sources bind to the same monitor, plane, route, setup,
range, polarity, aperture, clock and unit. A false external qualification,
unmodelled drift, path-specific DUT offset or saturation is not discoverable
from matching strings or hashes. With unknown transfer shape the command holds:
both `h=x` and `h=x+x(1-x²)/4` match all three exact standards for S=1 and
are strictly increasing, yet produce 1/2 and 19/32 respectively at x=1/2.
Thus a midscale standard alone cannot justify the even-quadratic assumption.
No device, metrology or unseen-lot validation is claimed.
