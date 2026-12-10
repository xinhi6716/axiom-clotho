# Three signed-error point reports: an exact future support

Use this command for a **latent point** of current (A) or voltage (V) on one
unchanged scalar trace. It requires a physically qualified common clock, three
nonperturbing point observations already received when the forecast is issued,
a separately qualified hard bound `M` on the magnitude of the second time
derivative, and independent qualification of the *joint error set as the full
Cartesian product* of three closed signed intervals. This last condition is not
a claim of statistical independence. Shared unknown offset, finite acquisition
apertures, filter averages and independently clocked instrument commands do not
automatically meet these conditions.

```sh
clotho issue-iv-three-point-error-box --input query.json --out new-forecast.json
```

A reproducible synthetic input is
`examples/three_point_error_box/signed_query.json`. With unit time spans and
`M=1` it reports zero three times, but with **signed report-minus-latent**
errors [13/16,7/8], [−1/16,0], [−1/16,0]. The three possible true intervals
are therefore [−7/8,−13/16], [0,1/16], [0,1/16].

* The exact future support is **[−17/16, 7/8)**, width 31/16. The lower
  endpoint is reachable. The upper is a limit only; it is not a possible
  exact future value.
* Solving the three two-point problems at the same target, using the same
  reports, errors and curvature cap, and intersecting those closed forecasts
  gives **[−17/16, 9/8]**, width 35/16. The extra 1/4 is eliminated by
  requiring a *single* C² trajectory to explain all three observations.
* The conditioning pasts for the limits are [−7/8,1/16,0] and
  [−13/16,0,1/16]. Each is a physically possible past in the *assumed model*;
  the second is not a certificate that its open future limit can occur.

**How the optimization works.** Let `a,b` be successive past time spans and
`tau` time from the latest point to the future target. Writing `P` for the
latest-pair straight-line extrapolation, the excess or deficit of the last
secant over the first is `S`. The feasible slab is
`|S| <= M*(a+b)/2`. The nominal upper corner (earlier high, middle low,
latest high) need not be feasible. Lowering the first, raising the middle
or lowering the last spends 0, `tau*a/(a+b)`, or `b+tau` units of `P` per
unit reduction in `S`. Applying those adjustments in that order selects an
actual point maximizing both quantities in the slab. The exact fixed-triple
upper solver is applied there without rounding; reflecting the complete box
gives the lower side. For example, with `M=0` and all three true intervals
[−1,1], the correct support is [−2,2]. Restricting candidate true points to
the eight original corners would give only [−1,1], missing both extrema.

**Reading the output.** `support_cf` is the pair of infimum/supremum values;
always check `endpoints_attained` before treating equality as membership.
`zero_in_support` is exact membership, not a positive separation margin.
`all_pairs_intersection_cf` is a control, not an alternative single-world
witness. Exact numbers use the project's signed binary continued-fraction
format. A closed interval can shrink as a **set** without shrinking its width.
No data after issue are legal inputs. If the Cartesian contract is false,
a reading is unavailable, no single trace fits the assumed curvature and error
bounds, or an endpoint needs a nonrational square root, no partial numerical
result is issued. Such a hold is not evidence of zero signal, hardware failure,
or prediction error. This construction alone is not an accuracy benchmark on
new devices, lots, or processes.
