# All prior monitors must agree on one signed amplitude pair

`predict-iv-multi-reference-fifth --input QUERY.json --out NEW.json` predicts the **additive fixture contribution** at attained-grid tick 4 using all three or four registered earlier point readings on a single reference route. It never takes a device-under-test (DUT) label. The fifth *device current*, material switching, measurement offset, physical mode identity and laboratory validation are not outputs.

## Input and target

Two distinct per-tick decay ratios, both strictly between 0 and 1, and their transfer loadings are independently fixed before the first reading. Let (A,B) be unrestricted signed amplitudes shared by all reads. The reference uses one pair of calibrated nonzero gains (g,h); the fifth target can have different calibrated signed gains (u,v), at least one nonzero:

```text
reference at k:  L[k] ≤ g r^k A + h s^k B ≤ U[k]       k in registered subset of {0,1,2,3}
fifth fixture:   F = u r^4 A + v s^4 B
```

Supply simultaneous hard bands on true, offset-corrected reference quantities. The feasible set uses precisely these Cartesian interval constraints and common amplitudes. There is no independence assumption on a stochastic noise process. Unmodeled coupled calibration-error constraints could narrow the set further; marginal confidence intervals by themselves are not simultaneous hard bounds. The rates and loadings cannot be fitted to this transfer packet; unknown rates/gains, offset, changing route, variable apertures or prior-vs-attained time mismatch require other data or another model.

[Strict-win input](../examples/multi-reference-fifth/strict-win.json) and [incompatible input](../examples/multi-reference-fifth/all-pairs-fit.json) give the full strict schema. Declare all expected ID/tick pairs in `clock.registered_reads` when freezing the grid and transfer. The received packet must match that roster exactly, with one unique identity per distinct tick. On the supplied common clock, every read satisfies

```text
freeze < attained = origin + k*spacing ≤ received < as_of < origin + 4*spacing.
```

A dropped, replaced, stale, late or unqualified read never silently reduces the analysis to a selected pair. The application cannot authenticate timestamps, custody, offset correction, transfer calibration or the declared roster. No DUT target field exists (even nested extras are rejected). Missing required evidence returns HOLD without support; malformed numbers/schema fail without creating the requested output.

All input rationals are `[signed_i64, positive_i64]`; arithmetic is exact. A serialized number is a sign flag and the finite simple continued fraction of its absolute value (partial quotients encoded as binary strings). No display rounding controls a branch; the exact closed bounds can be points.

## Why the bounds are sharp

Two distinct ticks have linearly independent normals. Any two strips form a compact parallelogram, possibly a segment or point, so the all-strip feasible polygon is compact if nonempty. Enumerate corners of every pair of strips, retain only corners satisfying **all** rows, and deduplicate. This includes every extreme point even in the degenerate cases. Linear projection onto (F) attains both bounds at those vertices (and every intermediate value is attainable by convexity). Output gives all signed amplitude vertices in lexicographic order, not perimeter order, and an actual amplitude witness at each bound. For an empty polygon the command returns a conflicting triple of registered ticks: in the plane, if every triple of convex strips intersected, all would intersect. No one read is automatically to blame.

## Same-data controls, not extra replicates

For *each* of the 3 or 6 possible individual pairs we project its own parallelogram onto the **same fifth target using the same input bands, gains, case and clock**. We report all bounds, widths, every min-width tie and the minimum width. This is the strongest single-pair hindsight comparator on that packet; its inputs are not new replicates. It does not select the actual forecast.

There is a stronger cross-check: with the nonzero fifth functional, fixing (F=z) leaves an affine line in amplitude space. Each reference constraint cuts that line to an interval (possibly empty, all of the line or a point). A value (z) belongs to every two-read projected interval exactly when every two such intervals intersect. Finite intervals in one dimension then share a common point. Thus **intersecting all the pairwise fifth supports is exactly the joint fifth support**, not an inferior independent baseline. It already uses all the readings; the full polygon additionally supplies amplitudes, shared endpoint witnesses and inconsistency localization.

### Two synthetic controls

* With rates (1/2,3/4), all gains 1, and bands at ticks 0,1,2 of `[-1,0], [-1,0], [0,1]` A, the pair supports are `[-65/64,57/128]`, `[0,61/64]`, and `[0,53/32]` A. The best individual pair is 0+2 (width 61/64 A). All reads together give **[0,57/128] A** (width 57/128, a 65/122 relative reduction). Endpoints are realized by `(A,B)=(0,0)` and `(-3,2)`. Neither probability nor a device improvement follows.
* Same route, four zero-width readings `0,0,0,1` A at ticks 0,1,2,3: **every individual pair has an exact solution and zero prediction width**, yet the all-read problem is inconsistent; rows 0,1 imply zero amplitudes but row 3 demands 1 A. Report null joint bounds and a conflicting triple, not a zero-width consensus.

More reads cannot widen the model-consistent support, but need not tighten it. Empty means the prerequisites plus data contradict, not that a defect or a specific fixture mechanism has been found.
