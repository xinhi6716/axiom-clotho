# Can one signed endpoint calibration predict two untouched interior standards?

Use two independent known reference levels on the **same** monitor, plane, range, setup, signal unit and qualified stable time window. Issue both forecasts **before either interior reading**. The joint forecast is the set of reported pairs attainable with a **single** pair of signed endpoint ordinates. It is stronger than issuing two unrelated bounds. This tool is for reference transfer, not specimen I–V fitting, temporal ABA drift diagnosis or instrument control.

```sh
clotho issue-iv-mirror-standards --input examples/iv-mirror-standards/query.json --out issue.json
# In the example reveal replace the placeholder with the SHA-256 of the exact issue bytes.
jq --arg d "$(sha256sum issue.json | cut -d' ' -f1)" '.issue_sha256=$d' \
  examples/iv-mirror-standards/reveal.json > observed.json
clotho score-iv-mirror-standards --input examples/iv-mirror-standards/query.json \
  --issue issue.json --reveal observed.json --out result.json
```

## What is sharp?

Let left and right attained levels be `L < 0 < R` and the two independently attained interior levels `m,p` satisfy `L<m<p<R` and `m+p=L+R`. The signed normalized coordinates of the interiors are `−s,+s`, where `s=(p−m)/(R−L)`; the physical midpoint need not be zero. Denote the true endpoint ordinates by U,V. Their closed signed errors (reported minus true) give a rectangle. Intersect that rectangle with the positive **secant**, not derivative, constraint `g_min ≤ (V−U)/(R−L) ≤ g_max`. No Gaussian noise assumption is made; four independent Cartesian hard error intervals are required. A common drifting offset is **not** four independent errors.

Write `C(x)=((1−x)U+(1+x)V)/2` for the common endpoint chord. The issued null is the full convex hull of `(C(−s)+err_minus, C(s)+err_plus)`. After reveal, write A,B for the true interior ordinates allowed by the two reports and their own error intervals. In the shared degree-at-most-three family

```text
f(x) = C(x) + (1−x²)(E+x O),     k = 1−s²
E = ((A+B)−(U+V)) / (2k)
O = ((B−A)−s(V−U)) / (2ks)
```

both coefficients are in the raw signal unit. E is the signed even departure at the normalized midpoint; O is the signed odd coefficient for the displayed basis, not the unnormalized cubic monomial coefficient. For any particular realization, all four observations use the same U,V. Since these maps are affine on the clipped anchor polygon times two closed intervals, the convex hull of the mapped Cartesian vertex combinations is **exact**, including degenerate segments and points. Every reported boundary vertex has one simultaneously feasible source witness; convex combinations of witnesses attain interior points. The projections give sharp separate E/O bounds, **not** a Cartesian replacement for the polygon.

* `affine_compatible`: the *pair* (0,0) is in the coefficient polygon (equivalently, the two reports jointly belong to the issue). Closed-boundary contact counts.
* `quadratic_compatible`: some common solution has O=0; `odd_only_compatible`: some common solution has E=0. Both can be true with different solutions while affine is false.
* `separate_affine_compatible` is a **diagnostic only**: each raw reading fits its own marginal issued interval. It may pass even when the joint forecast fails.

The signed-ordinates and gain rectangles are closed. Arrays in the query are `[left,right,minus,plus]`; `reads` are in distinct registered minus,plus event order. Issue polygon witnesses are `[true left,true right,signed error minus,signed error plus]`. Score polygon witnesses are `[true left,true right,true minus,true plus]`. The polygon and witness arrays share vertex order. Exact output uses `[negative,[q0,...,qk]]` where each q is an unsigned base-2 continued-fraction quotient: `[false,["0","100"]]` is 1/4, not 0.01.

## Two falsifiers and a limit

1. In the saved synthetic example, `f(x)=x + x(1−x²)/4` agrees with `x` at both endpoints **and at the center**. Its derivative is at least 1/2 on [−1,1]. At ±1/2 it reports ±19/32, not ±1/2. The exact output is E=0, O=1/4. Even this smooth, strictly increasing cubic defeats a single center check.
2. With exact unit secant, anchors −1,+1 and both signed endpoint errors in [−2,0], true endpoints are `−1+z,1+z`, with one shared `0≤z≤2`. At ±1/2, exact reports −1/2 and 5/2 separately fit z=0 and z=2. **No single z fits the pair.**
3. Any `λ(1−x²)(x²−s²)` added to a compatible curve vanishes at all four levels. Therefore the mirror pair cannot identify a unique transfer law outside the four knots. Four exact points always admit a cubic; the full degree-three interpolation isn't a goodness-of-fit test. Even/odd labels describe departures from a secant conditional on the family, not physical component or drift attribution. Route, thermal or time-dependent changes can mimic them; the positive secant by itself does not guarantee a globally monotone interpolant.

## Evidence rules

Before issue: provide four distinct registered reference IDs, signed physical levels, gain and four error bands, design time, event-validity interval, two distinct attained anchor events and independently received reports **strictly before** issue. Both independent interior events must occur after issue and within the valid interval. `same_path_stable` is a supplied qualification across all four standards, not inferred from matching ID strings. Query schema accepts no interior outcomes. Score reproduces the exact original issue from the original query bytes **before opening the reveal**. Changed query bytes, altered issue bytes (even whitespace), wrong digest/case/owner, unknown fields or wrong role order cannot score. Each reveal must match the registered event, qualified path, unit, owner and independently achieved rational level, with receipt between that event and scoring. Missing/unqualified data yield HOLD without numerical results, never a model contradiction. Receipt/scoring may be later than event validity; that interval governs physical observations. Outputs are created at new paths without overwriting the original records. Disclosure/chronology attestations and SHA binding do not independently authenticate a physical lab record.
