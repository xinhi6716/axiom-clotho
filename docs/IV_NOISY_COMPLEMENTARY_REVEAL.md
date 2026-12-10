# When do bounded read errors erase the benefit of choosing the second reveal?

This is an exact, synthetic **offline** experiment. A key unmasks an already
registered value of one immutable trace. Nobody changes the acquisition,
repeats a measurement or feeds a future target to the predictor. Each of the
three keys must be available in either slot at equal cost. We compare
remaining feasible target diameter, not average error, probability of
coverage, or silicon accuracy.

## Family and result

On the normalized family, the target is `0 <= q <= 2` and the allocation
is `0 <= t <= 1`. Two hidden offsets satisfy `|u| <= t` and
`|v| <= 1-t`; the signed drift `K` and error halfwidth `h >= 0` are fixed
before release. The three registered reports are:

    T = t (exact),     A = q + Kt + u + eA,     B = q + Kt + v + eB.

Freeze one independently qualified error law: **common** permits any
`eA=eB` in `[-h,h]`; **separate** permits the entire closed box
`[-h,h]²`. Neither is a stochastic independence claim. Re-reading A or B
yields the very same report and error. The declared joint support, not just
three marginal intervals, must be possible. These premises are supplied by
the synthetic design; a real archive would need independent evidence.

| Strategy | Sharp worst-case target diameter |
| --- | --- |
| T,T; T,A; T,B; A,A; B,B, in either order | 2 |
| A,B, in either order | min(2, 1 + abs(K) + 2h) |
| Best adaptive, even allowing any first key | min(2, 1 + 2h) |

Adaptivity strictly improves the best fixed pair **iff** `K != 0` and
`h < 1/2`. At `K = ±2, h = 1/8` the widths are **2 versus 5/4**.
The gain disappears both at zero drift and when the read error reaches
`h = 1/2`. Identical minimax widths in the two error laws do *not* imply
identical compatibility of actual reports.

## Why the extremes are attained

* The mean of A and B is q+Kt+(u+v+eA+eB)/2. At a common pair of reports
  two values of Kt differ by at most |K|; their mean nuisance can differ by
  at most 1+2h. For K≥0, the worlds (q,t,u,v,eA,eB)
  `(0,1,1,0,h,h)` and `(1+K+2h,0,0,-1,-h,-h)` have the same A and B.
  For K<0 use `(0,0,0,1,h,h)` and `(1-K+2h,1,-1,0,-h,-h)`.
  If the candidate separation exceeds 2, convexly mix the *entire high
  world* toward the low until q=2. All selected reports are affine and stay
  equal, and every bound remains closed. Each other fixed pair can hide the
  full prior, even with zero errors: at t=1 vary u between 1 and -1 for
  T,A or A,A; at t=0 vary v for T,B or B,B; T,T cannot constrain q.
* An optimal adaptive policy reveals T first, then A for t≤1/2 or B for
  t>1/2. After a particular t its selected worst-case width is
  `min(2, 2*min(t,1-t) + 2h)`. Conditioned on T the single key gives a
  strip of exactly that maximal width: for the selected key take its
  offset and error at opposite endpoints in two worlds, then clip as above.
  At t=1/2, `(0,1/2,1/2,1/2,h,h)` and
  `(1+2h,1/2,-1/2,-1/2,-h,-h)` have *all three reports* identical
  (clip again if necessary). This proves a lower bound for **every**
  two-step policy, not just policies starting with T. The returned plan
  includes actual attaining worlds for all six fixed alternatives and for
  the unrestricted adaptive lower bound. The chooser lists every minimizer,
  including a repeated T when the target-span cap makes all choices tie.
* The proof relies on hard support, not on independent zero-mean noise
  averaging away. The construction uses common errors and is therefore
  admissible in either law. At h=0, both reduce to the old normalized
  [exact-reveal case](IV_COMPLEMENTARY_REVEAL.md); the old command is unchanged.

## Conditioning on the actual two reports

Let x=q+Kt. For fixed reported a and b, require
`|a-x| <= t+h` and `|b-x| <= 1-t+h`, intersecting with the rectangle in
(t,q). For **common** error the three closed intervals for e have to overlap:

    [-h,h],   [a-x-t,a-x+t],   [b-x-(1-t),b-x+(1-t)].

On a line, pairwise overlap suffices. The two strips above check overlap with
the first interval; the remaining pair additionally demands `|a-b| <= 1`.
For **separate** errors that last restriction does not apply. With K=0,
h=1/2, (a,b)=(2,0), separate errors give the exact band **[1/2,3/2]**;
common error returns **incompatible**, not a fabricated interval. Equality
at |a-b|=1 remains admissible. A repeated key must match exactly in either
law. Unobserved T is projected, not silently set to a reported or central
value. Every endpoint is accompanied by one full six-coordinate world
consistent with *all* reported numbers. Polygon vertices, including line
and point intersections, and endpoint witnesses use exact rational algebra.

## Runnable fixture

Set `CLOTHO` to the native binary; run from the repo root with fresh outputs:

```sh
D=examples/iv-noisy-complementary-reveal
"$CLOTHO" plan-iv-noisy-complementary-reveal --input "$D/synthetic-menu.json" --out plan.json
"$CLOTHO" choose-iv-noisy-complementary-reveal --input "$D/synthetic-menu.json" --first "$D/synthetic-first.json" --out choice.json
"$CLOTHO" apply-iv-noisy-complementary-reveal --input "$D/synthetic-menu.json" --first "$D/synthetic-first.json" --choice choice.json --second "$D/synthetic-second.json" --out target.json
```

The fixture uses common error, K=2, h=1/8. T=1/4 selects A; reported A=2
gives q in **[9/8,15/8]**. Input rationals are signed integer pairs with
positive denominator. Output uses signed continued fractions:
`[negative,[binary_integer_quotients...]]`. The ordered world coordinates
are **q,t,u,v,eA,eB**. Fixed protocols predeclare an ordered pair, e.g.
`{"kind":"fixed","keys":["B","A"]}`. Unknown fields or mismatched digests
are errors; unqualified, late, missing or incompatible inputs yield no
target band. The second receipt binds the first-only choice and the choice
is replayed exactly. Digests and asserted ticks do not authenticate actual
hardware, independent registration or an unobserved physical error law.
