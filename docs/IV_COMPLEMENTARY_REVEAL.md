# Two reveals when either read can come first

A policy that wins only when everyone is forced to start with the same read
may lose to a different pair of fixed reads. This command compares an adaptive
policy with **every ordered pair** drawn from the same three equal-cost exact
reveals, including repeats. The six distinct fixed cases suffice because the
observations commute. The comparison is worst-case diameter of the compatible
target set, not a learned accuracy or a mean error.

## What is known before release?

Freeze a scalar target `0 <= q <= H`, an allocation `0 <= t <= 1`, and two
signed nuisance contributions `|u| <= c t`, `|v| <= c (1-t)`. The known
drift loading is `K` of either sign; `H,c >= 0`. The entire joint set is
assumed possible. The menu is `T=t`, `A=q+Kt+u`, `B=q+Kt+v`. A reveal
unmasks an exact value on the **same immutable trace**. Repeating a key
unmasks the very same value, not another independent error realization. All
three keys must be available at either slot, with equal cost. The released
target is never an input. For a real source, the joint support, exact readout
and full equal-cost menu would need independent evidence. This example is
synthetic; none of these premises follows from a measurement label. These
commands neither select an instrument setting nor simulate a skipped pulse.

## All fixed alternatives and the sharp adaptive bound

| Fixed pair | Sharp maximum remaining target diameter |
| --- | --- |
| T,T | H |
| T,A or T,B | min(H, 2c) |
| A,A or B,B | min(H, c + max(c, abs(K))) |
| A,B | min(H, c + abs(K)) |

For T,A the shared T fixes the offset Kt and leaves at most 2ct, maximized at
t=1; T,B reaches 2c at t=0. For a repeated key its nuisance range alone sets
the width. For A the extrema of Kt+u occur among 0 and K±c; for B the extrema
of Kt+v occur among K and ±c. For A,B their average equals q+Kt+(u+v)/2
with absolute local contribution at most c/2. At K>=0, worlds
`(q,t,u,v)=(0,1,c,0)` and `(c+K,0,0,-c)` give identical A,B.
For K<0 use `(0,0,0,c)` and `(c-K,1,-c,0)`. When H clips a bound, mixing
the high world toward the low one preserves both exact reports and reaches
the clipped target. Each row returns two attaining worlds; no marginal
minimum from a different world is used.

After T, reveal A if t<=1/2 and B otherwise. The worst remaining width at
that t is `min(H, 2c min(t,1-t))`. At t=1/2 the worlds
`(0,1/2,c/2,c/2)` and `(c,1/2,-c/2,-c/2)` give **all three** identical
observations. If H<c use the same convex clipping. This lower bound therefore
applies even if any first key or subsequent rule were allowed. The adaptive
two-reveal policy achieves the global optimum `min(H,c)`; the best fixed
policy achieves `min(H, 2c, c+abs(K))`. At H=2,c=1,K=±2 the widths are 2 vs
1, without forcing fixed policies to begin with T. At K=0 both widths are 1:
fixed A,B already match the adaptive policy. A small span or zero uncertainty
can also erase the gain. The deterministic tie rule prefers A at t=1/2;
the choice lists every minimizer, including repeated T when the target prior
already caps every second option at the same width.

## Replaying the runnable example

From the repository root, point `CLOTHO` at a built native binary, use a fresh
output directory, then run these commands (each output must be new):

```sh
Q=examples/iv-complementary-reveal/synthetic-menu.json
F=examples/iv-complementary-reveal/synthetic-first.json
S=examples/iv-complementary-reveal/synthetic-second.json
"$CLOTHO" plan-iv-complementary-reveal --input "$Q" --out plan.json
"$CLOTHO" choose-iv-complementary-reveal --input "$Q" --first "$F" --out choice.json
"$CLOTHO" apply-iv-complementary-reveal --input "$Q" --first "$F" --choice choice.json --second "$S" --out target.json
```

Here T=1/4 selects A. Receiving A=2 restricts q to **[5/4,7/4]**. Fractions
on input are signed integer pairs with positive denominator; exact endpoints
on output use the repository's signed continued fraction representation:
`[negative,[binary_integer_quotients...]]`. World coordinates are always
ordered **q,t,u,v**. To preregister a fixed route, select e.g.
`"protocol":{"kind":"fixed","keys":["B","A"]}`; issue both receipts with
their fresh digests. Fixed-mode conditioning does **not** silently reveal T.
It intersects the stated read strips with the closed (t,q) rectangle, projects
q and returns complete attaining worlds. Missing, out-of-support or late
receipts do not become point predictions. A changed key or wrong query/choice
digest is rejected. Digest identity binds bytes, not the truth of a clock or
the claimed independence of an external custodian.
