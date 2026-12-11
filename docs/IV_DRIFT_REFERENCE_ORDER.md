# Plan signed reference order before three acquired anchors

`plan-iv-drift-reference-order --input QUERY.json --out NEW.json` ranks
all six equal-budget orders containing both endpoint levels A and B.
Only a strictly interior fourth target is considered, and its time must
follow all three observations. The result is a design before any reports
are collected, not a forecast of measured current.

Under one qualified affine transfer in physical level and actual time,
let $r$ be the unique singleton-reference weight obtained from the target
level. If slots i and j repeat the other level and slot s is the singleton,
the late repeat weight is

```
w_j = (T - r*t_s - (1-r)*t_i)/(t_j-t_i).
```

The early weight is $1-r-w_j$ and the singleton weight is $r$. Since
$T$ follows all anchors and $0<r<1$, the early weight is negative.
The sharp support radius is the sum of each absolute weight times its
registered independent symmetric error radius. Under independent,
strictly ordered time boxes, this is a positive affine function of a
linear-fractional coordinate with positive denominator. Its maximum
is attained at a time-box corner; the reported corner and weights
replay it. Add target readout error for a future check, not for a
latent target prediction. Ties rank by lexical order. Nominal midpoint
width is returned separately without substituting it for the robust one.

For A=−1, B=+1, target 0, slots at 0, [3/4,5/4], 2 and 3, equal
unit error radii, choose ABA (BAB ties). The nominal radius is 5/2,
but it increases to 21/8 at the earliest permitted middle tick.
All continued-fraction components are base 2. The exact input
fixture is [synthetic](../examples/iv-drift-reference-order/query.json).
A separate qualification must cover time-affinity, common path,
attainment, clock and independent error boxes. Unknown qualifications
and stale designs hold; clock boxes touching or overlapping are not
silently treated as ordered. Nonlinear drift and dependent timing
require a different design; this is not a guarantee for a device.
