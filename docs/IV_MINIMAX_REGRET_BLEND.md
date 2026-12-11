# Blend two frozen complete curves against hard prospective uncertainty

`predict-iv-minimax-regret-blend` takes equally weighted, ordered signed
knots and two point forecasts made with the same inputs. A separate,
preissue physical certificate must support the potential target family
$y_k=a_k+g u_k+z v_k$, with one shared qualified $g,z$ in a rectangle for
the whole curve. These are possible targets, not outcome labels. Do not
treat either forecast's own interval as independently certified truth,
or use a rectangle in place of dependent calibration knowledge.

Let $D=L_0-L_1$ be baseline minus candidate mean squared error, and
$Q=\operatorname{mean}_k[(p_{1k}-p_{0k})^2]$. The quadratic in actual current cancels in
$D$ so its exact range $[l,u]$ comes from two rectangle corners. The hybrid
prediction $p_0+w(p_1-p_0)$ has worst regret against the better **of the two
fixed arms in each possible world**

```
max(-w*l, (1-w)*u) - w*(1-w)*Q,    0 <= w <= 1.
```

Its exact minimum is attained at an endpoint, the line-switch point, or
one of the two branch stationary points. Ties use the smallest weight.
The report returns that weight, the entire blended curve, the worst
regrets of both unblended controls and one attaining shared truth corner.
Negative regret means the blend improves on both fixed arms throughout
the restricted family; it is not a statement about an unrestricted oracle.
All exact outputs use binary continued fractions and squared loss
is expressed in squared native units.

Run:
```sh
clotho predict-iv-minimax-regret-blend \
  --input examples/iv-minimax-regret-blend/query.json --out /tmp/regret-issued.json
```

Synthetic curves of all 0 or all 2 µA and a shared target in [0,2]
yield a 1 µA midpoint with worst regret 1 µA² versus 4 for either arm.
Unknown route/qualification or a late support certificate holds rather
than choosing a weight. The input digest is not independent
physical attestation. This rule gives no expected loss or coverage outside
its prospective support.

For a preregistered operating point, the [signed-drop guard](iv_drop_guarded_regret_blend.md) restricts the continuous blend to weights that preserve a separately qualified decision, or abstains when no minimizer is admissible.
