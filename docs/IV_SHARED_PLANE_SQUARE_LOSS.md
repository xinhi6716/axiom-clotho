# Fixed-roster paired point forecast loss under common transfer

`score-iv-shared-plane-square-loss` uses the plan, seal, held and receipt contract of
[the registered interval comparison](IV_SHARED_PLANE_INTERVAL_LOSS.md), with
`plane-square-loss` schemas, no `alpha` field, and a singleton band for each
arm's point. The frozen design requires the same inputs, physical-owner roster,
route, units, independent attestations, gain/zero boxes and event clocks.
It cannot turn user attestations into gauge or chronology evidence.

For each owner, conditional on shared gain $g$ and zero $z$, the target is
$y=a+u g+v z$. Baseline loss minus candidate loss is
$(y-B)^2-(y-C)^2=(C-B)(2y-B-C)$. Each group has equal weight and each
owner has equal weight inside its group. The quadratic target term cancels
*before* evaluating extremes; obtain the exact attained range from two
rectangle corners, with no grid or independent choices by owner. Output is
in squared native units. The separate independent comparator permits
different nuisance values for every owner and is not a shared law.

Run:

```sh
clotho score-iv-shared-plane-square-loss \
  --plan examples/shared-plane-square-loss/synthetic-plan.json \
  --seal examples/shared-plane-square-loss/synthetic-seal.json \
  --held examples/shared-plane-square-loss/synthetic-held.json \
  --receipt examples/shared-plane-square-loss/synthetic-receipt.json \
  --out /tmp/new-paired-square.json
```

In that synthetic example, the difference is exactly +3 at every common
zero, whereas independently chosen per-owner zeros produce [-5, 11].
Zero at either endpoint is not strict dominance. This is a conditional
finite-roster result, not a confidence interval, population claim, or a
replacement for measured independent transfer qualification.
