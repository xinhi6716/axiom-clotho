# Size a complete-roster held-lot evaluation

Use `clotho plan-iv-held-lot-power --input DESIGN.json --out NEW.json`
before holding out or measuring lots. It plans the **joint margin** gate of
[the held-lot scorer](iv_held_lot_transfer.md): each success requires strict
greater-than-5% raw amperes MAE improvement and non-increasing asinh MAE
on the same complete lot. This is not power for the scorer's separate
aggregate-and-direction gate, and not a calibration sample-size calculation.

```json
{
  "schema": "clotho.iv-held-lot-power-query.v1",
  "max_offered_lots": 60,
  "success_given_complete": [4, 5],
  "per_lot_completion": [9, 10],
  "target_power": [4, 5]
}
```

Pass rational [numerator, denominator] probabilities, denominator 1–10,000,
positive target, and a budget of 1–120 independently produced test lots. The
scenario assumes independent, identically distributed lot outcomes with
completion probability q and conditional joint-success probability p. The
planner does not infer either probability from pilot data. The hypothetical
all-complete power is still displayed for a q=0 sensitivity input, where
the actual probability of clearing the gate is zero.

For each complete fixed size n, choose the smallest k with
`Pr(Binomial(n, 1/2) >= k) <= 1/20`; if none exists, k is null and the
gate has zero rejection probability at that n. Under the separate design
alternative, full-roster rejection probability is
`q^n * Pr(Binomial(n, p) >= k)`. Under the composite null, the scorer's
binomial comparison requires independently qualified per-lot probabilities
at most half given complete data. The input scenarios do not authenticate
that claim or physical independence. Missing curves are not deleted to
make n smaller. A success probability in an incomplete lot is irrelevant
to this complete-roster gate.

Output exact decimal-string [numerator, denominator] pairs (not necessarily
reduced) for the null tail at the chosen cutoff, hypothetical all-complete
power, and unconditional power. A null critical count has zero rejection
probability. The plan shows the smallest n meeting target (null if none),
the exact highest-power design in the specified range (smaller n wins a
tie), and the design that spends the full lot budget.

The example's best design is 8 lots with 7 successes required, but power is
only about 0.217. With q=1 and p=0.8, the target first clears at 18 lots;
submitting 18 lots when q=0.9 gives only about 0.130. With q=1 and p=0.7,
it first clears at 37 lots. Power can decline when more offered lots make
the complete roster less likely. Freeze one design; scanning candidate n
before data is not permission for interim testing, pooling correlated lots,
or re-estimating criteria after seeing outcomes.
