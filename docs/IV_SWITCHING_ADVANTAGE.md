# Paired switching-voltage error advantage with a common truth bracket

Run `python tools/audit_iv_switching_advantage.py manifest.json`. Use a regular
UTF-8 JSON file containing the complete attempted roster:

```json
{
  "schema": "iv-switching-advantage-v1",
  "trajectories": [
    {"trajectory":"synthetic-a","observed_bracket":["0","3"],
     "baseline":"1","candidate":"2"},
    {"trajectory":"synthetic-b","observed_bracket":null,
     "baseline":null,"candidate":"2"}
  ]
}
```

Each row identifies one attempted trajectory, by a unique caller-defined ID.
Supply all voltages in the same declared unit as exact decimal strings. For a
valid closed observed bracket give `[lower, upper]` in increasing *numeric*
order (equality is permitted); for a sampled descending branch, do not pass
acquisition order as the order of these bounds. Baseline and candidate are
fixed **point** summaries, not intervals. Use JSON null for each independently
unavailable input. Keep such rows in the attempted denominator instead of
filtering them. Malformed non-null values, duplicate IDs or JSON keys, and
reversed brackets reject the entire input. The limits are 4 MiB and 20,000 rows.

For an observed crossing truth y in [L, U] and fixed predictions b and c,
the paired absolute-error advantage is f(y) = |b−y| − |c−y|; positive favors
the candidate. Because f is monotone (nondecreasing if b ≤ c, nonincreasing
otherwise), its tight attainable interval is the sorted pair f(L), f(U).
This shares the same y between the two errors; subtracting independent
worst-case ranges needlessly widens the interval. The first example above
attains [−1, 1], so a single imputed truth could flip the order. With [2, 3]
and the same predictions, it instead attains exactly [1, 1].

Bounds are exact rational strings (integers or numerator/denominator); there is
no decimal rounding or half-voltage imputation. Strict improvement requires
both endpoints strictly on that side of zero. A bound touching zero does not
establish strict improvement; an identically zero interval is `exact_tie`.
Rows missing any input are `unavailable` and show separate missing indicators.

Freeze and align the same attempted roster, switching definition, voltage units
and prediction summary rules before outcome access. The sibling
[sampled bracket tool](IV_SWITCHING_BRACKETS.md) can distinguish a known sampled
bracket from a missing prefix, left censoring, and no sampled crossing; this
tool does not turn those unavailable statuses into known truth bounds. A
sampled bracket does not on its own prove it bounds any particular continuous
event (e.g. earlier between-sample excursions). Treat results as conditional
on the supplied bound, not a continuous switching estimate, stochastic interval,
or evidence about other devices. This tool performs no fit or network call.
