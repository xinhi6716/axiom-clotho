# One-bit forecast design with a shared comparator reference

`clotho plan-iv-pinned-adc-reference --input query.json --out plan.json` chooses **one** existing programmable comparator setting from a declared menu. It asks which one bit, if returned before issue, gives the smallest worst future-current width. It does not consume a code or a current. This is distinct from a finite alphabet of decoded numeric reports and from putting several nominal cuts on the same ADC.

## Physical boundary

- Both exact pins and the hard signal slew bound must be known **before design**, including a right constraint independent of any subsequently measured outcome. Times are `[left, probe, target, right]` on the same clock with `left <= probe <= issue < target < right` and `design <= probe`. A true `qualified` attests those constraints, the nonperturbing probe and its independent closed signed error interval.
- Let `k` be the one unknown calibration coordinate in the closed `calibration` interval. At the probe the comparator receives `Y = x + e + g k`. The selected real setting is `C = c + s k`, whose nominal level `c` and sensitivity `s` are explicit. The future target is `T = t + u k`, where `t` is latent current. Set `target_sensitivity` (`u`) to zero to predict latent current, not a moved instrument report. For nonzero sensitivity the same reference must remain qualified through the target, with no extra target error in this schema.
- `reference_menu_qualified` attests the common calibration plane, all signs/slopes, true programmable settings, closed code relation and timing of registration. It does not infer commonality, gain, offsets or tolerance from a reading. Use a different model for separate offsets that were measured to be different, time-varying drift, unbounded noise, changing physical state, additional read noise on the target or an unverified threshold. The numbers are exact binary64 rational inputs. No threshold rounding is hidden in the calculation.
- There are at most 128 distinct `(nominal, sensitivity)` pairs in the menu as supplied; the order is retained and exact ties choose the smallest original index. Different physical settings may have the same nominal value. Only one setting is used, so unresolved ordering across multiple simultaneous cuts is out of scope. Code 0 admits `Y <= C`, and code 1 admits `Y >= C`: a closed threshold tie admits both codes. Unreachable symbols remain explicit nulls. `guaranteed_timely` reflects an independent bounded-transport claim; otherwise both deadline widths revert to the cold reported-target width. The plan says nothing about an actual receipt.

Example (normalized synthetic current/time units):

```json
{
  "schema": "clotho.iv-pinned-adc-reference-query.v1",
  "case_id": "shared-bridge-demo",
  "times": [0, 3, 4, 7],
  "pins": [0, 0],
  "rate": 1,
  "error": [0, 0],
  "design_time": 0,
  "issue_time": 3.5,
  "qualified": true,
  "reference_menu_qualified": true,
  "guaranteed_timely": true,
  "calibration": [-1, 1],
  "probe_sensitivity": 1,
  "target_sensitivity": 2,
  "menu": [
    { "nominal": 0, "sensitivity": -1 },
    { "nominal": -0.5, "sensitivity": 0 }
  ]
}
```

The cold reported target is `[-5,5]`. In the shared model the first setting has worst width 6 and the second 15/2. Under the separate-reference relaxation the same settings instead have widths 10 and 19/2, so that relaxation selects the second setting. `strict_conditional_gain` compares the two selected settings **under the same shared model** (6 versus 15/2); it does not compare a true width to an artificially inflated bound. Without the timing guarantee the two deadline widths both become 10. If instead the target is latent and the probe and comparator couple with the same slope (`g=s=1`, `c=0`), the common term cancels from the comparator and the worst width is 4 rather than 6. Inverting the comparator slope for the latent target destroys that cancellation and gives width 6, not 4.

## Exact calculation and report

The physical bridge permits precisely the pairs `(x,t)` satisfying the two outer segment bounds and `abs(t-x) <= h`, where `h` is the rate times the probe-to-target gap. Each pair extends to a path by linear interpolation through all four known/possible values. Let `[P,Q]` and `[L,R]` be the two latent projected intervals. At fixed `k`, code 0 is possible iff `d0 = c + (s-g)k - e_lo >= P` and its latent target interval is `[L,min(R,d0+h)]`. Code 1 is possible iff `d1 = c + (s-g)k - e_hi <= Q`, with interval `[max(L,d1-h),R]`. The closed signed error extrema give original feasible worlds because the error is independent; this would not follow for an arbitrary noise/target dependence.

Add the **same** `u k` to each boundary. Each resulting boundary is affine on at most two segments. Check the calibration endpoints, the appropriate reachability equality and the clipping kink when they fall inside the declared interval. They include every possible optimum. The original feasible sets are compact and convex, and the reported target is affine; the resulting projection is a closed interval. Do not separately collapse `(s-g)k` and `u k` when the target shares the reference.

For `clotho.iv-pinned-adc-reference-plan.v1`, each non-null shared section includes the code's feasible calibration interval and the exact terminal reported-target range. Two witness vectors, one per target endpoint, are `[x,t,e,k,Y,C,T]`. **Each** vector uses a single `k` for all coordinates; the lower and upper endpoint worlds need not have the same unknown `k` as each other. Continued fractions are `[is_negative,[binary_partial_quotients...]]`. The candidate rows also carry exact relaxed ranges; those drop **only** equality of the probe, comparator and target calibration coordinates and are not original shared worlds. The same menu and one-bit budget apply to both choices. No target labels, observed codes, threshold reprogramming, training, probabilities, or device performance are inferred.
