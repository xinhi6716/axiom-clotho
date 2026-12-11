# A simultaneous whole-device band across a *sequence* of timing modes

If a device must pass both a slow and a fast sweep, two separately calibrated 90% bands are not a 90% paired guarantee. Failures can be disjoint: two modes each covering 9 of 10 can cover only 8 of the same 10 owners together. Conversely repeated sweeps on one device never increase the number of independent calibration devices.

```sh
clotho calibrate-iv-paired-mode-band \
  --plan examples/iv-paired-mode-band/plan.json \
  --input examples/iv-paired-mode-band/calibration.json --out NEW.json
```

**What is ranked.** For physical owner i and registered mode m, take the largest absolute prediction error divided by the frozen positive scale at its knot, over **all** registered signed knots and named repeat acquisitions. Then take the largest of these mode scores for that owner. Rank these owner maxima at `ceil((n+1)(1−alpha))`, including ties. If the required rank exceeds n, report no finite radius. A radius q gives center ±q×scale at each registered knot for each mode and repeat. Centers may differ by owner and mode. Arithmetic uses exact supplied binary64 values, rational scales, and canonical continued fractions, not rounded displayed currents.

Three outputs use the **same complete physical owner roster and same predictions**:

* `joint`: one rank for simultaneous coverage over the entire ordered sequence, without assuming modes or repeats within an owner are independent.
* `bonferroni[mode]`: separate ranks at alpha / number of modes, providing a union-bound comparator for the same simultaneous target.
* `separate[mode]`: ordinary marginal ranks at alpha; do **not** interpret their conjunction as the joint guarantee.

For the nine synthetic owners in the example, gentle and fast errors peak on different owners. At alpha=0.1, the joint cutoff is the ninth owner score, 9 standardized units (`[false,["1001"]]`). Both ordinary per-mode radii are finite. The two Bonferroni ranks are tenth out of nine and correctly stay HOLD; each becomes finite with 19 completely measured owners. Eight at alpha=0.1 is insufficient even for the joint score.

**Prospective contract.** Predeclare the exact fitted artifact hash, owner roster disjoint from training, chronological ordered modes (2–64), signed grid and scales, common ordered repeat identifiers per mode, and alpha in `plan.json`. The independent plan record is made after the model is frozen and before issuing any predictions. The calibration input references the SHA-256 of those exact plan bytes. Each owner needs the entire set of mode predictions independently recorded **before its first sweep**, not just each prediction before its own sweep. Repeats are joined by ID; actual times must ascend in registered order, and one mode must finish its registered repeat starts before the next begins. Late reporting of outcomes is allowed, late forecasting after an earlier sweep is not. All times share an externally qualified clock.

The owner receipt SHA-256 hashes domain bytes `clotho.iv-paired-mode-owner-predictions.v1` plus a NUL, then length-prefixed UTF-8 plan hash (lowercase hex) and owner ID. For each mode **in registered order** append its length-prefixed UTF-8 ID, signed 64-bit issue tick, unsigned 32-bit count of predicted knots, and binary64 bits of each current. Integers and floating bits are big-endian; each string byte length is unsigned 32-bit. The receipt does **not** hash measured responses into a purported pre-acquisition forecast.

A missing owner, mode, repeat, or knot, missing prior receipt, failed chronology, unqualified actual physical owner/mode/grid or unqualified sequence exchangeability blocks all three ranks; owners stay in the denominator. Duplicate or substituted identities, altered plan/center bytes and invalid schemas are rejected. A HOLD may report individual scores for complete qualified owners, but never a re-ranked complete-case cohort. The command does not resolve physical aliases, verify an external signature or infer exchangeability. Its target is marginal coverage on a fresh exchangeable whole device under the **same ordered measurement policy**. It does not guarantee coverage for every lot, a reversed sequence, decisions taken after observing currents, or voltages between measured knots. The example is synthetic, not a hardware result.
