# A double-cold RRAM split by physical device and calibration epoch

Use this protocol when a model must predict both a new physical device and an
acquisition epoch whose calibration it could not use for fitting. Holding out a
single `(device_id, calibration_epoch)` pair is not enough: training on a
different device from the test epoch can leak epoch-specific behavior, even
though none of the exact pairs overlap. If the deployment deliberately permits
precharacterizing the test epoch, report that as a separate setting.

Start from an outcome-free roster with the columns
`row_id,device_id,calibration_epoch`. Use genuine physical-device and hardware
calibration-run IDs, not row numbers, session date guesses, or synthesized
pair keys. Choose the held IDs before inspecting outcomes.

```sh
python tools/plan_rram_crossed_holdout.py roster.csv \
  --held-device device-B --held-epoch epoch-2 > double-cold.json
```

The deterministic JSON manifest partitions all rows:

| Device held? | Epoch held? | Use |
| --- | --- | --- |
| No | No | Fit pool, including any subsequent inner validation and fitting calibration |
| Yes | Yes | Double-cold test |
| Yes | No | Excluded from this run |
| No | Yes | Excluded from this run |

Bind **both** arms to the same manifest, preserve both exclusion counts, and use
only fit-pool rows for training, tuning, or fitting any learned preprocessing.
The planner audits neither the provenance of declared IDs nor the rows a
model actually consumes. This design follows the distinction between warm,
one-axis-cold, and two-axis-cold predictive settings in
[Pahikkala et al.](https://doi.org/10.1093/bib/bbu010) and the principles of
[blocked cross-validation](https://doi.org/10.1111/ecog.02881).

Synthetic sanity check: the two calibration epochs add offsets of −1 and +1.
Under pair-only holdout, an epoch-lookup predictor learns +1 from the other
device; absolute errors are 0 for lookup and 1 for a fixed-zero reference.
Under double-cold holdout its fit-only fallback is −1, giving errors 2 and 1.
Changing the evaluation setting can therefore reverse the model ordering;
this example is not a result on measured silicon.
