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

## Check the rows the two arms report after execution

Log exact row IDs at each model boundary. For each named arm, write a JSON
object with five arrays: `fit`, `tune`, `preprocess_fit`, `calibrate`, and
`predict`. Use an empty array only for a stage that consumes no rows. Here
calibration means fitted model calibration, not permission to query the
held hardware epoch. Log unique row IDs even if a stage iterates over data
for multiple passes.

```sh
python tools/audit_rram_crossed_consumption.py roster.csv logged-arms.json \
  --held-device device-B --held-epoch epoch-2
```

The audit independently regenerates the plan from the original roster and
held IDs. It rejects fitting-side use of either cross-edge, missing or extra
held predictions, and different training row sets across arms. It returns 0
for agreement, 1 for a reported mismatch, and 2 for invalid input. Generate
the log at actual data boundaries: self-reported IDs cannot prove what code
consumed, and this gate does not certify feature availability.
