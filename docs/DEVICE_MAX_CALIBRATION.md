# Whole-device split-conformal calibration

`tools/calibrate_device_max.py` calibrates one common absolute-residual radius
for simultaneously covering all planned slots of **one** new device. It uses
one maximum residual per complete calibration device, not one rank per CSV
row. Long sweeps therefore do not get more rank weight. Calibration and the
future device-level scores must be exchangeable for the chosen protocol;
the predictions must come from a model fitted independently of calibration
outcomes. The method does not assume exchangeability between slots of the
same device, guarantee coverage conditional on the tested device, or
simultaneously cover several new devices at the stated level. Device-level
exchangeability can fail within shared wafers, batches or calibration epochs.
A digest checks byte identity, not provenance, split integrity or date.

Create a UTF-8 frozen prediction CSV with exactly these columns:

```csv
device,slot,prediction
d1,s0,0
d2,s0,0
```

Record its SHA-256 before calibration outcome access. Supply each frozen
slot exactly once in a separate UTF-8 outcome CSV:

```csv
device,slot,status,value
d1,s0,observed,2
d2,s0,observed,6
```

```sh
python tools/calibrate_device_max.py plan.csv outcomes.csv \
  --roster-sha256 FROZEN_LOWERCASE_SHA256 --alpha 0.5
```

Each actual key must match a frozen key; order does not matter. Missing,
non-observed, extra, duplicate and nonfinite data are errors, not a reason
to remove a calibration device after seeing its outcomes. The example has
two device maxima, 2 and 6, and corrected one-based rank
`ceil((2+1)*(1-0.5))=2`, giving radius 6. At `--alpha 0.2` the corrected
rank is 3 and no finite radius is available. The JSON then has
`status: "NO_FINITE_RADIUS"` and `radius_exact: null`; do not use the largest
finite observed score in its place. Exact values are strings (e.g. `"3/10"`),
not rounded JSON floats. Output uses the outcome/prediction unit. Invalid input
exits 2 with a diagnostic and no radius.
