# Empirical whole-device coverage with incomplete labels

Use a separate held-out test roster after freezing predictions, slots and a
finite radius. For a whole-device radius from the calibration split, see
[whole-device calibration](DEVICE_MAX_CALIBRATION.md). This audit measures a
fixed finite test set, not future-device coverage or a confidence interval.
Freeze the exact file bytes and retain the SHA-256 before obtaining test
outcomes. The digest checks the bytes, not the chronology or split.

`test.csv`:

```csv
device,slot,prediction
A,one,0
A,two,0
B,one,0
C,one,0
```

`supports.csv`:

```csv
device,slot,lower,upper
A,one,-1,1
A,two,0,0
B,one,2,
```

```sh
python tools/audit_device_coverage_bounds.py test.csv supports.csv \
  --roster-sha256 FROZEN_LOWERCASE_SHA256 --radius 1
```

Each nonblank support endpoint is a finite decimal. Ends are inclusive.
Encode a point measurement with equal endpoints; a blank endpoint means
unbounded on that side. Omit a support row or leave both endpoints blank
when nothing is known about that target. A duplicate, unknown key or
reversed interval is an error. Outcome supports must describe the true
target in the same unit as the predictions, not the band being evaluated.

A device is guaranteed covered if every planned slot's support is contained
in its prediction band. One disjoint slot makes the device a guaranteed
miss, even when other slots are missing. Otherwise coverage is unresolved.
The example retains all three devices: A is covered, B missed, C unresolved,
giving exactly [1/3, 2/3]. Equal weight is given to each planned device.
The endpoints are attainable when every combination of values inside the
per-slot supports is admitted. Additional physical or joint constraints may
narrow the interval. No statistical independence of measured slots is
required to assert the bounds. A calibration result with no finite radius is
not accepted by this finite-radius audit.
