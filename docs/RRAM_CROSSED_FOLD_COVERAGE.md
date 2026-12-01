# Check row coverage across crossed holdout folds

Holding out every device somewhere and every calibration epoch somewhere does
not mean each measured **row** was ever tested. For example, a 2 × 2 roster
with devices `device-A` and `device-B` and epochs `epoch-1` and `epoch-2`
leaves both off-diagonal cells untested if the schedule is:

```json
{
  "fold-A": {"held_devices": ["device-A"], "held_epochs": ["epoch-1"]},
  "fold-B": {"held_devices": ["device-B"], "held_epochs": ["epoch-2"]}
}
```

Before fitting, pass your outcome-free roster and the frozen schedule:

```sh
python tools/audit_rram_crossed_fold_coverage.py roster.csv folds.json
```

The report gives counts for each fold partition, the unique number of tested
rows, untested and repeated row IDs, and the exact named test folds for every
roster row. Total appearances count a row once for each fold testing it;
that denominator can equal roster size while some rows are missing and others
appear twice. Use `--require-exactly-once` for a protocol that requires a
complete, nonoverlapping test partition (exit 1 otherwise, still emitting the
report); intentional repeated holdouts can use the default diagnostic instead.
Invalid folds exit 2, including those whose fit pool or test set is empty.

This checks intended roster coverage only. It does not assert that a fit
ran, that the records were acquired as declared, or that fold-level scores
are independent. To compare actual model row logs within a fold, use the
[per-fold plan and consumption check](RRAM_CROSSED_HOLDOUT.md).
