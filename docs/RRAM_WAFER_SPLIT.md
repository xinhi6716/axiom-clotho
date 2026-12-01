# Check held wafers in a declared RRAM split

Two different chip labels can still come from one wafer. When each chip has
an independently recorded parent wafer, add an explicit wafer gate:

```sh
python tools/preflight_rram_group_split.py --fit-roster fit.csv \
  --calibration-roster calibration.csv --evaluation-roster held.csv \
  --disjoint-at chip --require-disjoint-wafers wafer_genealogy.csv
```

The genealogy CSV contains exactly `chip,lot,wafer`, one known row for every
chip in the supplied rosters and no extra mappings. Wafer labels are local to
the declared lot: `w1` from two independently identified lots is not the same
wafer. Lot IDs must be globally scoped within this analysis. Input files must
be distinct; changing filenames cannot prove independent pooled records.

The aggregate receipt counts distinct wafers per role, all pairwise shared
wafer counts, and the number of right-hand rows affected by each shared
wafer pair. No genealogy IDs are returned. Gate exit 0 also requires the
existing grouping and selected condition gates to pass. Exit 1 indicates
declared overlap or a failed regular gate; exit 2 indicates invalid receipts.
The calibration role is optional; if supplied, all three pairs are tested.

Use the existing `--require-disjoint-lots` instead if the intended claim needs
entirely held fabrication lots; the two parent-roster choices cannot be mixed.
A qualifying wafer split can use different wafers from the same lot and
cannot establish cross-lot transfer. Reported labels are assertions, not
verified genealogy or evidence of performance. No outcomes are read.
