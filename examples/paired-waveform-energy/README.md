# Channel averages do not identify waveform energy

Run `python examples/paired-waveform-energy/run.py`. Two invented,
perfectly synchronized, equal-duration bins have voltage (1,3).
Current is (1,3) in one world and (3,1) in the other. Both have the
same marginal sample multisets and both have voltage and current
means 2. Product-of-means times duration gives 8 for each, but the
paired energies are 10 and 6. A separately fixed paired reference of
7 therefore gives opposite contrast signs, +3 and −1. The discrepancy
is duration times within-window voltage-current covariance, not clock
skew, nor different averaging windows.

[Tektronix's instantaneous power measurement guidance](https://www.tek.com/en/support/faqs/can-i-look-at-and-measure-instantaneous-power-waveform)
describes multiplying voltage and current waveforms. This idealized
example uses piecewise-constant signals, unit-duration bins and no
instrument error. It does not imply that real exported waveform bins
have those semantics or resolve within-bin transients.

For an energy comparison, require validated node and current direction,
a shared timing grid with qualified channel bandwidth and alignment,
and signed samplewise products before integration; or independently
qualify a true-power measurement over the specified window. If only
separate window means or channel marginals survive, hold the energy
ranking unless the lost joint term is independently bounded tightly
enough. Keep invalid or clipped paired samples explicit.

## Exact bounds when only bin correspondence is lost

If both channels retain **all** values from the same known window of
equal-duration piecewise-constant bins, and every permutation is allowed,
sorting both channels in the same order gives the largest signed energy.
Reversing one sorted channel gives the smallest. Exchanging two current
values changes the paired product sum by the product of the corresponding
voltage and current differences, so removing inversions moves toward the
maximum. Both bounds are attained, including with negative values or ties.
Multiply by the known positive common bin duration. Not every interior
value need be attainable.

```sh
python examples/paired-waveform-energy/run.py \
  --voltage=1,3 --current=1,3 --bin-duration 1 --reference-energy 7
```

The signed energy lies between 6 and 10; the contrast to a fixed energy of
7 lies between −1 and 3, so neither strict ranking is identified. A fixed
reference of 11 instead certifies a strictly smaller energy under every
pairing. A reference at a bound only permits a weak ordering unless the
interval collapses to that reference. Pass comma-separated channel values, using `=` if the first value is
negative (for example, `--voltage=-1/3,2`). Output is exact rational text.
Do not apply this result to sums or means alone, missing/clipped bins,
unequal durations, windows of unknown provenance, or averaged values
that can conceal within-bin covariance.

## Correspondence lost within independently known blocks

When both complete channels retain a trusted common block label for each
bin, only pair values **within** that block. Sum the exact minimum and
maximum from each block, using its own bin duration. The endpoints remain
attainable because within-block pairings can be chosen independently.
Different block durations are allowed; within each block the bin duration
must still be positive and uniform.

For example, two blocks may contain voltage/current multisets `(1,2)` /
`(1,2)` and `(4,5)` / `(4,5)`. At unit duration the block-aware interval
is [44,46], but discarding labels creates [26,46]. A fixed reference of
40 is therefore strictly below every supported block-respecting energy,
even though the fully unpaired interval cannot establish that ranking.

```json
[
  {"id":"early","voltage":[1,2],"current":[1,2],"bin_duration":1},
  {"id":"late","voltage":[4,5],"current":[4,5],"bin_duration":1}
]
```

Save that manifest and pass `--frozen-blocks-json blocks.json --reference-energy 40`.
The display contains each block's exact signed endpoints and bin count,
plus combined endpoints and the optional ranking. Separate channel export
boundaries alone do not verify a common label: do not use these bounds if
either channel lost block membership, the windows can overlap, or values
are missing or clipped. Block memberships and timing are supplied by the
measurement record, not inferred from waveform similarity.
