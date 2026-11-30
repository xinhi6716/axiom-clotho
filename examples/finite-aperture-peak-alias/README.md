# A finite read aperture is not a point sample

Run `python examples/finite-aperture-peak-alias/run.py` from the checkout.
Three invented waveforms are constant inside each of four equal time bins.
An ideal full-width rectangular read reports mean 1 in all three, but the
peaks are 1, 4 and 2. Splitting the read into two half apertures separates
the constant waveform from the other two; the sharp and broad waveforms
still agree at that resolution and disagree on whether the signal exceeds
2. Identical timestamp, gain and full-aperture mean are not enough.

[Keysight's aperture documentation](https://helpfiles.keysight.com/Standalone_BenchVueSoftware_PW_HelpFiles/PWDMMApp/Content/GUI/Instrument%20Settings/Measurement/Aperture%20Time%20and%20Resolution.htm)
describes the distinction between a configured integration interval and
a sample timestamp. The rectangular kernel is an example assumption,
not a claim that an instrument or an existing dataset implements it.

Record aperture and range configuration, and validate the effective
kernel and bandwidth on an independently recorded reference waveform.
With a fixed prediction and the acquisition kernel known, compare a
forward-filtered prediction against the measured read. An alternate,
independently validated shorter aperture or reference digitizer can
test whether an agreement survives better temporal resolution. Do not
treat shorter-aperture agreement as proof of a peak unless the reference
can resolve it. If the available measurements cannot separate candidate
traces, report only aperture-level agreement and hold the peak or
threshold-exceedance claim.

## Exact per-bin envelope from overlapping aperture evidence

Use this only for an explicit idealized nonnegative, piecewise-constant grid
with a justified common amplitude cap. A captured mean over (m) same-duration
bins must be converted to an interval for the sum by multiplying by (m).
All aperture indices are zero-based and half-open. Overlap is constrained
jointly: an amplitude assignment must satisfy every independently qualified
aperture, not one aperture in isolation.

For example, write `{"bin_count":3,"amplitude_cap":4,"aperture_sums":[[0,2,3,3],
[1,3,1,1]]}` (without a line break inside a number) to `apertures.json`, then run:

```sh
python examples/finite-aperture-peak-alias/run.py --grid-aperture-json apertures.json
```

The feasible amplitudes are `[2,3]`, `[0,1]`, and `[0,1]`. The highest possible
grid peak is 3; looking only at the overall cap would allow 4. Arguments
are JSON integers or exact rational strings like `"3/2"` for amplitudes
and sums. Bin indices and count must be integers. A contradiction produces
an error rather than a narrowed interval.

For prefix sums (P_i), each aperture bound supplies two constraints on
(P_j-P_i). All-pairs shortest paths determine both extremes of each bin;
the observed per-bin endpoints can require different feasible waveforms.
The default maximum of the upper endpoints is a sharp upper bound on the
grid peak. These individual coordinate bounds alone do not identify the
smallest jointly feasible peak or a true analogue peak inside a bin, and
are not appropriate if aperture
weights, their alignment, bandwidth, or the piecewise-constant hypothesis
are unsupported.

## Smallest jointly feasible grid peak

With the same JSON, add `--minimize-grid-peak` for up to 32 bins. This does
not take the maximum of individual lower bounds, which may come from
different waveforms. For two bins with known sum 3 and qualified cap 3,
the per-bin interval is [0,3] in each case. The smallest jointly feasible
peak is 3/2, attained at [3/2,3/2]; the largest possible peak remains 3.

To find the lower endpoint, replace the cap by a shared prospective cap
(h). Each directed cycle of the prefix graph contributes a constraint
(w+k h \geq 0) where (k) counts the cap edges. Collapse stretches of fixed
edges to their shortest paths. In this reduced graph the tightest
constraint is the negative of its minimum cycle mean. An attaining prefix
potential then yields the reported exact witness. A lower bound for this
idealized grid is not evidence that a continuous or misaligned trace has
the same peak.
