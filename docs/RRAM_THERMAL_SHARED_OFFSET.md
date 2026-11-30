# Check RRAM chamber coverage under one calibration offset

Use `tools/preflight_rram_thermal_coverage.py` before treating an episode
as supported by chamber telemetry. The plan and trace CSVs take their
existing fields with `monitor_id` appended when monitor identity is
required:

- plan: `episode,start_s,end_s,min_c,max_c,monitor_id`
- trace: `episode,start_s,end_s,observed_min_c,observed_max_c,monitor_id`

A certified **fixed additive correction** is a narrower physical premise
than an independent error magnitude for each extrema reading. When the
same planned monitor and calibration setting were used throughout one
episode, select that model explicitly:

```sh
python tools/preflight_rram_thermal_coverage.py --plan plan.csv --monitor chamber.csv \
  --require-monitor-identity --shared-offset-range-c -0.1 0.1
```

True reported-window extrema equal the recorded extrema plus one unknown
constant correction in the closed range. The check does not require or
infer a common offset across episodes. It cannot authenticate calibration,
clock synchrony, stable sensor response, or device temperature; do not
use it for drifting bias or unconstrained random measurement error.
The independent `--sensor-error-bound-c` model remains separate.

A window constrains the correction to
`[planned_min - observed_min, planned_max - observed_max]`. The check
intersects these exact intervals and the physically feasible calibration
range. An empty intersection means no declared correction can keep all
observed windows in band, not that any particular window is proven to
fail. `episodes_with_joint_offset_conflict` counts episodes for which
each window separately still admits some physically possible correction.
For example, with a 20–24 °C band, recorded extrema of 19.9–22 °C
and 21–24.1 °C each admit a correction in [−0.1,+0.1] °C, but the
first needs at least +0.1 °C and the second at most −0.1 °C.

A proper feasible subset is uncertain; a fully supported correction
range is guaranteed in band for the observed windows. Missing time is
still missing, and blocks from other monitors cannot fill the gap.
If no offset can explain a physically possible reported minimum
anywhere in the episode, the input is rejected as inconsistent rather
than scored as an excursion. Boundary-crossing or overlapping extrema
windows are still rejected.

## Binding coverage to a frozen timebase

When monitor times may restart or originate from different clocks, add
`--require-monitor-timebase` alongside `--require-monitor-identity`.
Append `clock_id,clock_epoch` after `monitor_id` in both CSVs. The planned
episode and its admitted monitor intervals must name the same declared
clock and reset epoch. Only a comparably timed block can count toward
coverage or against the planned monitor. Blocks with valid but
nonmatching clock/epoch are counted in `incompatible_timebase_blocks`,
regardless of their numeric times; those numbers cannot establish
intersection. Unidentified or malformed clocks/epochs are metadata errors.
If external calibration translates different origins to one reference
clock, supply the already validated reference timebase for both files.
This check does not estimate alignment, prove that a single clock never
reset, or infer temperature during gaps. Existing inputs and outputs
are unchanged when this option is omitted.
