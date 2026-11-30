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
The independent `--sensor-error-bound-c` model remains separate. Its
true extrema must be ordered and no colder than −273.15 °C. The lower
extreme of each recorded-error interval is clipped to this physical
floor; an interval for the true minimum wholly below that floor is
invalid. If the planned band starts at absolute zero, an apparent
excursion supported only by impossible temperatures does not make
the episode uncertain. This test concerns chamber-monitor metadata,
not specimen temperature.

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

## Check one correction across complete or incomplete episodes

When calibration evidence justifies an unchanged additive correction across
episodes, add `--diagnose-cross-episode-offset` with
`--shared-offset-range-c MIN MAX --require-monitor-identity --require-monitor-timebase`.
The extra diagnostic intersects observed band constraints for each exact
planned monitor, clock and epoch; changing any one starts a separate group.
The shared physical correction domain is restricted by all observed minima
before checking compatibility. Two individually possible episodes taking the
same nominal band [20,24] can require corrections [1,2] and [−2,−1],
respectively, and thus contradict the shared model. The diagnostic counts
this as `cross_episode_offset_conflict` when each episode is independently
possible within the same physical correction domain. An already-incompatible
episode contributes `incompatible_observed_band` instead.

Observed conflicts are reported even if part of the plan is unobserved.
Otherwise a gap means `incomplete_observation` (or `no_observed_blocks` if
nothing eligible was recorded); compatible and complete groups are counted as
`possible_not_certified` unless every physically possible correction stays
in band. Existing episode counts and exit status remain unchanged; no monitor
identifiers are returned. Matching metadata alone cannot establish calibration
stability, specimen temperature, or tolerance to unobserved excursions.
