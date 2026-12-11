# Forecast with a measured drift set, not a handwritten rate

`predict-iv-repeat-drift-transfer` consumes the **actual** result of
`identify-iv-repeat-drift`, replays the raw calibration, then issues new
pointwise signed responses from four later standards. No held target response
is an input. A rate estimated on the wrong clock, path, epoch or scale cannot
substitute for a missing calibration.

From the repository root, with the Rust CLI on your path:

```sh
d=examples/iv-repeat-drift-transfer
clotho identify-iv-repeat-drift --input "$d/calibration.json" --out identified.json
clotho predict-iv-repeat-drift-transfer --calibration "$d/calibration.json" \
  --identified identified.json --input "$d/transfer.json" --out forecast.json
```

Both source files' exact byte SHA-256s are pinned in the transfer envelope.
This program reruns the full original identification and checks its canonical
output **byte for byte**, including witnesses and holds. Reformatting the
issued file or swapping the raw source is not equivalent. A checksum binds
bytes, not instrument identity or the time an experiment occurred.

**Acquisition contract.** The historic source has one unknown static intercept
per registered reference level. The later spatial family has its own static
response on nodes `-1,+1,-r,+r`. They share **one signed additive rate**, not
necessarily an intercept. The envelope requires independent qualification of
that common rate through the targets and of the separate static responses and
Cartesian read-error sets conditional on that rate. Do not set this flag when
the same standard's static value or a read error is shared across stages:
such a joint fit is a different problem. Source and fresh path, physical clock,
epoch and units must agree exactly; no scale conversion is implied. The fresh
read IDs must be unique and unused by the source. The four epoch-stamped
acquisition records are bound to the native forecast by reference, time, route
and units. All achieved ticks must be exact. Nominal or binned clocks are not
eligible. Each fresh target is strictly later than forecast issue. The
historical validity interval must cover every fresh event, issue and target;
each fresh event must postdate calibration issue. The preregistered transfer,
fresh plan and qualification must precede historical outcomes, not just the
four new reads. Direct rate overrides are rejected. The example uses **separate
synthetic standard blocks**, not a claim of physical transfer.

**Calculation.** Historical same-level differences bound one rate `b` without
assuming a spatial law for those old levels. At a new target `x,t`, let
`L_i(x)` be the four interpolation weights, `C = sum(L_i*y_i)` and
`D = t - sum(L_i*t_i)`. The exact response set is `C + D*b + [-R,R]`,
where `R` includes fresh hard read errors and the spatial fourth-derivative
remainder. The sign of `D` determines which historical rate endpoint attains
which fresh response endpoint. The JSON links each fresh witness to its
historical witness index; recover the corresponding old intercepts/errors
from the identified packet. The rate stays a signed arbitrary-precision
continued fraction, including denominators beyond i64. Multiple target rows
are **pointwise**, not a Cartesian joint set.

In the synthetic example the old signed reports constrain the rate to
**[2, 5/2] A/tick**. The four fresh acquisitions at ticks 31, 35, 36, 37
give the same spatial baseline 23 A at the center. At tick 41, `D=0` and
the response is **[23,23] A**. At tick 42, `D=1` and it is **[25,25.5] A**.
The second forecast would be unbounded without the independently transferable
rate set. Neither answer strictly exceeds a threshold equal to its lower
endpoint. A consistent but uninformative source (all rates) can still support
an exactly cancelled target. A contradictory or unqualified source blocks
**all** forecasts, even if a plotted trajectory would appear to cancel drift.

See [the calibration model](iv_repeat_drift.md) and
[the spatial/time transfer law](iv_spacetime_reference_band.md).
