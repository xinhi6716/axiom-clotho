# Command-only temporal descriptors for RRAM sweeps

The same pre-fabrication feature table can be given to pointwise tabular and
structured curve models without providing either model measured device history.
Run `python tools/rram_command_prefix.py schedule.json` with one complete
ordered episode, for example:

```json
{"schema":"rram-command-prefix-v1","events":[{"t":0,"v":-3},{"t":5,"v":2},{"t":8,"v":2},{"t":9,"v":-1}]}
```

Declare the time and voltage tick scales outside the file and use the same
meaning for every arm. Times are exact integer ticks, start at zero, and
increase strictly. Voltages are signed integer ticks. The previous command
is assumed held constant until the next command (zero-order hold); do not
use these integrals as measured waveform energy or apply them to ramp
programs without an independently justified representation.

Each emitted row uses the present command and prior commands only; it
includes change from the previous command, last nonzero step direction,
count of strict direction changes, the time since the first/latest direction
began (null until one exists), and signed/absolute voltage–time sums up to
but excluding the present instant. A flat command retains direction. A
reversal resets direction age. The event at t=8 above has signed sum
5×(−3)+3×2=−9; the first voltage is not inferred from the next event.
Integrals are exact integer decimal strings to avoid JSON consumer rounding.

The input contract explicitly excludes measured current, outcome-derived
state and future-reaching summaries. The results retain the exact input byte
hash and input positions, but do not certify schedule provenance or validate
event-to-measurement joins. Perform physical device/lot grouping separately;
do not use group IDs themselves as predictors without documenting availability.
Apply physical scales and any fitted transformations inside the training split.
These features are representations of a known command schedule, not proof of
device memory, causal effects, or predictive gains.
