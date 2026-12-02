# First-order compact-model interchange fixture

Check a state stamp and the exported time/current convention against an
analytic trajectory before interpreting disagreement as device physics. The
fixture model is synthetic:

`dx/dt = (V - x)/tau`, `I = V (g0 + g1 x)`.

Prepare at the 0 V DC operating point before the transient; compare a separate
1 V DC operating point to 1 V state and 2 mA. The transient drive has finite
linear edges; no event reset or zero-time step is needed. Positive current
enters the device's positive terminal; the drive-source branch is normally
opposite. Normalize voltages to the same reference and convert exported units
to SI before comparing.

```sh
python tools/check_compact_state_reference.py
python tools/check_compact_state_reference.py trace.csv --max-gap-s 5e-6
```

The first command lists time, voltage, state, current at the stimulus
breakpoints. The second compares normalized `time_s,drive_v,state_v,current_a`
CSV columns against analytic values at the reported times, not at nearest
breakpoints. Use the exact 0 and 3.03 ms endpoints. A trace that skips too long
a window, repeats timestamps, or contains nonfinite observations is invalid
(status 2); a valid trace exceeding an absolute tolerance is a mismatch
(status 1). Endpoint, monotonicity and gap admission use the exact decimal timestamps,
not rounded binary64 subtraction. If a simulator prints its actual adaptive
stop time one binary64 ULP from the declared endpoint, explicitly add
`--allow-binary64-endpoint-roundoff`; the signed endpoint difference is
reported. This does not accept a truncated or interpolated trace that misses
the endpoint, and it never relaxes the origin or gap limit. Model evaluation
and the reported largest output gap use binary64. The maximum output gap is not the solver's internal step. Repeat
a comparison under smaller internal steps and record simulator/compiler
versions separately. Passing this fixture validates only this equation,
initialization, and trace conventions; it is not validation of RRAM physics.

## Native ngspice control

With a separately installed ngspice, run `python tools/run_compact_state_ngspice.py`
(or supply `--ngspice /path/to/ngspice`). It runs a fixed synthetic RC with a
separate replicated voltage port, so the port current excludes state-capacitor
charging. It compares native adaptive samples at three internal maximum steps
without rewriting their timestamps. It starts from the default quiescent
operating point (no UIC) and does not request interpolated output. Run-directory
files are transient; output is a JSON comparison, not a physical measurement.
This is a native control, not a Verilog-A compiler, OSDI plugin, or Xyce test.
