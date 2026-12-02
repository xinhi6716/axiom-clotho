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

## Compiled OSDI 0.3 control

On Linux x86-64 with ngspice's OSDI available, point the harness at the
[OpenVAF-Reloaded f47d557 ABI 0.3 build](https://fides.fe.uni-lj.si/openvaf/download/openvaf-reloaded-osdi_0.3-31-gf47d557-linux_x64.tar.gz).
The harness checks the exact compiler executable hash before running it; its
version banner alone does not distinguish this build from original OpenVAF
23.5.0. The archive SHA-256 observed for the selected build is
`9bc343d52e00529ddba452b90358cdd14da14ec7437d75dec2dbd621eda54bc8`.
No binary is installed or downloaded by the harness.

```sh
python tools/run_compact_state_osdi.py --openvaf /path/to/openvaf --ngspice /path/to/ngspice
```

The synthetic source declares static feedback and dynamic storage as separate
Verilog-A contributions; combining them can hide the static stamp in a
translator that assigns a contribution containing `ddt` to the dynamic term.
Checks include compiler/library identity, the intentionally missing plugin
load, two DC points, six complex small-signal points and three adaptive
runs against analytic truth. With unit AC drive, the state transfer is
`H = 1/(1 + j 2*pi*f*tau)`, and the device admittance at bias `V0` is
`g0 + g1*V0*(1 + H)`. The three frequencies bracket the 159.15 Hz pole
by one decade in either direction. At the pole, the 1 V bias should give
2.5 - j0.5 mS, while 0 V should give 1 + j0 mS even though its state lags.
Real and imaginary components are both checked, not just magnitude, against
the [ngspice small-signal convention](https://ngspice.sourceforge.io/docs/ngspice-manual.pdf#page=40).
This validates this synthetic stamp and the declared toolchain, not Xyce,
another solver, or real RRAM physics.

The harness also compiles two independent mutant plugins. Removing static
feedback must preserve a successful simulator run but make the 1 V DC state
zero and current 1 mA. Removing dynamic storage must leave 1 V DC correct
but eliminate AC phase lag and produce 3 + j0 mS across all three frequencies.
A compiler error, missing output, or unrelated mismatch does not count as a
successful negative control. Each plugin is built and loaded in its own workdir.

## Matched-current inverse I–V path control

`python tools/check_inverse_iv_path.py --ngspice /path/to/ngspice` runs an
independent synthetic DC fixture with known intrinsic inverse sinh curve.
Voltage is sampled at the same three equally spaced **measured** currents.
The second voltage difference `V₁ − 2 V₂ + V₃` cancels a constant series
resistance and constant voltage offset. A quadratic path is a positive
detection control, with a known 6.25 mV contrast shift. The report also verifies
the terminal and intrinsic voltages individually, so equal wrong contrasts
are not a pass. A bound e on each voltage contributes at most 4e to each
contrast and 8e to a two-path contrast difference.

This is a fixture, not a way to infer an intrinsic parameter from a single
terminal sweep. Other nonlinear terms can cancel on three points, and an
unknown common nonlinear drop can remain in both curves. Unequal current
spacing, drift, current mismatch, or compliance invalidate this particular
contrast. The synthetic values are not bench settings.

For a separately qualified stationary-read comparison, the lightweight
`audit_matched_current_chord.py pair.csv --voltage-error-bound-v 0.0005`
accepts exactly three ordered rows in SI units, headed
`current_a_a,current_b_a,voltage_a_v,voltage_b_v`. Both current columns
must contain the same achieved currents as exact decimals. There is no
tolerance, nearest-point pairing, interpolation, or automatic sorting.
The current spacing may be unequal. The chord is the middle voltage
minus the linearly interpolated endpoint voltage. It cancels any affine
voltage term in current. Each chord has error bound 2e from three voltage
errors ≤e, so the two-path difference is bounded by ±4e. Rational values
are JSON strings. A difference whose interval excludes zero returns status 1;
zero in the interval returns 0 (not falsified), malformed or unpaired input
returns 2. This is only a necessary condition: common nonlinear drops,
drift, or state and measurement-plane changes are not ruled out.
External admission must establish the stationary branch, sense roles,
current support, and per-voltage error bound before using this contrast.

### Irregular-clock A–B–B–A stationary-read block

`python tools/audit_timed_path_block.py block.csv --voltage-error-bound-v 0.0001`
reads four observed rows headed `time_s,path,current_a,voltage_v`. Use
strictly increasing actual times on one clock and exactly matched measured
current on a single qualified stationary read state. The tool requires
ABBA or BAAB in original order and always reports A minus B. It interpolates
the two outer voltages at the mean of the inner timestamps, then subtracts
the mean of the inner voltages (with sign reversal for BAAB). This removes
common affine drift without reordering samples or requiring equal spacing.

The voltage contribution is 2e per block for pointwise error at most e.
An optional independently justified
`--drift-curvature-bound-v-per-s2 M` adds the interpolation error bound
M[(t₂−t₁)(t₄−t₂)+(t₃−t₁)(t₄−t₃)]/4; without it the interval assumes affine
drift. Rational values are JSON strings. Status 1 means the conditional
interval excludes zero; 0 means it does not; 2 means unavailable. Verify
upstream clock, actual current, compliance, settling and state invariance:
sequence reversal or an identical-path sham can expose carryover, but
agreement does not identify an intrinsic mechanism.
See [Swanson and Schlamminger's drift-removal study](https://arxiv.org/abs/1009.1894)
for regular-order filtering context.

When both orders were predeclared, the optional executable
`audit_reversed_path_blocks.py first.csv second.csv --voltage-error-bound-v e`
uses two blocks on the same actual clock and requires strictly ordered,
nonoverlapping acquisition, complementary orders, and the same achieved
current across blocks. An optional drift curvature bound applies to each
block separately. It reports the intersection of the canonical A-minus-B
intervals, and the interval of their difference. Status 1 means no common
constant contrast is compatible with the inputs and declared bounds, status
0 means the closed intervals intersect, and status 2 means an input is
unavailable/mismatched. It does not average incompatible blocks or replace a
missing one. Agreement does not prove stationarity or rule out bias shared
by both orders; the underlying prep, current, clock, settling and sense-plane
evidence must still be verified independently.
