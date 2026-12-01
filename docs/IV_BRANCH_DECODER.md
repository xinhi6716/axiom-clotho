# Fixed one-mode I–V branch decoder diagnostic

Run `python tools/audit_iv_branch_decoder.py manifest.json` on a synthetic
or authorized local complete-case design. This tool measures how much squared
error a **fixed** decoder cannot eliminate, even with the best coefficient
for each device. It does not fit a coefficient predictor. Never feed the
evaluation-device coefficients or outcomes from this diagnostic into a model.

Set `schema` to `"iv-branch-decoder-v1"`. Specify `branches` as a list of
objects with `branch` (unique label), `voltage` (strictly monotonic ordered
grid), `mode` (one pre-frozen, nonzero decoder vector on that grid), and
`diagnostic_positions` (nonempty unique zero-based indices). Supply `train`
and `evaluate` arrays of devices with a unique `device` label and a `branches`
object keyed by all declared labels. Each device's branch is an object with
exactly `voltage` and `current` arrays. Voltage, current and mode values must
be signed decimal strings (up to 12 integral and 12 fractional digits; no
exponent). Exact voltage equality, branch identity and sequence are required
even on descending branches. No interpolation or post-outcome masking.
Incomplete paths are rejected, not silently imputed or removed.

The decoder is the affine line `train_mean + gain * fixed_mode` per branch.
The center is the mean of the training devices only. The least-squares gain
uses that role's actual outcomes, including evaluation outcomes when computing
the diagnostic, to determine the squared projection floor. The result gives
exact rational branch MSE, separately by role, and the MSE restricted to the
declared diagnostic positions **under that same full-branch projection**. The
latter is not a window-specific minimum or a lower bound for MAE, switching
error or performance of a differently configured decoder. There is no learned
mode, inference, automatic rank selection or tested physical interpretation.
Distinct device labels are validated literally; real device/recipe identity,
authorization and pre-outcome freeze of mode and window remain the caller's
responsibility. Return values contain aggregated errors and branch labels but
no device IDs, currents, coefficients or grids.
