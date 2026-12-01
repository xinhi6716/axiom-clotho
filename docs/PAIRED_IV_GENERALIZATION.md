# Paired evaluation of I–V curve generalization

Use a distinct physical device, rather than a voltage row or cycle, as the unit
of holdout. An evaluation within familiar recipes and an evaluation on unseen
recipes answer separate questions. In the latter, remove the entire held recipe
from fitting, feature normalizers, model/hyperparameter selection and calibration;
fit all of those operations inside the outer training split. Freeze the recipe
definition (including dimensions, units and categorical treatment) before outcomes
are read. A cycle or export alias of a held device must not appear in training
under another recipe or device label. The [device-role preflight](DEVICE_ROLE_PREFLIGHT.md)
validates declarations, not actual lineage; use an independent device roster.

## Equal information and a common prediction task

Freeze one ordered attempted query roster for all arms. Each query specifies a
requested stimulus point, and is not itself another independent observation.
For a pre-fabrication task, the commanded protocol and sweep direction may be
shared inputs if known at that time. The held switching event, measured current
or a direction reconstructed using the held response must not be supplied to
any arm. A post-read task that allows a measured prefix is a separate benchmark:
give all arms the identical prefix, reveal no future components, and score the
same remaining queries. If one model gets privileged measurements, label that
comparison separately from the equal-input benchmark.

A pointwise external tabular regressor should receive the same available recipe
and protocol variables as the structured model. Fix its release, checkpoint,
seed/configuration, preprocessing and categorical semantics before outcomes;
if operating with local weights, check the specific asset terms. A curve model
may exploit the representation, but may not train on additional labeled devices
in an equal-budget comparison. Report independent training-device counts,
training rows and any per-curve resampling policy; equal row count alone does not
guarantee equal label budgets. Clotho's scoring tools do not fit or bundle an
external model or checkpoint.

## Estimand, missingness and reproducible arithmetic

Choose the current unit and any transform/scale from training only. Compare
errors on identical supported queries, identified without measured outcomes.
Retain a separate table for out-of-support queries, failed devices and predictions
produced by extrapolation. If models can abstain differently, report paired
accuracy on common coverage alongside each model's coverage against the original
attempted denominator. Never silently score an intersection as full coverage.
The [voltage-support audit](HELD_VOLTAGE_SUPPORT.md) checks donor brackets, and
[saved comparison](SAVED_PREDICTION_COMPARISON.md) pairs byte-identical query
rosters with complete declared outcomes; neither establishes physical identity.
Do not force an incomplete roster through a full-coverage scorer.

For one vote per recipe, first average the paired absolute-error contrast
(candidate minus baseline) over each complete device's prespecified scored
queries, then average devices within recipes, then average recipe means. Report
device-balanced and recipe-balanced values separately; they need not have the
same sign. Here a negative value favors the candidate. This synthetic arithmetic
is directly runnable with the standard-library doctester:

    >>> from fractions import Fraction
    >>> from statistics import mean
    >>> delta = {"recipe-a": [[-2, -2, -2], [-2, -2]], "recipe-b": [[3]]}
    >>> point = mean([x for devices in delta.values() for dev in devices for x in dev])
    >>> per_device = {r: [mean(map(Fraction, d)) for d in ds] for r, ds in delta.items()}
    >>> device = mean([x for v in per_device.values() for x in v])
    >>> recipe = mean([mean(v) for v in per_device.values()])
    >>> (point < 0, device, recipe)
    (True, Fraction(-1, 3), Fraction(1, 2))

Resample or enumerate the independently assigned units, never individual
voltage rows, for paired uncertainty. If holding entire recipes or lots out,
use the independently observed held recipes or lots for inference about that
population, and show individual contrasts if there are too few for informative
intervals. Predeclare a practically relevant error margin and count both
successes and failures against it. Report SET/RESET voltage errors only under a
common event definition, with missing-event counts; do not substitute them for
the whole-curve endpoint.
