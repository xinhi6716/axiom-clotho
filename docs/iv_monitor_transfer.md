# From attained physical standards to a whole-curve monitor transfer

Use `qualify-iv-monitor-transfer` when a predictor returns bands **in raw monitor units**, but the next signed curve must be expressed on a physical current or voltage axis. The standards must be actual, independent references on the **same fixed monitor, range, and plane**. A model-generated “standard”, the unknown target curve, and a programmed but unattained stimulus are not substitutes.

```sh
cargo build --manifest-path rust/Cargo.toml --locked --bin clotho
rust/target/debug/clotho qualify-iv-monitor-transfer \
  --input examples/monitor-transfer/query.json --out issued.json
```

The command reads a bounded regular JSON file, writes a new file, and does not access a sensor, train a model, or read target labels.

## A result you can check by hand

The example contains two independent standards whose certified amplitudes are both exactly 1 A and whose reports both equal 1 A. The gain prior is [1/2, 2]; the zero prior is [−2, 2] A. The standards imply **b=1−g**, not “g=1”. Without the hardware prior, literally every positive gain fits. Yet a prospective raw reading of 1 A inverts to exactly 1 A. Two more raw forecasts, 0 A and 2 A, give physical intervals [−1, 1/2] A and [3/2, 3] A. Their sum is **exactly 2 A** under one calibration; separately adding their bands only gives [1/2, 7/2] A. Neither fact certifies the raw predictor's forecast accuracy.

The rank control also works the other way. Give each standard an amplitude range [0, 2] and exact reports of 0 and 2. Every feasible world has two distinct actual loads (rank two), but any gain ≥1 can fit before imposing the prior. In contrast, separated signed amplitude ranges [−2, −1] and [1, 3] with reports 0 and 6 bound gain to [6/5, 3] even if the zero is unknown and unbounded. Distinct, bounded, and identified are different outcomes.

## Input

Every numeric physical value is an exact two-integer `[numerator,positive_denominator]`; a band is an ordered pair of such values. Numbers must fit signed 64-bit integers on input. All internal geometry and output values are arbitrary-width rationals.

* `monitor_id`, `plane_id`, `prior_id`, `case_id` identify the frozen contract. `signal_unit` is A or V and applies to both axes, zero and reading error. Gain is dimensionless. No implicit conversion or extrapolation.
* `gain_prior` (strictly positive), `zero_prior` and `qualified_raw_domain` are external, closed hard ranges. The domain is for **reported raw values**, not an assumed bound on the true amplitude. If any standard report or part of a forecast falls outside, the whole curve is withheld; no clipping into qualification.
* `prior_frozen_tick` registers the priors, validity and raw-domain limits, and the **standard amplitude and error certificates before acquisition**. `valid_from_tick` and `valid_through_tick` are inclusive. `independent_reference_standards` and `same_fixed_affine_transfer` must be true. This attests to a deterministic joint hard-box model: independently admissible amplitudes/errors across references, independent forecast/error boxes across knots, and the same gain and zero throughout. It does not mean stochastic independence. Repeated readings on one uncertain physical load, shared certificate error, drift, clipping or autoranging require a different contract.
* `standards`: 1..32 uniquely named references. `amplitude` is the certified **attained** physical interval; `reported` is the observed raw value; `error` is its signed monitor-reading error band. The chronology is `prior_frozen_tick < event_tick <= received_tick <= issue_tick`, and the event must be inside validity.
* `knots`: 1..256 unique registered forecast IDs, disjoint from standard IDs. `raw_forecast` is available at `available_tick <= issue_tick`, **not** a future observed report. `error` is a prequalified raw reading-error band at that knot; `target_tick > issue_tick` must be inside validity. No observed target, interpolation rule or unlabeled extra field is accepted. IDs may encode ordered branch, sweep or voltage; repeated signed voltages on different branches need distinct IDs.
* Optional `functional_weights` are preregistered signed rational weights, one per input knot. The result is exactly the specified weighted sum of the physical knots. Integration, averaging or a signed loop contrast requires the caller to specify the correct weights/signs and account for their units. Without weights, only knot and calibration results are issued.

## What the certificate proves

For each standard the model is Rᵢ = g·aᵢ + b + eᵢ. Let Aᵢ be its amplitude band, Eᵢ its error band and Mᵢ=[Rᵢ−Eᵢ.high, Rᵢ−Eᵢ.low]. Positive gain makes the standard exactly equivalent to two halfplanes:
`g Aᵢ.low + b <= Mᵢ.high` and `g Aᵢ.high + b >= Mᵢ.low`. Intersect them with the registered prior box. `vertices` lists the exact convex-hull vertices; singleton and line supports are valid. At each vertex the certificate reconstructs all physical amplitudes and errors in the input `standard_ids` order. Their model equations can be checked directly.

* `gain_cf`, `zero_cf` are sharp marginals, **not** a replacement joint box. `polygon_dimension` describes the joint region. `nominal_supported` checks (g=1,b=0) against the prior and every standard; `nominal_unqualified_cf` always reports what that nominal conversion **would** say, even when rejected.
* `standards_only_gain` removes both hardware bounds and eliminates b by requiring every lower-zero line to lie below every upper-zero line at the same g. A zero lower endpoint is open; any positive lower bound and finite upper bound are included. Null upper means unbounded. This diagnostic is not permission to leave the qualified operating range.
* `rank_one_witness` exists if, and only if, all standards can share **one achieved amplitude under the same qualified transfer**. It gives gain, zero, common amplitude, and each compatible error. If it is absent on an issued result, distinct amplitudes are necessary; this is not a claim of low uncertainty or point identification. If it exists, other worlds may still have distinct inputs.
* `knots[].corrected_cf` gives the sharp conditional physical support x=(raw−b−error)/g. Each endpoint cites a feasible polygon vertex and its raw/error realization. Independent knot endpoints do **not** assert a jointly attainable curve. `functional.corrected_cf` optimizes the requested sum with one and the same vertex for all knots; its endpoints return a simultaneous realization. `functional.separate_knots_cf` is the looser separate-knot control. Pointwise/weighted extrema occur at vertices: (K−Wb)/g on any segment is a positive gain-weighted average of its endpoint values. A weighted sum does not yield a simultaneous confidence band.
* `incompatible_standards_and_prior` issues no curve. `incompatibility_origin` distinguishes an empty standard-only family from an intersection failing only after applying the hardware prior. Neither identifies which input or physical assumption is at fault. An unqualified, late, missing, or out-of-domain packet yields `hold_*` with no forecast; malformed qualified inputs and unknown fields fail without creating output.

Every `*_cf` scalar is encoded losslessly as `[negative_flag, [binary_partial_quotient_strings...]]`. Interpret the list as a simple continued fraction with unsigned base-2 coefficients, then apply the sign. Direction, coverage, accuracy, or validity on a different instrument/plane cannot be inferred from a nonempty polygon.
