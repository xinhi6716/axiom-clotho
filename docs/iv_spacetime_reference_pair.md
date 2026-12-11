# Two reference targets with one read-error vector and one drift slope

`predict-iv-spacetime-reference-pair --input QUERY.json --out NEW.json`
uses the [same acquisition contract as the point band](iv_spacetime_reference_band.md),
with two distinct ordered targets and schema `clotho.iv-spacetime-reference-pair.v1`.
It additionally requires a certified cubic spatial response
(`fourth_derivative_abs=[0,1]`). A nonzero bound is not enough to know
the joint laws of both interpolation remainders and triggers HOLD.

At known slope support, the result is the exact joint polygon (or point or
segment) of two attained responses. Four shared signed read-error scalars
and one shared slope determine both coordinates. The linear map sends their
32 endpoint combinations to a hull; a reported vertex supplies the common
slope and a single vector of four errors that achieves both values. Taking
independent scalar endpoints need not be feasible.

The contrast is target 2 minus target 1. Its threshold is the second
target's threshold minus the first's. Compare strictly; equality does not
permit a sign claim. If no finite common drift slope bound is available, an
individual response with nonzero sensitivity is unbounded. The paired
contrast can still be bounded if those sensitivities are **equal**. The
[example](../examples/iv-spacetime-reference-pair/gap.json) uses sensitivities
`[5,5]` ticks and exact zero noise. Both target responses are unbounded,
yet the observed difference of the standards fixes the target gap at +2 A.
It returns no finite polygon. Altering the second target clock by one tick
loses the contrast too. This is a conditional fixture forecast, not a device
measurement or an assertion that the delay leaves the DUT state unchanged.
