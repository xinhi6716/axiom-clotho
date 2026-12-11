# A registered read ratio on a single fitted, rail-constrained I–V curve

`predict-iv-ridge-rail-window-ratio` answers: **among the already issued
Ridge curves that respect every registered current rail, what values can the
ratio of two mean signed currents actually take?** Neither the fit nor any
test current or extra coefficient enters the action.

```sh
clotho predict-iv-ridge-rail-window-ratio --artifact MODEL --query LIFT_QUERY \
  --lift LIFT --qualification CERT --plan PLAN --issue ISSUE --out ratio.json
```

Start with the native [row-free Ridge bridge](../examples/iv_ridge_curve_bridge/README.md).
Before issuing a prediction, add a `rail_window_ratio` object to the plan:

```json
{"registration_id":"design-r","clock_id":"bridge-clock","registered_tick":0,"windows":[[0,0],[2,2]],"rails_a":[[[-10,1],[10,1]],[[-10,1],[10,1]],[[-10,1],[10,1]],[[2,1],[5,2]]]}
```

The first inclusive index window is the numerator; the second is the
denominator. Each must stay in a single registered acquisition branch, and the
windows must not overlap. Closed rails in amperes cover **all** knots, even
unused ones. In the independent certificate, `rail_window_ratio` must contain
the identical object under `contract`, the evaluation `owner`, and
`independently_registered_on_bridge_clock: true`. The registration must be on
the same clock, no later than design freeze; use the same units and route. Its
independent attestation is external: a tick or digest alone does not establish
when the contract was created. Include the existing `hard_residual_box`
certificate tied to the exact model digest, ordered scales, and radius. Bind
the updated certificate in the plan and issue the curve with
`issue-iv-ridge-curve-plane`. Replacing any of the six inputs cannot alter an
existing issue; a conflicting registered contract is rejected even after a
new issue. No post-issue rail override or held-label field is accepted.

Conditional support is not a claim that a future sweep will meet the rails.
If their intersection is empty, there is no conditional interval. If a feasible
denominator mean touches or crosses zero, the command withholds the ratio
and returns the attaining whole-curve witness. Otherwise it returns the exact
closed ratio interval, endpoint witnesses (one gain, offset and current vector
each), and the diagnostic ratio obtained by combining means independently.
Inputs are reconstructed exactly; results use signed binary continued fractions.

**Synthetic native fit.** Four training owners balanced at features ±1,
targets ±4 A at every knot and ridge penalty 12 produce the same fitted center
`g` at all four knots for `1 ≤ g ≤ 2`. The independently qualified residual
box allows each knot to move by ±1/2 A. Before conditioning, the ratio of
knots 0 and 2 ranges from 1/3 to 3. Requiring the **unread fourth knot** to
lie in [2,5/2] A forces `g ≥ 3/2` and leaves exactly [1/2,2]. Its endpoint
curves [1,1,2,2] and [2,1,1,2] A both use `g=3/2`. Even after that rail is
imposed, independent division of marginal means would give [2/5,5/2]; no
single fitted calibration attains either outer endpoint.
Run `cargo test --locked -p clotho-cli --test iv_ridge_curve_bridge_workflow rail_ratio`
from `rust/` to rebuild this example. It is a reproducible synthetic example,
not a measured device result, unconditional coverage, or a SET/RESET ratio.
