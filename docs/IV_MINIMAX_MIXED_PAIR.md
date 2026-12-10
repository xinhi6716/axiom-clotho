# Which two prospective reads remove the most ambiguity when their errors share a source?

`clotho plan-iv-minimax-mixed-pair --input examples/iv-minimax-mixed-pair/synthetic-rank-reversal.json --out new-plan.json`

Two equal-cost read schedules can exchange first and second place solely because the same disturbance is seen with opposite signs. This planner computes the largest remaining difference in a preregistered signed target between **two worlds giving the same pair of reports**. It does not ingest future reports. It also scores the same actions after discarding the dependence but keeping exactly the same marginal error intervals.

## Experiment contract

The transfer for each probe is `L_i + r_i g + b`, with one feasible gain/offset pair per world. Two reports are

    y_i = L_i + r_i g + b + c_i eta + u_i.

The entire pair shares **one** unknown scalar `eta` in a registered closed band, with known signed (or zero) loading `c_i`. Each `u_i` may take any value in its own closed interval, independently across events and of eta and calibration. All combinations allowed by this product model must be justified; this is not a stochastic independence or correlation assumption. The *two alternative worlds* may use different eta values. A known nonzero common error or asymmetric all-negative local band is valid. Unknown changing loadings, drift between events, disturbed state, uncertain target/probe coefficients, or a law inferred from future reads are outside the model.

For the complete calibration and schedule contract see [the independent two-read planner](IV_MINIMAX_READ_PAIR.md). This version reuses its positive-gain calibration feasibility polygon, distinct IDs and protected target voltages, strictly prospective eligibility, historical data gate, equal positive total costs, point-reference/latent signals, and fixed linear target. Source, route and target qualifications remain mandatory. Schedules are fixed before either report arrives; the second action cannot adapt to the first. Unavailable and late choices stay in the denominator with null scores. Neither a claimed route qualification nor a timing field proves two actual readings occurred.

The query uses `clotho.iv-minimax-mixed-pair-query.v1`: use `shared_loading_law_qualified` in place of the independent-pair error declaration; add `common_error` at top level and `common_loading` to **every** probe. A probe's `error` is its **local** hard band, not the marginal total band. Fractions are signed numerator / positive denominator integer pairs. Malformed or contradictory declarations are not filled from defaults. There is no per-run hardware or network access.

## What the solver certifies

Let D = P − P denote all point differences of the common feasible calibration polygon P. For a candidate difference (Δg, Δb), define dᵢ = rᵢΔg + Δb, C = width(common_error), wᵢ = width(local error). The marginal comparator clips D by both strips |dᵢ| ≤ |cᵢ|C + wᵢ. Their widths are exactly those of the signed total marginal bands `c_i*common_error + local_error_i`; their centers do not affect ambiguity.

For the true shared law add the closed strip

    |c₂ d₁ − c₁ d₂| ≤ |c₂| w₁ + |c₁| w₂.

Proof: a common delta z = eta_hi − eta_lo has to satisfy −C ≤ z ≤ C and |dᵢ + cᵢ z| ≤ wᵢ. These are three intervals on a line. The marginal strips say each nonzero-loading interval overlaps [−C,C]; the extra strip says the two probe intervals intersect. Pairwise intersection is sufficient for a common intersection. When a loading vanishes, the corresponding scalar constraint reduces to |dᵢ| ≤ wᵢ. Width zero and boundary equality are allowed. Optimize the linear target over the resulting difference polygon (or segment/point), then reconstruct the two original gain-offset points, a common draw for each world and signed local errors from their **original bands**. These reconstruct the same two reports and attain the reported width. No gridding or floating-point tolerance is used.

`certificate.best_ids` ranks the true shared law; `marginal_best_ids` ranks the independent comparator, never a substitute for the true ranking. The pair fields are `worst_case.width_cf` and `independent_marginal_width_cf`. Single-read controls and the no-read certificate use the same target/prior; no-read has no noise samples. Each mixed witness returns both worlds' `common_error_cf`, `local_errors_cf`, `errors_cf` (total), gain, offset, target knots and summary; `same_report_cf` is ordered first/second. Exact output uses signed binary continued fractions. Ties are retained; no-read is recommended when no eligible pair strictly improves its width.

## Synthetic rank reversal

In the supplied example, g ∈ [1,2], b ∈ [−1,1], eta ∈ [−1/5,1/5] and local errors are zero. The target difference is exactly g. A uses r=(2,−2), c=(1,−1); B uses r=(1,−1), c=(1,1).

| Schedule | Independent marginals | One common draw |
|:--|--:|--:|
| A | 1/5 | 1/5 |
| B | 2/5 | 0 |

For A, subtracting the reports leaves 4g + 2eta: the shared disturbance remains. For B, subtraction is 2g and the common disturbance cancels exactly. Adding independent local errors in [−1/20,1/20] to each B probe gives true width 1/10 versus marginal 1/2. These figures describe a deterministic synthetic identification problem, **not** a new measured RRAM result or an experimentally verified noise law.
