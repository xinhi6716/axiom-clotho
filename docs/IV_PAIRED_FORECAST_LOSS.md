# Which pre-issued semiconductor forecast is better when the target is only bounded?

Compare a candidate and a fixed baseline on the **same later scalar truth for each registered device**. Both arms can be points (absolute error) or central intervals at one shared nominal level (interval score). The forecasts, units, target operator, equal-group weighting and planned observation windows are fixed before seeing any truth. This does not train either arm or optimize a score on the test set.

**A counterexample to checking just the two possible truth endpoints.** At nominal coverage 50%, predict [0,1] (candidate) and [−1,3] (baseline). If the held truth is anywhere in [−1,3], either endpoint alone favors baseline: the candidate’s signed advantage (baseline loss minus candidate loss) is −1 or −5. At truth 0 the advantage is +3. The correct range is **[−5,+3]**, not [−5,−1]. With truth confined to [0,1] the same arms give exactly +3. The narrower interval has not automatically won.

## Arithmetic and unit of comparison

For a central interval [l,u] and fixed 0 < alpha < 1, its loss is width plus (2/alpha) times distance from the truth to the interval. This is the interval score for the two prespecified central quantiles, not a confidence interval for accuracy ([Gneiting & Raftery, Eq. 43](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)). Point mode uses ordinary absolute error and does not mix points and intervals. The two scores are **not** on interchangeable scales.

Take baseline loss minus candidate loss at **one common y**. This is continuous and affine between the two arms' endpoints. On a known closed truth box, test each box endpoint and every forecast endpoint inside. Without any usable truth, test the forecast endpoints alone: beyond the outer knots the two arms have identical slopes, so their difference is constant. Each reported minimum and maximum therefore has a finite witness even over the entire real line. In contrast, subtracting two marginal loss intervals allows different truths for the two arms; assigning the truth midpoint or dropping a missing device changes the question.

Each group contributes its average over **all its registered devices**; groups then get equal weight. The row bounds propagate exactly under a Cartesian product of the allowed truth sets; the lower/upper row witnesses jointly realize the corresponding full-roster extreme. If actual errors are coupled across devices, these bounds still enclose the score but may be conservative. No independence in the statistical sense, coverage guarantee, empirical win on missing devices, or population superiority is implied. An operator's physically justified hard band is not the same thing as a model's prediction interval.

## Freeze, score, and read

The [worked example](../examples/paired-forecast-loss/synthetic-plan.json) is deliberately synthetic. From the repo root, with a built native binary on PATH, the following illustrates the two stages:

```sh
E=examples/paired-forecast-loss
clotho freeze-iv-paired-forecast-loss --input "$E/synthetic-plan.json" --out frozen.json
# A registration service records the exact frozen bytes and an independent issue window.
# For the synthetic demo only, fill the two templates locally:
jq --arg h "$(sha256sum frozen.json | cut -d' ' -f1)" '.prediction_sha256=$h' "$E/synthetic-seal.template.json" > seal.json
jq --arg h "$(sha256sum "$E/synthetic-held.json" | cut -d' ' -f1)" '.held_sha256=$h' "$E/synthetic-receipt.template.json" > receipt.json
clotho score-iv-paired-forecast-loss --prediction frozen.json --seal seal.json \
  --input "$E/synthetic-held.json" --receipt receipt.json --out result.json
```

- Supply 1–64 unique physical device IDs and unique slot IDs. A physical device cannot be renamed as independent replicates; authentic identities and model provenance are external obligations. Registered groups, model names, exact rational point/interval forecasts, route, plane, scalar operator and unit are part of the issue bytes. Each row has one acquisition window in a common clock. Each row also freezes one shared feature-packet SHA-256 for both arms. The example hashes the ASCII text `synthetic-feature-d1`, `synthetic-feature-d2`, or `synthetic-feature-d3` without a newline. Whether both arms actually used only that packet must be independently qualified. This command scores a declared scalar; it does not extract the operator from raw I–V curves or recover unobserved waveform values.
- Both labels and unknown fields are rejected in the plan. A required label-free, independently witnessed issue SHA and clock must precede every registered acquisition window, with features already available. The later independent receipt binds exact held bytes; acquired ⊂ registered window, acquisition strictly before availability, availability strictly before final receipt. Equal issue/acquisition or availability/logging endpoints are not ordered. Receipt closure must follow **every** registered target window. Matching text, hashes, and the example templates alone do not establish trusted time, same-input provenance, physical truth bounds or independent attestors.
- Missing, unqualified or out-of-window observations **are not scored**. A final, authenticated-by-caller partial roster still gives an all-real mathematical completion bound for each such device, without using its supplied payload. Results distinguish registered, scored and unscored counts. A missing held packet/receipt is not a final partial roster: no comparison is reported. Identity, duplicated or unregistered row failures disable the comparison. Digest failures and malformed qualified inputs refuse output. Output is exclusive-create.
- Exact outputs use `[negative,[binary continued-fraction quotients]]`; e.g. `[true,["1","10"]]` is −3/2. Strict dominance requires the entire signed interval to be above or below zero; boundary ties, both signs and exact ties are distinguished. In the example, 2/3 rows are measured and the full-roster equal-group advantage is [−3/2,+5/2]. This is inconclusive. Neither the missing truth nor any candidate's overall superiority is inferred.
