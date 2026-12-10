# Forecast a signed difference between two future finite acquisitions

Run `clotho issue-iv-discrete-peano-contrast --input QUERY.json --out NEW.json`
with the fields of `issue-iv-discrete-peano` and request schema
`clotho.iv-discrete-peano-contrast-query.v1`. Supply four normalized
positive operators in centroid order: two completed and genuinely received
past measurements, then the designated early and late future acquisitions.
Every point in both future supports must be after issue. Use point or
weighted finite atoms; the two past supports may overlap each other, and
similarly the two future supports. This command never reads future values.
Both targets must be of the same undisturbed trace and named unit as the
past reports. A known disturbance by the first acquisition is out of scope.

Let c0 through c3 be exact centroids and a=(c3-c2)/(c1-c0). The curvature
residual identity starts from the linear prediction a*(m1-m0), where
m0 and m1 are actual past latent means. The contrast residual is the
linear functional with coefficients [a,-a,-1,1]; it vanishes on affine
signals. On each interval separated by atom times, its Peano kernel is
linear. The exact radius is cap * integral |kernel|. Fits through two
past means are possible for every admissible continuous curvature profile
by adjusting the affine part. Signed past report errors are optimized
once against the contrast, not independently re-used in each target.
A direct kernel sign change makes the boundary unattained by a C² trace;
a nontrivial zero segment permits continuous transition, and a zero
curvature cap always closes the support. The returned interval explicitly
includes its endpoint flags.

The matched comparator subtracts the two *individually sharp* target
marginal intervals computed with the same reports, errors, operators,
and cap. Independent subtraction can use two incompatible realization
paths. With exact zero past reports at −1 and 0, target points 1 and 2,
and cap 1, this gives the closed interval [−4,4]. The joint contrast is
exactly [−2,2]; both endpoints are attained by quadratics fitted to the
same two past reports. This is set prediction, not a probabilistic
guarantee or validation of a fixture, ADC behavior or physical sample.

To score the one originally registered pair when **both** acquisitions
arrive, issue before any target atom using `--bind-query true` and keep
the original query and issue bytes. See the
[delayed contrast scoring contract](iv_discrete_peano_contrast_score.md)
for identity, pair timing, signed-error handling, and the open-limit rule.
