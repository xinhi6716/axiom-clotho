//! Owner-level split calibration for a *paired* rate and external right-state forecast.
//!
//! For an episode the two scores are the positive deficit of the registered rate
//! upper bound, and the distance of the observed right state to the registered
//! closed band, each divided by its own fixed positive unit. One physical owner
//! contributes ONE maximum over both coordinates and ALL its registered episodes.
//! Rank ceil((G+1)*coverage) selects the common expansion of both coordinates.
//! Separately ranked coordinates are useful controls, not a joint guarantee.
//!
//! The row roster, physical-owner identities, entire episode sampling rule,
//! predictor, issuance times, positive units and coverage must be frozen before
//! observing calibration outcomes. All outcome labels must be independently
//! qualified. In particular, a maximum sampled secant is not an upper bound
//! on an arbitrary unseen continuous path. Use a qualified bound on the full
//! modeled path, or explicitly restrict the population/estimand to its measured
//! knots or its declared piecewise-linear interpolant. Group exchangeability
//! across calibration and genuinely new owners is an external assumption. Even
//! then this is marginal new-owner coverage, not a hard physical bound, a
//! conditional guarantee given issuance, or measured new-wafer performance.

use crate::{iv_forest_rational::Rat, iv_square_joint_exact_triplet::cf};
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_EPISODES: usize = 4096;
pub const MAX_TOTAL_OWNERS: usize = 4096;
const ID_BYTES: usize = 256;
// A score is a difference of finite binary64 values divided by a positive
// binary64. Even when their binary exponents are separated by 2097, these
// budgets exceed the exact continued-fraction encoding of any such ratio.
const MAX_CF_BITS: usize = 8192;
const MAX_CF_TERMS: usize = 4096;

#[derive(Clone, Debug, PartialEq)]
pub struct JointCalibrationSpec {
    pub protocol_id: String,
    pub rate_scale: f64,
    pub endpoint_scale: f64,
    /// Desired coverage, not alpha. Both coordinates use these SAME two integers.
    pub coverage: [u64; 2],
    /// Declared availability time of the completed independent calibration artifact.
    pub available_at: f64,
    /// Attests frozen design/units/roster and appropriately qualified calibration
    /// labels. Cannot be inferred from outcome values or from this method.
    pub evidence_qualified: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct JointCalibrationEpisode {
    pub owner: String,
    pub episode: String,
    /// Registered prediction at issue, not an outcome-fitted slope estimate.
    pub base_rate: f64,
    /// Independently qualified full-protocol requirement (or conservative upper
    /// certificate) in the same units; not merely a lower witness from sparse reads.
    pub required_rate: f64,
    /// Independent prediction fixed at issue; not two future observations.
    pub right_band: [f64; 2],
    /// Independently measured/qualified scalar label, at the registered right time.
    pub observed_right: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct JointForecastRecord {
    pub spec: JointCalibrationSpec,
    // Owner-only role manifests permit integrity and disjointness checks at
    // restore. No episode identities, observations, or per-owner scores.
    pub design_owners: Vec<String>,
    pub calibration_owners: Vec<String>,
    pub held_owners: Vec<String>,
    pub episode_count: usize,
    pub rank: usize,
    /// Joint, rate-alone, right-alone normalized cutoffs. Each term is an
    /// unsigned binary integer, NOT a decimal digit string.
    pub cutoffs_cf: Option<[Vec<String>; 3]>,
    /// Inclusive calibration owner counts: rate-alone, right-alone, separate
    /// intersection, joint intersection. NOT held-out (or empirical test) coverage.
    pub covered: Option<[usize; 4]>,
}

#[derive(Clone, Debug)]
pub struct JointForecastCalibration {
    // No record contains episode-level evidence or association between an
    // owner and its scores. Exact cutoffs stay exact through application.
    record: JointForecastRecord,
    cutoffs: Option<[Rat; 3]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointForecastLimits {
    /// Least finite binary64 >= exact rate; overflow means no finite issue.
    pub rate_upper: f64,
    /// Outward binary64 projection of the inflated exact closed state band.
    pub right_band: [f64; 2],
}

type Error = &'static str;
fn unit(x: f64) -> bool { x.is_finite() && x > 0.0 }
fn rate(x: f64) -> bool { x.is_finite() && x >= 0.0 }
fn band(xs: [f64; 2]) -> bool {
    xs[0].is_finite() && xs[1].is_finite() && xs[0] <= xs[1]
}
fn id(s: &str) -> bool {
    !s.is_empty() && s.len() <= ID_BYTES && s.trim() == s && !s.chars().any(char::is_control)
}
fn f(x: f64) -> Rat { Rat::from_f64(x) }
fn zero() -> Rat { Rat::from_i64(0) }

fn check_spec(s: &JointCalibrationSpec) -> Result<(), Error> {
    if !id(&s.protocol_id) || !s.available_at.is_finite() {
        return Err("invalid protocol identity or calibration availability time");
    }
    if !unit(s.rate_scale) || !unit(s.endpoint_scale) {
        return Err("fixed rate and right-state score units must be positive and finite");
    }
    if s.coverage[0] == 0 || s.coverage[0] >= s.coverage[1] {
        return Err("coverage must be an exact fraction strictly between zero and one");
    }
    Ok(())
}

fn check_roles(design: &[String], calibration: &[String], held: &[String]) -> Result<(), Error> {
    if calibration.is_empty() || held.is_empty() {
        return Err("nonempty calibration and held physical-owner rosters required");
    }
    if [design.len(), calibration.len(), held.len()].into_iter()
        .fold(0usize, usize::saturating_add) > MAX_TOTAL_OWNERS
    {
        return Err("physical owner capacity exceeded");
    }
    let mut used = BTreeSet::new();
    for name in design.iter().chain(calibration).chain(held) {
        if !id(name) { return Err("invalid physical owner identity"); }
        if !used.insert(name.as_str()) {
            return Err("duplicate or overlapping design/calibration/held physical owners");
        }
    }
    Ok(())
}

fn rank(owners: usize, coverage: [u64; 2]) -> usize {
    let (p, d) = (u128::from(coverage[0]), u128::from(coverage[1]));
    (((owners as u128 + 1) * p + d - 1) / d) as usize
}

fn ordered<T: Ord + Clone>(v: &[T]) -> Vec<T> {
    let mut v = v.to_vec();
    v.sort_unstable();
    v
}

fn select(mut v: Vec<Rat>, k: usize) -> Rat {
    v.select_nth_unstable(k - 1).1.clone()
}

/// Exact order-independent fit. The ex-ante (owner,episode) roster is
/// mandatory: a missing high-error episode cannot be silently reduced away.
/// An empty design roster is permitted for externally fixed, fit-free rules.
/// Unqualified and underpowered data yield a row-free HOLD, not zero widths.
pub fn calibrate_joint_forecast(
    spec: &JointCalibrationSpec,
    design_owners: &[String],
    calibration_roster: &[(String, String)],
    held_owners: &[String],
    episodes: &[JointCalibrationEpisode],
) -> Result<JointForecastCalibration, Error> {
    check_spec(spec)?;
    if calibration_roster.is_empty() || calibration_roster.len() > MAX_EPISODES
        || episodes.len() > MAX_EPISODES || calibration_roster.len() != episodes.len()
    {
        return Err("nonempty complete episode roster within capacity required");
    }
    let mut remaining = BTreeSet::new();
    let mut calibration = BTreeSet::new();
    for (o, e) in calibration_roster {
        if !id(o) || !id(e) { return Err("invalid registered owner/episode identity"); }
        if !remaining.insert((o.as_str(), e.as_str())) {
            return Err("duplicate registered owner/episode");
        }
        calibration.insert(o.as_str());
    }
    let calibration: Vec<String> = calibration.into_iter().map(str::to_owned).collect();
    check_roles(design_owners, &calibration, held_owners)?;
    let g = calibration.len();
    let k = rank(g, spec.coverage);
    let finite = k <= g && spec.evidence_qualified;
    let s_rate = f(spec.rate_scale);
    let s_end = f(spec.endpoint_scale);
    let mut maxima = BTreeMap::<&str, [Rat; 2]>::new();
    for row in episodes {
        if !remaining.remove(&(row.owner.as_str(), row.episode.as_str())) {
            return Err("calibration row missing from roster or consumed twice");
        }
        if !rate(row.base_rate) || !rate(row.required_rate)
            || !band(row.right_band) || !row.observed_right.is_finite()
        {
            return Err("invalid rate requirement, predicted band, or right-state outcome");
        }
        if !finite { continue; }
        let rr = f(row.required_rate).sub(&f(row.base_rate)).max(zero()).div(&s_rate);
        let observed = f(row.observed_right);
        let ee = f(row.right_band[0]).sub(&observed)
            .max(observed.sub(&f(row.right_band[1]))).max(zero()).div(&s_end);
        let entry = maxima.entry(row.owner.as_str()).or_insert_with(|| [zero(), zero()]);
        if rr > entry[0] { entry[0] = rr; }
        if ee > entry[1] { entry[1] = ee; }
    }
    // With equal lengths and successful remove() each time, completeness
    // follows without trusting episode order or group adjacency.
    debug_assert!(remaining.is_empty());
    let (cutoffs, covered) = if finite {
        let joint = select(maxima.values().map(|x| x[0].clone().max(x[1].clone())).collect(), k);
        let rr = select(maxima.values().map(|x| x[0].clone()).collect(), k);
        let ee = select(maxima.values().map(|x| x[1].clone()).collect(), k);
        let mut n = [0; 4];
        for x in maxima.values() {
            let (r, e) = (x[0] <= rr, x[1] <= ee);
            n[0] += usize::from(r);
            n[1] += usize::from(e);
            n[2] += usize::from(r && e);
            n[3] += usize::from(x[0] <= joint && x[1] <= joint);
        }
        (Some([joint, rr, ee]), Some(n))
    } else { (None, None) };
    let record = JointForecastRecord {
        spec: spec.clone(),
        design_owners: ordered(design_owners),
        calibration_owners: calibration,
        held_owners: ordered(held_owners),
        episode_count: episodes.len(),
        rank: k,
        cutoffs_cf: cutoffs.as_ref().map(|q| std::array::from_fn(|i| cf(&q[i]).1)),
        covered,
    };
    Ok(JointForecastCalibration { record, cutoffs })
}

pub(crate) fn decode_cf(terms: &[String]) -> Result<Rat, Error> {
    if terms.is_empty() || terms.len() > MAX_CF_TERMS
        || terms.iter().map(String::len).fold(0usize, usize::saturating_add) > MAX_CF_BITS
    {
        return Err("empty or oversized exact cutoff encoding");
    }
    let mut tail: Option<Rat> = None;
    let one = Rat::from_i64(1);
    for (i, text) in terms.iter().enumerate().rev() {
        let bytes = text.as_bytes();
        if bytes.is_empty() || (bytes.len() > 1 && bytes[0] == b'0')
            || (i > 0 && text == "0") || (i > 0 && i + 1 == terms.len() && text == "1")
        {
            return Err("noncanonical continued fraction");
        }
        let mut q = zero();
        for &b in bytes {
            q = q.add(&q);
            match b {
                b'0' => (),
                b'1' => q = q.add(&one),
                _ => return Err("nonbinary continued-fraction coefficient"),
            }
        }
        tail = Some(match tail { None => q, Some(t) => q.add(&one.div(&t)) });
    }
    Ok(tail.expect("checked nonempty"))
}

impl JointForecastCalibration {
    /// No per-episode scores, targets, covariates or IDs are returned.
    pub fn record(&self) -> JointForecastRecord { self.record.clone() }

    /// Validate a row-free export, including canonical exact coefficients and
    /// membership/count compatibility. This is not an authentication system:
    /// it cannot certify origin, exchangeability, honest physical ID mapping,
    /// or that reported counts came from the asserted empirical data.
    pub fn from_record(record: &JointForecastRecord) -> Result<Self, Error> {
        check_spec(&record.spec)?;
        check_roles(&record.design_owners, &record.calibration_owners, &record.held_owners)?;
        let g = record.calibration_owners.len();
        if record.episode_count < g || record.episode_count > MAX_EPISODES {
            return Err("invalid aggregate episode count");
        }
        let k = rank(g, record.spec.coverage);
        if k != record.rank { return Err("aggregate rank differs from owner-level finite-sample rank"); }
        let finite = k <= g && record.spec.evidence_qualified;
        let cutoffs = match (&record.cutoffs_cf, record.covered, finite) {
            (None, None, false) => None,
            (Some(cfs), Some([nr, ne, ns, nj]), true) => {
                let joint = decode_cf(&cfs[0])?;
                let rr = decode_cf(&cfs[1])?;
                let ee = decode_cf(&cfs[2])?;
                let max = f(f64::MAX);
                let max_r = max.div(&f(record.spec.rate_scale));
                let max_e = max.add(&max).div(&f(record.spec.endpoint_scale));
                if joint < rr || joint < ee || rr > max_r || ee > max_e
                    || joint > max_r.max(max_e)
                {
                    return Err("aggregate cutoff order/range impossible");
                }
                if nr > g || ne > g || nj > g || nr < k || ne < k || nj < k
                    || ns > nr.min(ne) || ns > nj || ns < (nr + ne).saturating_sub(g)
                    || (joint == rr && nj > nr) || (joint == ee && nj > ne)
                    || (joint == rr && joint == ee && nj != ns)
                {
                    return Err("aggregate coverage counts impossible");
                }
                Some([joint, rr, ee])
            }
            _ => return Err("threshold/count presence inconsistent with qualifications or rank"),
        };
        let mut normalized = record.clone();
        normalized.design_owners.sort_unstable();
        normalized.calibration_owners.sort_unstable();
        normalized.held_owners.sort_unstable();
        Ok(Self { record: normalized, cutoffs })
    }

    pub fn owners(&self) -> usize { self.record.calibration_owners.len() }
    pub fn rank(&self) -> usize { self.record.rank }
    pub fn is_finite(&self) -> bool { self.cutoffs.is_some() }
    pub fn is_qualified(&self) -> bool { self.record.spec.evidence_qualified }
    pub fn protocol_id(&self) -> &str { &self.record.spec.protocol_id }
    pub fn available_at(&self) -> f64 { self.record.spec.available_at }
    pub fn status(&self) -> &'static str {
        if !self.is_qualified() { "hold_unqualified_calibration_evidence" }
        else if !self.is_finite() { "hold_insufficient_calibration_owners" }
        else { "calibrated_joint_owner_candidate" }
    }
    pub fn is_registered_held_owner(&self, owner: &str) -> bool {
        self.record.held_owners.binary_search_by(|x| x.as_str().cmp(owner)).is_ok()
    }

    fn coordinates(&self, base_rate: f64, right_band: [f64; 2], marginal: bool)
        -> Result<(Rat, [Rat; 2]), Error>
    {
        if !rate(base_rate) || !band(right_band) {
            return Err("invalid predeclared rate or external right band");
        }
        let q = self.cutoffs.as_ref().ok_or(self.status())?;
        let (r, e) = if marginal { (&q[1], &q[2]) } else { (&q[0], &q[0]) };
        let rate = f(base_rate).add(&r.mul(&f(self.record.spec.rate_scale)));
        let d = e.mul(&f(self.record.spec.endpoint_scale));
        Ok((rate, [f(right_band[0]).sub(&d), f(right_band[1]).add(&d)]))
    }

    pub(crate) fn exact_limits(&self, base_rate: f64, right_band: [f64; 2])
        -> Result<(Rat, [Rat; 2]), Error>
    {
        self.coordinates(base_rate, right_band, false)
    }

    pub(crate) fn exact_marginal_limits(&self, base_rate: f64, right_band: [f64; 2])
        -> Result<(Rat, [Rat; 2]), Error>
    {
        self.coordinates(base_rate, right_band, true)
    }

    /// Project the predeclared held-owner inputs with one common quantile.
    /// Callers must first establish prospective availability, protocol identity,
    /// eligible owner, and applicable assumptions. This method performs only
    /// arithmetic; it is not a claim that the new owner obeys a hard bound.
    pub fn limits(&self, base_rate: f64, right_band: [f64; 2]) -> Result<JointForecastLimits, Error> {
        display(self.exact_limits(base_rate, right_band)?)
    }

    /// Diagnostic separately ranked limits; their simultaneous coverage is NOT
    /// in general the requested coverage. All scaling/rounding matches limits().
    pub fn marginal_limits(&self, base_rate: f64, right_band: [f64; 2])
        -> Result<JointForecastLimits, Error>
    {
        display(self.exact_marginal_limits(base_rate, right_band)?)
    }
}

fn display((rate, band): (Rat, [Rat; 2])) -> Result<JointForecastLimits, Error> {
    let error = "outward projection exceeds finite binary64";
    Ok(JointForecastLimits {
        rate_upper: rate.bracket()[1].ok_or(error)?,
        right_band: [band[0].bracket()[0].ok_or(error)?, band[1].bracket()[1].ok_or(error)?],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> JointCalibrationSpec {
        JointCalibrationSpec {
            protocol_id: "P1".into(), rate_scale: 1.0, endpoint_scale: 1.0,
            coverage: [9, 10], available_at: 12.0, evidence_qualified: true,
        }
    }
    fn row(i: usize, required_rate: f64, observed_right: f64) -> JointCalibrationEpisode {
        JointCalibrationEpisode {
            owner: format!("cal-{i}"), episode: "A".into(), base_rate: 0.0,
            required_rate, right_band: [0.0; 2], observed_right,
        }
    }
    fn keys(rows: &[JointCalibrationEpisode]) -> Vec<(String, String)> {
        rows.iter().map(|r| (r.owner.clone(), r.episode.clone())).collect()
    }
    fn fit(s: &JointCalibrationSpec, rows: &[JointCalibrationEpisode])
        -> JointForecastCalibration
    {
        calibrate_joint_forecast(s, &["design".into()], &keys(rows),
                                 &["unseen".into()], rows).unwrap()
    }
    fn single() -> JointCalibrationSpec {
        let mut s = spec(); s.coverage = [1, 2]; s
    }

    #[test]
    fn disjoint_failure_owners_have_lower_separate_intersection_at_fixed_units() {
        let mut s = spec();
        s.coverage = [4, 5]; s.rate_scale = 2.0; s.endpoint_scale = 3.0;
        let mut rows: Vec<_> = (0..9).map(|i| row(i, 4.0, 0.0)).collect();
        for x in &mut rows { x.base_rate = 4.0; x.right_band = [-1.0, 1.0]; }
        rows[0].required_rate = 10.0;
        rows[1].observed_right = -7.0;
        let c = fit(&s, &rows);
        assert_eq!((c.owners(), c.rank()), (9, 8));
        assert_eq!(c.record().covered, Some([8, 8, 7, 8]));
        assert_eq!(c.record().cutoffs_cf, Some([vec!["10".into()], vec!["0".into()], vec!["0".into()]]));
        assert_eq!(c.limits(4.0, [-1.0, 1.0]).unwrap(),
                   JointForecastLimits { rate_upper: 8.0, right_band: [-7.0, 7.0] });
        assert_eq!(c.marginal_limits(4.0, [-1.0, 1.0]).unwrap(),
                   JointForecastLimits { rate_upper: 4.0, right_band: [-1.0, 1.0] });
        assert_eq!(c.status(), "calibrated_joint_owner_candidate");
    }

    #[test]
    fn held_owner_loo_exposes_nominal_marginal_coverage_gap_and_joint_width_cost() {
        let s = spec();
        let rows: Vec<_> = (0..20).map(|i| row(i, i as f64, (19-i) as f64)).collect();
        let mut counters = [0; 4];
        let mut marginal_width = 0.0;
        let mut joint_width = 0.0;
        for h in 0..20 {
            let kept: Vec<_> = rows.iter().enumerate().filter(|(i,_)| *i != h)
                .map(|(_,r)| r.clone()).collect();
            let c = calibrate_joint_forecast(&s, &[], &keys(&kept),
                        std::slice::from_ref(&rows[h].owner), &kept).unwrap();
            assert_eq!((c.owners(),c.rank()), (19,18));
            assert!(c.is_registered_held_owner(&rows[h].owner));
            let m = c.marginal_limits(0.0,[0.0;2]).unwrap();
            let j = c.limits(0.0,[0.0;2]).unwrap();
            let (r, e) = (rows[h].required_rate, rows[h].observed_right);
            let (r_ok,e_ok)=(r<=m.rate_upper, e<=m.right_band[1]);
            for (count, covered) in counters.iter_mut().zip([r_ok, e_ok, r_ok && e_ok,
                                                       r<=j.rate_upper && e<=j.right_band[1]]) {
                *count += usize::from(covered);
            }
            marginal_width += m.right_band[1]-m.right_band[0];
            joint_width += j.right_band[1]-j.right_band[0];
        }
        assert_eq!(counters, [18, 18, 16, 18]);
        assert!(joint_width > marginal_width);
    }

    #[test]
    fn owner_max_composes_all_episodes_and_is_order_invariant() {
        let mut s = spec(); s.coverage = [1,2];
        let mut rows = vec![row(0,0.0,0.0), row(1,2.0,0.0), row(2,6.0,0.0)];
        let mut x = row(0,0.0,4.0); x.episode = "B".into(); rows.push(x);
        // Group maxima [4,2,6] -> rank 2 = 4; hundreds of easy episodes for
        // owner 0 must not create hundreds of extra voters.
        for k in 0..100 {
            let mut x = row(0,0.0,0.0); x.episode = format!("repeat-{k}"); rows.push(x);
        }
        let roster = keys(&rows);
        let c = fit(&s, &rows);
        rows.reverse();
        let d = calibrate_joint_forecast(&s,&["design".into()],&roster,&["unseen".into()],&rows).unwrap();
        assert_eq!(c.record(), d.record());
        assert_eq!((c.owners(), c.record.episode_count, c.rank()),(3,104,2));
        assert_eq!(c.limits(1.0,[0.0;2]).unwrap().rate_upper,5.0);
        assert!(!c.is_registered_held_owner("cal-0"));
        assert!(!c.is_registered_held_owner("design"));
        assert!(c.is_registered_held_owner("unseen"));
    }

    #[test]
    fn fractional_score_scales_back_exactly_before_rounding_issued_values() {
        let mut s = single(); s.endpoint_scale = 3.0;
        let c = fit(&s,&[row(0,0.0,1.0)]);
        assert_eq!(c.record.cutoffs_cf.as_ref().unwrap()[0], vec!["0","11"]); // 1/3
        let v = c.limits(1.0,[0.5,2.0]).unwrap();
        assert_eq!(v.rate_upper.to_bits(), 0x3ff5555555555556);
        assert_eq!(v.right_band,[-0.5,3.0]);
        let restored = JointForecastCalibration::from_record(&c.record()).unwrap();
        assert_eq!(restored.limits(1.0,[0.5,2.0]).unwrap(), v);
    }

    #[test]
    fn subnormal_violations_and_sub_ulp_expansions_use_directed_rounding() {
        let tiny = f64::from_bits(1);
        let mut s = single(); s.rate_scale = 3.0; s.endpoint_scale = 3.0;
        let c = fit(&s,&[row(0,tiny,-0.0)]);
        // Common score tiny/3 rounds to zero if rounded before applying units.
        assert_eq!(c.limits(-0.0,[-0.0;2]).unwrap(),
                   JointForecastLimits{rate_upper:tiny,right_band:[-tiny,tiny]});
        let observed = c.limits(1.0,[-1.0,1.0]).unwrap();
        let up = f64::from_bits(1.0f64.to_bits()+1);
        assert_eq!((observed.rate_upper,observed.right_band),(up,[-up,up]));
        let restored = JointForecastCalibration::from_record(&c.record()).unwrap();
        assert_eq!(restored.limits(1.0,[-1.0,1.0]).unwrap(),observed);
    }

    #[test]
    fn overflowing_score_can_still_yield_exact_finite_physical_limits() {
        let mut s = single(); s.rate_scale=f64::from_bits(1); s.endpoint_scale=s.rate_scale;
        let c = fit(&s,&[row(0,1.0,0.0)]);
        let v=JointForecastLimits{rate_upper:1.0,right_band:[-1.0,1.0]};
        assert_eq!(c.limits(0.0,[0.0;2]).unwrap(),v);
        let rr = JointForecastCalibration::from_record(&c.record()).unwrap();
        assert_eq!(rr.limits(0.0,[0.0;2]).unwrap(),v);
    }

    #[test]
    fn overflowing_difference_does_not_turn_into_nan_or_saturated_issue() {
        let mut s = single(); s.endpoint_scale = f64::MAX;
        let mut r = row(0, 0.0, -f64::MAX); r.right_band = [f64::MAX; 2];
        let c = fit(&s,&[r]);
        assert_eq!(c.record.cutoffs_cf.as_ref().unwrap()[0], vec!["10"]); // (MAX+MAX)/MAX
        assert_eq!(c.limits(0.0,[0.0;2]),Err("outward projection exceeds finite binary64"));
        assert!(c.exact_limits(0.0,[0.0;2]).is_ok());
    }

    #[test]
    fn ties_are_inclusive_rank_is_ceiling_underpowered_or_unqualified_never_issues() {
        let rows: Vec<_> = (0..9).map(|i| row(i,0.0,1.0)).collect();
        let c = fit(&spec(),&rows);
        assert_eq!(c.rank(),9); assert_eq!(c.record.covered,Some([9,9,9,9]));
        let c0 = fit(&spec(),&rows[..8]);
        assert_eq!((c0.owners(), c0.rank()),(8,9));
        assert_eq!(c0.status(),"hold_insufficient_calibration_owners");
        assert_eq!((c0.record.cutoffs_cf.clone(),c0.record.covered),(None,None));
        assert!(c0.limits(0.0,[0.0;2]).is_err());
        assert!(JointForecastCalibration::from_record(&c0.record()).unwrap().marginal_limits(0.0,[0.0;2]).is_err());
        let mut s = single(); s.evidence_qualified=false;
        let c = fit(&s,&rows);
        assert_eq!(c.status(),"hold_unqualified_calibration_evidence");
        assert!(c.record.covered.is_none() && c.record.cutoffs_cf.is_none());
        assert!(JointForecastCalibration::from_record(&c.record()).unwrap().limits(0.0,[0.0;2]).is_err());
        s.evidence_qualified=true;
        s.coverage=[u64::MAX-1,u64::MAX];
        assert_eq!(fit(&s,&rows).rank(),10);
    }

    #[test]
    fn duplicate_missing_overlapping_owner_keys_rejected_even_in_hold_mode() {
        let s=spec();
        let rows=[row(0,0.0,2.0),row(1,2.0,0.0)]; let roster=keys(&rows);
        let held=["held".into()];
        assert!(calibrate_joint_forecast(&s,&[],&roster,&["cal-0".into()],&rows).is_err());
        assert!(calibrate_joint_forecast(&s,&["held".into()],&roster,&held,&rows).is_err());
        assert!(calibrate_joint_forecast(&s,&["cal-0".into()],&roster,&held,&rows).is_err());
        assert!(calibrate_joint_forecast(&s,&[],&roster,&[],&rows).is_err());
        assert!(calibrate_joint_forecast(&s,&[],&roster,&["held".into(),"held".into()],&rows).is_err());
        assert!(calibrate_joint_forecast(&s,&[],&roster,&held,&rows[..1]).is_err());
        assert!(calibrate_joint_forecast(&s,&[],&roster,&held,&[rows[0].clone(),rows[0].clone()]).is_err());
        let mut r=roster.clone(); r[1].1="other".into();
        assert!(calibrate_joint_forecast(&s,&[],&r,&held,&rows).is_err());
        r[1]=r[0].clone(); assert!(calibrate_joint_forecast(&s,&[],&r,&held,&rows).is_err());
        let mut s=spec(); s.evidence_qualified=false;
        let mut invalid=rows; invalid[1].observed_right=f64::NAN;
        assert!(calibrate_joint_forecast(&s,&[],&roster,&held,&invalid).is_err());
    }

    #[test]
    fn invalid_units_bands_canonical_ids_and_capacities_are_rejected() {
        let rows=[row(0,0.0,0.0)];
        let held=["held".into()];
        let good=single(); let roster=keys(&rows);
        for val in [0.0,-0.0,-1.0,f64::INFINITY,f64::NAN] {
            let mut s=good.clone(); s.rate_scale=val;
            assert!(calibrate_joint_forecast(&s,&[],&roster,&held,&rows).is_err());
            s.rate_scale=1.0; s.endpoint_scale=val;
            assert!(calibrate_joint_forecast(&s,&[],&roster,&held,&rows).is_err());
        }
        for p in [[0,1],[1,0],[1,1],[5,4]] {
            let mut s=good.clone(); s.coverage=p;
            assert!(calibrate_joint_forecast(&s,&[],&roster,&held,&rows).is_err());
        }
        for name in ["", "held ", "a\nb", "tmp\u{7f}"] {
            assert!(calibrate_joint_forecast(&good,&[],&roster,&[name.into()],&rows).is_err());
        }
        assert!(calibrate_joint_forecast(&good,&vec![String::new();MAX_TOTAL_OWNERS],&roster,&held,&rows).is_err());
        assert!(calibrate_joint_forecast(&good,&[],&vec![roster[0].clone();MAX_EPISODES+1],&held,&rows).is_err());
        let c=fit(&good,&rows);
        for (rate,b) in [(-1.0,[0.0;2]),(f64::NAN,[0.0;2]),(0.0,[1.0,0.0]),(0.0,[0.0,f64::INFINITY])] {
            assert!(c.limits(rate,b).is_err()); assert!(c.marginal_limits(rate,b).is_err());
        }
    }

    #[test]
    fn row_free_restore_checks_rank_roles_status_counts_and_canonical_coefficients() {
        let s=single();
        let c=fit(&s,&[row(0, 2.0,0.0)]); let rec=c.record();
        for mutator in [
            (|r:&mut JointForecastRecord|r.rank=2) as fn(&mut JointForecastRecord),
            |r|r.episode_count=0,
            |r|r.held_owners=r.calibration_owners.clone(),
            |r|r.spec.evidence_qualified=false,
            |r|r.covered=None,
            |r|r.cutoffs_cf=None,
            |r|r.covered=Some([1,1,0,1]),
            |r|r.covered=Some([usize::MAX,usize::MAX,0,usize::MAX]),
            |r|r.cutoffs_cf.as_mut().unwrap()[0]=vec!["1".into()],
            |r|r.cutoffs_cf.as_mut().unwrap()[1]=vec!["0".repeat(MAX_CF_BITS+1)],
        ] {
            let mut bad=rec.clone(); mutator(&mut bad);
            assert!(JointForecastCalibration::from_record(&bad).is_err());
        }
        for malformed in [
            vec![],vec![""],vec!["00"],vec!["2"],vec!["-1"],vec!["1","0"],
            vec!["1","1"],vec!["0","01"],vec!["0","0","10"],
        ] {
            let mut bad=rec.clone();
            bad.cutoffs_cf.as_mut().unwrap()[0]=malformed.into_iter().map(str::to_owned).collect();
            assert!(JointForecastCalibration::from_record(&bad).is_err());
        }
        let mut oversized=rec;
        oversized.cutoffs_cf.as_mut().unwrap()[0]=vec!["1".into();MAX_CF_TERMS+1];
        assert!(JointForecastCalibration::from_record(&oversized).is_err());
    }
}
