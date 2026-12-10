//! Sharp support for the **uniform time average of a continuous trace**, not
//! an average of instrument samples or of a line through sampled knots.
//!
//! The two endpoint values and the Lipschitz bound must be independently known
//! at planning time. A plan asks how much ambiguity could remain after exact
//! point reports at preset interior times. It neither knows the report values
//! nor predicts a physical event before a later endpoint is available.
//!
//! On a cell of length l, endpoint increment d, and slope bound L>0, the lower
//! envelope is the maximum of two descending/ascending cones and the upper
//! envelope is their minimum with the signs reversed. Both envelopes join at
//! every reported endpoint and are themselves admissible continuous paths.
//! Their integral gap is (L*l*l - d*d/L)/2. Thus the worst reports minimize
//! sum(d_i²) subject to sum(d_i)=delta and |d_i|<=L*l_i. The unique minimizer
//! is d_i = sign(delta)*L*min(l_i,q), where sum min(l_i,q)=|delta|/L:
//! clipping a common Lagrange multiplier solves this convex problem, including
//! equality on a cap. The tent integrals give both a global bound and an
//! attaining common-report witness. Conditional support is an interval because
//! pointwise convex combinations preserve every pin and the slope bound.
//!
//! No probability, extrapolation, measurement noise, finite aperture of a
//! point report, bandwidth model, or unknown clock/endpoint is implicit here.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};

type Pt = [Rat; 2];
type Ratio = [i64; 2];
const MAX_CUTS: usize = 32;

fn zero() -> Rat { Rat::from_i64(0) }
fn two() -> Rat { Rat::from_i64(2) }
fn abs(x: &Rat) -> Rat { if *x < zero() { zero().sub(x) } else { x.clone() } }
fn pair(p: &Pt) -> [Exact; 2] { [cf(&p[0]), cf(&p[1])] }
fn ratios(x: Ratio) -> Result<Rat, String> {
    if x[1] <= 0 { return Err("Rational input requires a strictly positive denominator".into()); }
    Ok(Rat::from_i64(x[0]).div(&Rat::from_i64(x[1])))
}
fn binary(x: f64) -> Result<Rat, String> {
    if x.is_finite() { Ok(Rat::from_f64(x)) } else { Err("Nonfinite boxcar input".into()) }
}
fn limit(n: usize) -> Result<(), String> {
    if n > MAX_CUTS { Err("Register at most 32 interior point cuts".into()) } else { Ok(()) }
}

#[derive(Debug, Clone)]
struct Support {
    bounds: Pt,
    paths: [Vec<Pt>; 2],
}

/// Exact identified mean range and the two continuous paths that attain it.
/// A non-issued section has no generated path or numeric output.
#[derive(Debug, Clone)]
pub struct BoxcarSection {
    status: &'static str,
    support: Option<Support>,
}
impl BoxcarSection {
    pub fn status(&self) -> &'static str { self.status }
    pub fn mean_range_cf(&self) -> Option<[Exact; 2]> {
        self.support.as_ref().map(|s| pair(&s.bounds))
    }
    /// Lower then upper mean; connect adjacent returned (time,value) nodes
    /// linearly. Those are witness breakpoints, not measured samples.
    pub fn witness_paths_cf(&self) -> Option<[Vec<[Exact; 2]>; 2]> {
        self.support.as_ref().map(|s| {
            std::array::from_fn(|i| s.paths[i].iter().map(pair).collect())
        })
    }
}

#[derive(Debug, Clone)]
struct Design {
    prior: Pt,
    worst: Support,
    reports: Vec<Pt>,
}

/// Label-free design of one registered set of noiseless point cuts. The
/// reported width optimizes over feasible future values, not over cut times.
#[derive(Debug, Clone)]
pub struct BoxcarPlan {
    status: &'static str,
    knots: Vec<Rat>,
    values: Pt,
    rate: Option<Rat>,
    design: Option<Design>,
}
impl BoxcarPlan {
    pub fn status(&self) -> &'static str { self.status }
    pub fn worst_width_cf(&self) -> Option<Exact> {
        self.design.as_ref().map(|d| cf(&d.worst.bounds[1].sub(&d.worst.bounds[0])))
    }
    /// Entire mean support with **no reports**, using only the original pins.
    pub fn prior_mean_range_cf(&self) -> Option<[Exact; 2]> {
        self.design.as_ref().map(|d| pair(&d.prior))
    }
    /// Bounds for one common *hypothetical* report vector attaining the
    /// worst remaining width. These do not replace the unconditional prior.
    pub fn attained_means_cf(&self) -> Option<[Exact; 2]> {
        self.design.as_ref().map(|d| pair(&d.worst.bounds))
    }
    pub fn witness_paths_cf(&self) -> Option<[Vec<[Exact; 2]>; 2]> {
        self.design.as_ref().map(|d| {
            std::array::from_fn(|i| d.worst.paths[i].iter().map(pair).collect())
        })
    }
    /// Hypothetical interior (time,value) reports common to both witnesses.
    pub fn common_reports_cf(&self) -> Option<Vec<[Exact; 2]>> {
        self.design.as_ref().map(|d| d.reports.iter().map(pair).collect())
    }
    /// Bounds given all of the registered noiseless point readings, supplied
    /// as (time,value) in any order. A subset is not a complete reading and
    /// returns no section. Extra or duplicate identities are invalid inputs.
    pub fn section(&self, reports: &[[f64; 2]]) -> Result<BoxcarSection, String> {
        limit(reports.len())?;
        self.section_exact(reports.iter().map(|r| Ok([binary(r[0])?, binary(r[1])?]))
            .collect::<Result<_, String>>()?)
    }
    /// Exact fraction form of [`Self::section`], with (numerator,denominator)
    /// for each time and value, e.g. [ [1,3],[2,5] ] for (1/3,2/5).
    pub fn section_rational(&self, reports: &[[Ratio; 2]]) -> Result<BoxcarSection, String> {
        limit(reports.len())?;
        self.section_exact(reports.iter().map(|r| Ok([ratios(r[0])?, ratios(r[1])?]))
            .collect::<Result<_, String>>()?)
    }
    fn section_exact(&self, mut reports: Vec<Pt>) -> Result<BoxcarSection, String> {
        reports.sort_by(|a,b| a[0].cmp(&b[0]));
        let cuts = &self.knots[1..self.knots.len()-1];
        if reports.windows(2).any(|w| w[0][0] == w[1][0])
            || reports.iter().any(|r| cuts.binary_search(&r[0]).is_err())
        {
            return Err("Expected at most one observation at each registered interior time".into());
        }
        let empty = |status| Ok(BoxcarSection { status, support: None });
        if self.design.is_none() { return empty(self.status); }
        if reports.len() != cuts.len() { return empty("missing_registered_point_reports"); }
        let levels = std::iter::once(self.values[0].clone())
            .chain(reports.into_iter().map(|r| r[1].clone()))
            .chain(std::iter::once(self.values[1].clone())).collect::<Vec<_>>();
        match support(&self.knots, &levels, self.rate.as_ref().expect("issued rate")) {
            Some(support) => Ok(BoxcarSection { status: "conditioned", support: Some(support) }),
            None => empty("incompatible_point_reports"),
        }
    }
}

// Evaluate the original continuous operators (complete line segments), not a
// trapezoid over only the reports. Trapezoids are exact on witness segments.
fn mean(path: &[Pt], duration: &Rat) -> Rat {
    path.windows(2).fold(zero(), |acc,w| acc.add(
        &w[1][0].sub(&w[0][0]).mul(&w[1][1].add(&w[0][1]))))
        .div(&two().mul(duration))
}

fn support(t: &[Rat], z: &[Rat], rate: &Rat) -> Option<Support> {
    let first = [t[0].clone(), z[0].clone()];
    let mut paths = [vec![first.clone()], vec![first]];
    for i in 0..t.len()-1 {
        let l = t[i+1].sub(&t[i]);
        let d = z[i+1].sub(&z[i]);
        if abs(&d) > rate.mul(&l) { return None; }
        for (j,path) in paths.iter_mut().enumerate() {
            if *rate != zero() {
                // Lower: slope -L until (l-d/L)/2, then +L. Upper: reverse
                // signs and use (l+d/L)/2. A cap equality has no interior turn.
                let signed_d = if j == 0 { zero().sub(&d) } else { d.clone() };
                let turn = l.add(&signed_d.div(rate)).div(&two());
                if turn > zero() && turn < l {
                    let rise = rate.mul(&turn);
                    let value = if j == 0 { z[i].sub(&rise) } else { z[i].add(&rise) };
                    path.push([t[i].add(&turn), value]);
                }
            }
            path.push([t[i+1].clone(),z[i+1].clone()]);
        }
    }
    let duration = t.last().expect("end").sub(&t[0]);
    let bounds = std::array::from_fn(|i| mean(&paths[i], &duration));
    Some(Support { bounds, paths })
}

// Solve sum min(length_i,q)=total_duration_in_motion. Sorted short cells
// saturate first. No grid or tolerance, including ties and saturated traces.
fn threshold(lengths: &[Rat], mut total: Rat) -> Rat {
    let mut sorted = lengths.to_vec();
    sorted.sort();
    for (i,l) in sorted.iter().enumerate() {
        let equal = total.div(&Rat::from_i64((sorted.len()-i) as i64));
        if equal <= *l { return equal; }
        total = total.sub(l);
    }
    unreachable!("feasible pins bound the total increment by total length")
}

fn plan(t: Pt, v: Pt, rate: Option<Rat>, mut cuts: Vec<Rat>, qualified: bool)
    -> Result<BoxcarPlan, String>
{
    limit(cuts.len())?;
    if t[0] >= t[1] || rate.as_ref().map_or(false, |l| *l < zero()) {
        return Err("Boxcar endpoints must be strictly ordered and the rate nonnegative".into());
    }
    cuts.sort();
    if cuts.windows(2).any(|w| w[0] == w[1]) || cuts.iter().any(|a| a <= &t[0] || a >= &t[1]) {
        return Err("Point cuts must be distinct and strictly inside the pinned interval".into());
    }
    let knots = std::iter::once(t[0].clone()).chain(cuts).chain(std::iter::once(t[1].clone())).collect::<Vec<_>>();
    let mut out = BoxcarPlan {status:"unqualified_boxcar", knots, values:v, rate, design:None};
    if !qualified { return Ok(out); }
    let l = match &out.rate {
        Some(r) => r,
        None => { out.status="missing_rate_bound"; return Ok(out); }
    };
    let prior = match support(&t, &out.values, l) {
        Some(s) => s.bounds,
        None => { out.status = "incompatible_endpoint_offsets"; return Ok(out); }
    };
    let delta = out.values[1].sub(&out.values[0]);
    let lengths = out.knots.windows(2).map(|w|w[1].sub(&w[0])).collect::<Vec<_>>();
    let q = if *l == zero() { zero() } else { threshold(&lengths, abs(&delta).div(l)) };
    let mut levels = vec![out.values[0].clone()];
    for span in lengths {
        let step = l.mul(&span.min(q.clone()));
        let last = levels.last().expect("initial pin");
        levels.push(if delta < zero() { last.sub(&step) } else { last.add(&step) });
    }
    debug_assert_eq!(levels.last(), Some(&out.values[1]));
    let worst = support(&out.knots, &levels,l).expect("clipped slopes are feasible");
    let reports = (1..levels.len()-1).map(|i|[out.knots[i].clone(),levels[i].clone()]).collect();
    out.status="issued";
    out.design=Some(Design { prior, worst, reports });
    Ok(out)
}

/// Treat finite binary64 inputs as their exact dyadic values. Set
/// `independently_qualified` only if these endpoint pins and a hard rate bound
/// are known at issue, the target is the uniform continuous-time mean on
/// this exact duration, and the preset interior point readings are noiseless.
pub fn plan_continuous_boxcar(
    endpoint_times: [f64; 2], endpoint_values: [f64; 2], max_rate: Option<f64>,
    exact_cut_times: &[f64], independently_qualified: bool,
) -> Result<BoxcarPlan, String> {
    limit(exact_cut_times.len())?;
    plan([binary(endpoint_times[0])?,binary(endpoint_times[1])?],
         [binary(endpoint_values[0])?,binary(endpoint_values[1])?],
         max_rate.map(binary).transpose()?,
         exact_cut_times.iter().copied().map(binary).collect::<Result<_,_>>()?,
         independently_qualified)
}

/// Rational-input counterpart; each input is [numerator,positive denominator].
/// Use it for non-dyadic cut positions without rounding them to a clock tick.
pub fn plan_continuous_boxcar_rational(
    endpoint_times: [Ratio; 2], endpoint_values: [Ratio; 2], max_rate: Option<Ratio>,
    exact_cut_times: &[Ratio], independently_qualified: bool,
) -> Result<BoxcarPlan, String> {
    limit(exact_cut_times.len())?;
    plan([ratios(endpoint_times[0])?,ratios(endpoint_times[1])?],
         [ratios(endpoint_values[0])?,ratios(endpoint_values[1])?],
         max_rate.map(ratios).transpose()?,
         exact_cut_times.iter().copied().map(ratios).collect::<Result<_,_>>()?,
         independently_qualified)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn r(n:i64,d:i64)->Rat {ratios([n,d]).unwrap()}
    fn norm(cuts:&[Ratio])->BoxcarPlan{
        plan_continuous_boxcar_rational([[0,1],[1,1]],[[0,1],[1,2]],Some([1,1]),cuts,true).unwrap()
    }
    fn replay(p:&BoxcarPlan) {
        let d=p.design.as_ref().unwrap();
        for (j,path) in d.worst.paths.iter().enumerate() {
            assert_eq!(path.first(),Some(&[p.knots[0].clone(),p.values[0].clone()]));
            assert_eq!(path.last(),Some(&[p.knots.last().unwrap().clone(),p.values[1].clone()]));
            let rate=p.rate.as_ref().unwrap();
            for w in path.windows(2) {
                let dt=w[1][0].sub(&w[0][0]);
                assert!(dt>zero());
                assert!(abs(&w[1][1].sub(&w[0][1]))<=dt.mul(rate));
            }
            for point in &d.reports {assert!(path.contains(point));}
            assert_eq!(mean(path,&p.knots.last().unwrap().sub(&p.knots[0])),d.worst.bounds[j]);
        }
        let s=p.section_exact(d.reports.clone()).unwrap();
        assert_eq!(s.mean_range_cf(),p.attained_means_cf());
        assert_eq!(s.witness_paths_cf(),p.witness_paths_cf());
    }
    #[test]
    fn non_dyadic_cut_design_has_analytic_mean_and_reusable_common_witness() {
        for (cuts,w) in [
            (vec![],r(3,8)),(vec![[1,3]],r(31,144)),(vec![[2,3]],r(31,144)),
            (vec![[2,3],[1,3]],r(1,8)),(vec![[1,4]],r(1,4))
        ] {
            let p=norm(&cuts);assert_eq!(p.status(),"issued");
            assert_eq!(p.worst_width_cf(),Some(cf(&w)));
            assert_eq!(p.prior_mean_range_cf(),Some([cf(&r(1,16)),cf(&r(7,16))]));
            replay(&p);
        }
        assert_ne!(norm(&[]).prior_mean_range_cf().unwrap()[0],cf(&r(1,4)));
        // Equal *increments* per unsaturated cell, not a straight bridge.
        assert_eq!(norm(&[[1,3]]).common_reports_cf(),Some(vec![[cf(&r(1,3)),cf(&r(1,4))]]));
    }
    #[test]
    fn all_measured_values_condition_one_curve_not_the_worst_design_values() {
        let p=norm(&[[1,3],[2,3]]);
        let reports=[[[2,3],[1,6]],[[1,3],[0,1]]];
        let s=p.section_rational(&reports).unwrap();assert_eq!(s.status(),"conditioned");
        let support=s.support.unwrap();let observed_width=support.bounds[1].sub(&support.bounds[0]);
        assert_eq!(observed_width,r(7,72));
        assert!(observed_width<r(1,8));
        assert_eq!(p.worst_width_cf(),Some(cf(&r(1,8))));
        assert_eq!(p.section_rational(&reports[..1]).unwrap().status(),"missing_registered_point_reports");
        let mut bad=reports;bad[1][1]=[1,1];
        let impossible=p.section_rational(&bad).unwrap();
        assert_eq!(impossible.status(),"incompatible_point_reports");assert!(impossible.witness_paths_cf().is_none());
        assert!(p.section_rational(&[reports[0];2]).is_err());
        assert!(p.section_rational(&[[[3,4],[0,1]]]).is_err());
    }
    #[test]
    fn saturated_zero_rates_negative_displacement_and_translated_pins_are_retained() {
        for (end,z,rate,width) in [(2.,2.,0.,0.),(4.,2.,1.,0.),(0.,2.,1.,0.),(1.,2.,1.,0.375)] {
            let p=plan_continuous_boxcar([8.,10.],[z,end],Some(rate),&[9.],true).unwrap();
            assert_eq!(p.worst_width_cf(),Some(cf(&Rat::from_f64(width))));replay(&p);
            let s=p.section(&[[9.,z+(end-z)/2.]]).unwrap();
            assert_eq!(s.status(),"conditioned");
        }
        let flat=plan_continuous_boxcar([0.,1.],[3.,3.],Some(0.),&[0.5],true).unwrap();
        assert_eq!(flat.attained_means_cf().unwrap(),[cf(&r(3,1)),cf(&r(3,1))]);
        assert_eq!(flat.section(&[[0.5,3.125]]).unwrap().status(),"incompatible_point_reports");
        let no=plan_continuous_boxcar([0.,1.],[0.,1.],Some(0.),&[],true).unwrap();
        assert_eq!(no.status(),"incompatible_endpoint_offsets");assert!(no.worst_width_cf().is_none());
        // A very short first cell saturates and has coincident lower/upper paths.
        let p=norm(&[[1,16]]);
        assert_eq!(p.common_reports_cf(),Some(vec![[cf(&r(1,16)),cf(&r(1,16))]]));replay(&p);
    }
    #[test]
    fn validation_including_signed_zero_qualification_and_missing_hard_bound() {
        let go=|t,v,l,c:&[f64],q|plan_continuous_boxcar(t,v,l,c,q);
        assert!(go([1.,0.],[0.;2],Some(0.),&[],false).is_err());
        assert!(go([0.,1.],[0.;2],Some(-1.),&[],false).is_err());
        assert!(go([0.,1.],[0.;2],Some(1.),&[0.],false).is_err());
        assert!(go([0.,1.],[0.;2],Some(1.),&[0.5,0.5],true).is_err());
        assert!(go([0.,1.],[0.;2],Some(1.),&[f64::NAN],false).is_err());
        assert!(go([0.,1.],[0.;2],Some(1.),&[0.5;33],true).is_err());
        assert!(go([0.,1.],[f64::INFINITY,0.],Some(1.),&[],true).is_err());
        assert!(plan_continuous_boxcar_rational([[0,1],[1,1]],[[0,1];2],None,&[[1,0]],false).is_err());
        let hold=go([0.,1.],[0.;2],Some(0.),&[],false).unwrap();
        assert_eq!(hold.status(),"unqualified_boxcar");assert!(hold.prior_mean_range_cf().is_none());
        assert_eq!(hold.section(&[]).unwrap().status(),"unqualified_boxcar");
        assert_eq!(go([0.,1.],[0.;2],None,&[],true).unwrap().status(),"missing_rate_bound");
        assert_eq!(go([-0.,1.],[-0.;2],Some(-0.),&[],true).unwrap().worst_width_cf(),Some(cf(&zero())));
    }
    #[test]
    fn finite_exhaustive_report_vectors_match_exact_clipped_allocation() {
        // Brute force the two interior read values on an integer lattice in
        // sixths. With three integer-length cells and integer pins the true
        // equal-increment level has denominator 1,2,or 3, so this grid attains it.
        for lengths in [[1,2,3],[3,1,1],[2,2,2],[3,2,1]] {
            let n:i64=lengths.iter().sum();
            for delta in -n..=n {
                let p=plan_continuous_boxcar([0.,n as f64],[0.,delta as f64],Some(1.),
                    &[lengths[0] as f64,(lengths[0]+lengths[1]) as f64],true).unwrap();
                let mut best=None;
                for a in -6*lengths[0]..=6*lengths[0] {
                    for b in -6*lengths[1]..=6*lengths[1] {
                        let c=6*delta-a-b;
                        if c.abs()>6*lengths[2] {continue;}
                        let area_num=lengths.iter().map(|&l|36*l*l).sum::<i64>()-a*a-b*b-c*c;
                        best=Some(best.map_or(area_num,|v:i64|v.max(area_num)));
                    }
                }
                assert_eq!(p.worst_width_cf(),Some(cf(&r(best.unwrap(),72*n))));replay(&p);
            }
        }
    }
}
