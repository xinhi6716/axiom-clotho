//! Predict one terminal read from two achieved raw anchors on the same branch.
//!
//! Let the raw readings be (a,A), (b,B), in (current, terminal voltage) order,
//! V(I) = x(I) + r I + k I³, and x be the branch voltage parametrized by
//! achieved current. Both anchors and the future read use ONE unknown (r,k).
//! The interpolant of r I equals r I itself. Subtracting the raw endpoint
//! chord therefore gives, for a <= I <= b,
//!
//! V(I) = chord(A,B;I) + k (I-a)(I-b)(I+a+b) + c (I-a)(I-b)/2.
//!
//! Here c belongs to the independently given bounds on x'' by the interpolation
//! remainder. Every value in that band at a single I is attainable: a quadratic
//! x with constant curvature c matching the two de-embedded endpoints suffices.
//! The two raw endpoints alone do NOT establish a curvature or state model.
//! A linear local law is simply the [0,0] curvature case. This factorization
//! does not apply to an arbitrary unknown lead or to separate endpoint leads.
//!
//! Matched single/parallel controls from ONE size give a convex polygon of
//! feasible (r,k). Its k projection is an attained interval, never an
//! independent re-draw of the fixture used to determine x's endpoints.
//! We split where I+a+b changes sign and invert cubic inequalities exactly.
//! No held current enters issuance. The result is pointwise static support
//! within this registered current panel, not a dynamic trajectory, a joint
//! multi-query band, a hysteresis diagnosis, or measured-device validation.

use crate::iv_cubic_closed_support::{solve_closed, Support};
use crate::iv_forest_rational::Rat;
use crate::iv_square_folded_terminal::{FoldedKind, FoldedRelation, FoldedStatus};
use crate::iv_square_joint_exact_triplet::cf;
use crate::iv_square_lead_coupon::{fit_lead_coupon, LeadCoupon, LeadCouponKind, LeadCouponStatus};
use std::cmp::Ordering::{Greater, Less};

type Bracket = [Option<f64>; 2];
type Pt = [Rat; 2];
type Poly = [Rat; 4];

fn z() -> Rat { Rat::from_i64(0) }
fn two() -> Rat { Rat::from_i64(2) }
fn f(x: f64) -> Rat { Rat::from_f64(x) }
fn neg(x: &Rat) -> Rat { z().sub(x) }
fn valid(v: [f64; 2]) -> bool { v[0].is_finite() && v[1].is_finite() && v[0] <= v[1] }
fn cubic(x: &Rat) -> Rat { x.mul(x).mul(x) }
fn lead(p: &Pt, i: &Rat) -> Rat { p[0].mul(i).add(&p[1].mul(&cubic(i))) }
fn mix(a: &Rat, b: &Rat, t: &Rat) -> Rat { a.add(&t.mul(&b.sub(a))) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChordOrientation {
    /// x need only be a single-valued function of I; no injectivity claim.
    CurrentParametrized,
    /// Require a uniformly positive (or negative) derivative for the entire
    /// local family. An uncertified orientation yields HOLD, not exclusion.
    PositiveLocalDerivative,
    NegativeLocalDerivative,
}

#[derive(Clone, Debug)]
pub struct SharedChordModel {
    /// Two exact achieved readings [current, raw terminal voltage], ordered by
    /// increasing current, on one square side and the same qualified branch.
    pub anchors_iv: [[f64; 2]; 2],
    pub source_side: f64,
    pub training_side: f64,
    pub r_prior_ohm: [f64; 2],
    pub k_prior_v_per_a3: [f64; 2],
    pub training_controls: Vec<LeadCoupon>,
    /// Applies to actual path currents, including array TOTAL current.
    pub fixture_aperture_a: [f64; 2],
    pub local_curvature_v_per_a2: [f64; 2],
    pub orientation: ChordOrientation,
    /// Raw anchors, query, matched controls, hard bands, state, and stable
    /// common fixture/plane are independently qualified, not mere setpoints.
    pub common_setup_qualified: bool,
    /// Conditional on each feasible fixture and its endpoint values, the
    /// admitted family is the stated curvature class (in particular all its
    /// constant-curvature realizations); a generic outer prior is insufficient.
    pub curvature_family_qualified: bool,
    /// Within the displayed current panel, no other state or missing branch
    /// is a possible source for the queried terminal measurement.
    pub panel_exhaustive_for_query: bool,
}

#[derive(Clone, Debug)]
pub struct ChordComponent {
    pub kind: FoldedKind,
    /// Lower and upper directed neighbors of each exact current endpoint.
    pub lower_a: Bracket,
    pub upper_a: Bracket,
}

#[derive(Clone, Debug)]
struct Frozen {
    a: Rat, b: Rat, va: Rat, vb: Rat, slope: Rat, intercept: Rat,
    sum: Rat, prod: Rat, d: Rat,
    // Actual jointly admissible (r,k) vertices attaining min k and max k.
    ends: [Pt; 2],
    curvature: [Rat; 2],
    terminal: [Rat; 2],
}

impl Frozen {
    fn polynomial(&self, k: &Rat, c: &Rat) -> Poly {
        let h = c.div(&two());
        [self.intercept.add(&k.mul(&self.prod).mul(&self.sum)).add(&h.mul(&self.prod)),
         self.slope.sub(&k.mul(&self.d)).sub(&h.mul(&self.sum)), h, k.clone()]
    }

    // (polygon vertex index within ends, curvature endpoint index) for
    // minimum and maximum. On the closed panel (I-a)(I-b) <= 0.
    fn corners(&self, i: &Rat) -> [(usize, usize); 2] {
        if i.add(&self.sum).sign() == Less { [(0, 1), (1, 0)] }
        else { [(1, 1), (0, 0)] }
    }

    fn value(&self, i: &Rat, corner: (usize, usize)) -> Rat {
        let q = i.sub(&self.a).mul(&i.sub(&self.b));
        let (j, h) = corner;
        self.intercept.add(&self.slope.mul(i)).add(
            &q.mul(&self.ends[j][1].mul(&i.add(&self.sum)).add(&self.curvature[h].div(&two()))))
    }

    fn voltage_band(&self, i: &Rat) -> [Rat; 2] {
        self.corners(i).map(|corner| self.value(i, corner))
    }

    fn support(&self) -> Result<Support, String> {
        let switch = neg(&self.sum);
        let mut cuts = vec![self.a.clone()];
        if self.a < switch && switch < self.b { cuts.push(switch); }
        cuts.push(self.b.clone());
        let mut sets = Vec::new();
        for w in cuts.windows(2) {
            let corners = self.corners(&w[0].add(&w[1]).div(&two()));
            let [mut low, mut high] = corners.map(|(j,h)| self.polynomial(&self.ends[j][1], &self.curvature[h]));
            // max V(I) >= terminal[0] and min V(I) <= terminal[1].
            high[0] = high[0].sub(&self.terminal[0]);
            low = low.map(|v| neg(&v));
            low[0] = low[0].add(&self.terminal[1]);
            sets.push(solve_closed(&[high, low], &[w[0].clone(), w[1].clone()])?);
        }
        Ok(Support::union_all(sets))
    }
}

#[derive(Clone, Debug)]
pub struct ChordWitness {
    pub r_ohm: Bracket,
    pub k_v_per_a3: Bracket,
    pub constant_local_curvature_v_per_a2: Bracket,
    pub local_v: Bracket,
    pub achieved_terminal_v: Bracket,
    exact: [Rat; 5],
}
impl ChordWitness {
    /// Signed exact continued fractions: r, k, realized constant curvature,
    /// local V(I), achieved terminal V(I), in that order.
    pub fn exact_cf(&self) -> [(bool, Vec<String>); 5] {
        std::array::from_fn(|j| cf(&self.exact[j]))
    }
}

#[derive(Clone, Debug)]
pub struct SharedChordForecast {
    pub status: FoldedStatus,
    pub reason: &'static str,
    pub components: Vec<ChordComponent>,
    pub fixture_vertex_count: usize,
    /// Directed displays of global min/max x' over the full curvature family
    /// and same calibrated fixture polygon. None if a forecast was not issued.
    pub local_derivative_v_per_a: Option<[Bracket; 2]>,
    aperture: [f64; 2],
    frozen: Option<Frozen>,
    exact: Support,
}
impl SharedChordForecast {
    fn hold(aperture: [f64; 2], reason: &'static str) -> Self {
        Self {status: FoldedStatus::Hold, reason, components: vec![], fixture_vertex_count: 0,
              local_derivative_v_per_a: None, aperture, frozen: None, exact: Support::empty()}
    }

    /// Whole closed observed-current band vs exact preissued components.
    /// Any observation extending outside the registered panel is not scored.
    pub fn score_current(&self, observed_a: [f64; 2]) -> Result<FoldedRelation, String> {
        if !valid(observed_a) { return Err("finite ordered observed-current band required".into()); }
        if self.frozen.is_none() || observed_a[0] < self.aperture[0] || observed_a[1] > self.aperture[1] {
            return Ok(FoldedRelation::NoPrediction);
        }
        Ok(if self.exact.intersects(&observed_a.map(f))? { FoldedRelation::IntersectsStaticSupport }
           else { FoldedRelation::Disjoint })
    }

    /// Sharp attainable raw voltage at this current, not conditioned on
    /// its falling inside the issued voltage query. Never extrapolates.
    pub fn voltage_bounds_at(&self, current_a: f64) -> Result<Option<[Bracket; 2]>, String> {
        if !current_a.is_finite() { return Err("finite current required".into()); }
        let Some(s) = &self.frozen else { return Ok(None); };
        if current_a < self.aperture[0] || current_a > self.aperture[1] { return Ok(None); }
        Ok(Some(s.voltage_band(&f(current_a)).map(|x| x.bracket())))
    }

    /// Construct a single realization at a post-issue point: the very same
    /// fixture at both anchors and the queried current, with one quadratic
    /// local law joining its de-embedded anchors. A different read can need
    /// a different witness; combining witnesses does not predict a sweep.
    pub fn witness_at(&self, current_a: f64) -> Result<Option<ChordWitness>, String> {
        if !current_a.is_finite() { return Err("finite current required".into()); }
        let Some(s) = &self.frozen else { return Ok(None); };
        if current_a < self.aperture[0] || current_a > self.aperture[1] { return Ok(None); }
        let i = f(current_a);
        let [lo, hi] = s.voltage_band(&i);
        let v = lo.clone().max(s.terminal[0].clone());
        if v > hi || v > s.terminal[1] { return Ok(None); }
        let t = if lo == hi { z() } else { v.sub(&lo).div(&hi.sub(&lo)) };
        let [(j,c),(l,e)] = s.corners(&i);
        let p: Pt = std::array::from_fn(|d| mix(&s.ends[j][d], &s.ends[l][d], &t));
        let c = mix(&s.curvature[c], &s.curvature[e], &t);
        let x = mix(&s.va.sub(&lead(&p, &s.a)), &s.vb.sub(&lead(&p, &s.b)),
                    &i.sub(&s.a).div(&s.b.sub(&s.a)))
            .add(&c.mul(&i.sub(&s.a)).mul(&i.sub(&s.b)).div(&two()));
        debug_assert_eq!(x.add(&lead(&p,&i)), v);
        Ok(Some(ChordWitness {r_ohm:p[0].bracket(), k_v_per_a3:p[1].bracket(),
            constant_local_curvature_v_per_a2:c.bracket(), local_v:x.bracket(),
            achieved_terminal_v:v.bracket(), exact:[p[0].clone(),p[1].clone(),c,x,v]}))
    }
}

/// Issue a static forecast for one fixed achieved voltage (equal endpoints)
/// or an independently admissible achieved band. No held current is accepted.
pub fn predict_shared_chord_terminal_current(
    model: &SharedChordModel, terminal_v: [f64; 2],
) -> Result<SharedChordForecast, String> {
    let [[a,va],[b,vb]] = model.anchors_iv;
    let domain = [a,b];
    if !valid(domain) || a == b || !va.is_finite() || !vb.is_finite() ||
        !valid(terminal_v) || !valid(model.local_curvature_v_per_a2) || !valid(model.fixture_aperture_a) ||
        !valid(model.r_prior_ohm) || model.r_prior_ohm[0] < 0. ||
        !valid(model.k_prior_v_per_a3) || model.k_prior_v_per_a3[0] < 0. ||
        !model.source_side.is_finite() || model.source_side <= 0. ||
        !model.training_side.is_finite() || model.training_side <= 0. {
        return Err("finite ordered bands, two increasing achieved currents, positive sides and nonnegative fixture priors required".into());
    }
    let hold = |s| Ok(SharedChordForecast::hold(domain, s));
    if !model.common_setup_qualified { return hold("raw_anchors_controls_state_or_plane_unqualified"); }
    if !model.curvature_family_qualified { return hold("local_curvature_family_not_independently_qualified"); }
    if !model.panel_exhaustive_for_query { return hold("current_panel_not_exhaustive_for_query"); }
    if model.source_side != model.training_side { return hold("second_size_reserved_for_validation"); }
    if model.training_controls.is_empty() { return hold("no_same_size_fixture_training_controls"); }
    if a < model.fixture_aperture_a[0] || b > model.fixture_aperture_a[1] {
        return hold("raw_anchor_outside_fixture_aperture");
    }
    let window = model.fixture_aperture_a.map(f);
    for row in &model.training_controls {
        match row.kind {
            LeadCouponKind::MetalShort => return hold("metal_short_reserved_for_validation"),
            LeadCouponKind::Parallel {copies, side} => {
                if !valid(row.current_a) || !valid(row.voltage_v) || copies < 2 || !side.is_finite() || side <= 0. {
                    return Err("invalid same-size matched control".into());
                }
                if side != model.training_side { return hold("second_size_reserved_for_validation"); }
                let m = Rat::from_i64(i64::from(copies));
                let [lo,hi] = row.current_a.map(f);
                if lo < window[0] || hi > window[1] || lo.mul(&m) < window[0] || hi.mul(&m) > window[1] {
                    return hold("single_or_total_control_current_outside_fixture_aperture");
                }
            }
        }
    }
    let fit = fit_lead_coupon(model.r_prior_ohm, model.k_prior_v_per_a3, &model.training_controls, true)?;
    match fit.status {
        LeadCouponStatus::Unqualified => return hold("fixture_control_not_qualified"),
        LeadCouponStatus::Incompatible => return hold("training_controls_incompatible"),
        LeadCouponStatus::Feasible => (),
    }
    let vertices = fit.exact_vertices();
    let (Some(first), Some(last)) = (vertices.iter().min_by_key(|p| &p[1]), vertices.iter().max_by_key(|p| &p[1]))
        else { return Err("feasible calibration has no attained vertex".into()); };
    let [a,b] = domain.map(f);
    let [va,vb] = [va,vb].map(f);
    let dx = b.sub(&a);
    let slope = vb.sub(&va).div(&dx);
    let prod = a.mul(&b);
    let d = a.mul(&a).add(&prod).add(&b.mul(&b)); // secant of I^3
    let curvature = model.local_curvature_v_per_a2.map(f);
    // Distance from x'(I) to the secant is <= max|x''| * (b-a)/2:
    // x' minus its integral average is an integral against a triangular
    // signed kernel. Its absolute mass is largest at an endpoint. Each
    // global extremum is attained there by a constant extreme curvature.
    let m = curvature[0].clone().max(neg(&curvature[0])).max(curvature[1].clone()).max(neg(&curvature[1]));
    let half_pad = dx.mul(&m).div(&two());
    let secant = |p: &Pt| slope.sub(&p[0]).sub(&d.mul(&p[1]));
    let bounds = [vertices.iter().map(secant).min().unwrap().sub(&half_pad),
                  vertices.iter().map(secant).max().unwrap().add(&half_pad)];
    match model.orientation {
        ChordOrientation::PositiveLocalDerivative if bounds[0].sign() != Greater =>
            return hold("uniformly_positive_local_derivative_not_certified"),
        ChordOrientation::NegativeLocalDerivative if bounds[1].sign() != Less =>
            return hold("uniformly_negative_local_derivative_not_certified"),
        _ => (),
    }
    let s = Frozen {intercept:va.sub(&slope.mul(&a)), sum:a.add(&b), prod, d,
                    a,b,va,vb,slope, ends:[first.clone(), last.clone()], curvature,
                    terminal:terminal_v.map(f)};
    let exact = s.support()?;
    let components: Vec<_> = exact.components().iter().map(|p| ChordComponent {
        kind: if p.is_point() {FoldedKind::Point} else {FoldedKind::Interval},
        lower_a:p.lower.bracket(), upper_a:p.upper.bracket(),
    }).collect();
    let (status,reason) = if components.is_empty() {
        (FoldedStatus::NoStaticSolution, "no_raw_chord_solution_in_registered_current_panel")
    } else { (FoldedStatus::StaticSupport, "sharp_same_fixture_raw_chord_support") };
    Ok(SharedChordForecast {status,reason,components,fixture_vertex_count:vertices.len(),
        local_derivative_v_per_a:Some(bounds.map(|x|x.bracket())), aperture:domain,
        frozen:Some(s), exact})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q(n: i64, d: i64) -> Rat { Rat::from_i64(n).div(&Rat::from_i64(d)) }
    fn control(i: f64, v: [f64; 2]) -> LeadCoupon {
        LeadCoupon {id:"one_training_side".into(),kind:LeadCouponKind::Parallel{copies:2,side:1.},
                    current_a:[i;2],voltage_v:v,qualified:true}
    }
    fn primary() -> SharedChordModel {
        // r + (63/64) k = 79/128. Both anchors share that same fixture.
        SharedChordModel {anchors_iv:[[0.,3.],[2.,21./4.]],source_side:1.,training_side:1.,
            r_prior_ohm:[0.,1.],k_prior_v_per_a3:[3./8.,5./8.],
            training_controls:vec![control(3./8.,[237./1024.;2])],fixture_aperture_a:[-4.,4.],
            local_curvature_v_per_a2:[0.;2],orientation:ChordOrientation::NegativeLocalDerivative,
            common_setup_qualified:true,curvature_family_qualified:true,panel_exhaustive_for_query:true}
    }
    fn issue(m:&SharedChordModel, v:[f64;2]) -> SharedChordForecast {
        predict_shared_chord_terminal_current(m,v).unwrap()
    }
    // Independent forward expression: use a parameter pair to convert both
    // raw anchors to local voltage, interpolate there, and use a second
    // named pair to convert back into the raw terminal plane. Equality of
    // those pairs is exactly the condition the naive cross silently drops.
    fn raw(m:&SharedChordModel, input:&Pt, output:&Pt, i:&Rat, c:&Rat) -> Rat {
        let [[a,va],[b,vb]]=m.anchors_iv.map(|p|p.map(f));
        let xa=va.sub(&lead(input,&a));
        let xb=vb.sub(&lead(input,&b));
        xa.mul(&b.sub(i)).add(&xb.mul(&i.sub(&a))).div(&b.sub(&a))
          .add(&i.sub(&a).mul(&i.sub(&b)).mul(c).div(&two())).add(&lead(output,i))
    }

    #[test]
    fn redeembedding_with_an_independent_fixture_accepts_an_impossible_read() {
        let mut m=primary();
        let i=q(7,4);
        let vertices=[[q(127,512),q(3,8)],[q(1,512),q(5,8)]];
        for (c,lo,hi,wronglo,wronghi) in [
            (0.,q(2019,512),q(2229,512),q(3107,1024),q(5389,1024)),
            (0.5,q(1963,512),q(2285,512),q(2995,1024),q(5501,1024))
        ] {
            m.local_curvature_v_per_a2=[-c,c];
            let out=issue(&m,[3.5;2]);
            assert_eq!(out.fixture_vertex_count,2);
            assert_eq!(out.voltage_bounds_at(1.75).unwrap(),Some([lo.bracket(),hi.bracket()]));
            assert_eq!(out.score_current([1.75;2]).unwrap(),FoldedRelation::Disjoint);
            assert!(out.witness_at(1.75).unwrap().is_none());
            let mut crossed=vec![];
            for p in &vertices {for s in &vertices {for e in [-c,c] {crossed.push(raw(&m,p,s,&i,&f(e)));}}}
            assert_eq!((crossed.iter().min(),crossed.iter().max()),(Some(&wronglo),Some(&wronghi)));
            assert!(wronglo < f(3.5) && f(3.5) < wronghi);
            assert_eq!(out.local_derivative_v_per_a,Some([
                q(-705,512).sub(&f(c)).bracket(),q(-319,512).add(&f(c)).bracket()]));
        }
        m.local_curvature_v_per_a2=[0.;2];
        let out=issue(&m,[33./8.;2]);
        let w=out.witness_at(1.75).unwrap().unwrap();
        assert_eq!(out.score_current([1.75;2]).unwrap(),FoldedRelation::IntersectsStaticSupport);
        let [r,k,c,x,v]=w.exact.clone();
        assert_eq!(k,q(18,35));assert_eq!(r.add(&q(63,64).mul(&k)),q(79,128));
        assert_eq!(w.exact_cf()[1],cf(&q(18,35)));assert_eq!(c,z());
        assert_eq!(v,q(33,8));assert_eq!(x.add(&lead(&[r,k],&i)),v);
    }

    #[test]
    fn signed_anchor_fold_exact_holes_tangencies_and_nonrepresentable_roots() {
        let mut m=primary();
        m.anchors_iv=[[-2.,-2.],[2.,2.]]; // V = I^3 - 3I.
        m.r_prior_ohm=[0.;2];m.k_prior_v_per_a3=[1.;2];m.training_controls=vec![control(0.25,[7./64.;2])];
        let p=issue(&m,[0.;2]);
        assert_eq!(p.components.len(),3);
        assert!(p.components.iter().all(|c| c.kind==FoldedKind::Point));
        assert!(p.witness_at(0.).unwrap().is_some());
        for j in [0,2] {
            let e=p.components[j].lower_a;
            let (l,h)=(e[0].unwrap(),e[1].unwrap());
            assert!(l<h);
            assert_eq!(p.score_current([l,h]).unwrap(),FoldedRelation::IntersectsStaticSupport);
            assert_eq!(p.score_current([l,l]).unwrap(),FoldedRelation::Disjoint);
            assert_eq!(p.score_current([h,h]).unwrap(),FoldedRelation::Disjoint);
        }
        assert_eq!(p.score_current([0.25,1.5]).unwrap(),FoldedRelation::Disjoint);
        assert_eq!(p.score_current([-3.,0.]).unwrap(),FoldedRelation::NoPrediction);
        let p=issue(&m,[-2.;2]);
        assert_eq!(p.components.len(),2);
        assert!(p.witness_at(-2.).unwrap().is_some() && p.witness_at(1.).unwrap().is_some());
        assert_eq!(p.score_current([1.000001,1.01]).unwrap(),FoldedRelation::Disjoint);
        assert_eq!(issue(&m,[3.;2]).status,FoldedStatus::NoStaticSolution);
    }

    #[test]
    fn projections_include_both_sides_of_k_sign_switch_and_exact_coupon_projection() {
        // 0 <= r/2 + 7k/8 <= 1/2 in the unit square: vertices
        // (0,0),(1,0),(0,4/7). A k-only shortcut using its prior is wrong.
        let mut m=primary();
        m.anchors_iv=[[-2.,0.],[1.5,0.]];m.orientation=ChordOrientation::CurrentParametrized;
        m.r_prior_ohm=[0.,1.];m.k_prior_v_per_a3=[0.,1.];m.training_controls=vec![control(0.5,[0.,0.5])];
        let p=issue(&m,[0.;2]);
        assert_eq!(p.fixture_vertex_count,3);
        // At I=+1/2 the raw cubic remainder vanishes for EVERY fixture.
        assert_eq!(p.voltage_bounds_at(0.5).unwrap(),Some([z().bracket(),z().bracket()]));
        assert_eq!(p.voltage_bounds_at(0.).unwrap(),Some([z().bracket(),q(6,7).bracket()]));
        assert_eq!(p.voltage_bounds_at(1.).unwrap(),Some([q(-3,7).bracket(),z().bracket()]));
        assert_eq!(p.components.len(),1); // k=0 yields zero over entire panel.
        assert_eq!(p.components[0].kind,FoldedKind::Interval);
        let t=issue(&m,[0.75;2]);assert!(t.witness_at(0.).unwrap().is_some());
        assert!(t.witness_at(1.).unwrap().is_none());
        // Tightening only permissible R can restrict K through the calibration.
        m.r_prior_ohm=[1.;2];let p=issue(&m,[0.75;2]);
        assert_eq!(p.fixture_vertex_count,1);assert_eq!(p.status,FoldedStatus::NoStaticSolution);
    }

    #[test]
    fn prerequisites_and_total_current_guard_distinguish_hold_from_disjoint() {
        let m=primary();
        let check=|x:SharedChordModel,reason| {
            let p=issue(&x,[4.;2]);assert_eq!((p.status,p.reason),(FoldedStatus::Hold,reason));
            assert_eq!(p.score_current([1.;2]).unwrap(),FoldedRelation::NoPrediction);
            assert!(p.witness_at(1.).unwrap().is_none());
        };
        let mut x=m.clone();x.curvature_family_qualified=false;check(x,"local_curvature_family_not_independently_qualified");
        let mut x=m.clone();x.common_setup_qualified=false;check(x,"raw_anchors_controls_state_or_plane_unqualified");
        let mut x=m.clone();x.panel_exhaustive_for_query=false;check(x,"current_panel_not_exhaustive_for_query");
        let mut x=m.clone();x.orientation=ChordOrientation::PositiveLocalDerivative;
        check(x,"uniformly_positive_local_derivative_not_certified");
        let mut x=m.clone();x.local_curvature_v_per_a2=[-319./512.,319./512.];
        check(x,"uniformly_negative_local_derivative_not_certified"); // equality is not strict.
        let mut x=m.clone();x.training_controls.clear();check(x,"no_same_size_fixture_training_controls");
        let mut x=m.clone();x.training_controls[0].qualified=false;check(x,"fixture_control_not_qualified");
        let mut x=m.clone();x.training_controls[0].voltage_v=[3.;2];check(x,"training_controls_incompatible");
        let mut x=m.clone();x.training_controls[0].kind=LeadCouponKind::MetalShort;check(x,"metal_short_reserved_for_validation");
        let mut x=m.clone();x.source_side=2.;check(x,"second_size_reserved_for_validation");
        let mut x=m.clone();x.training_controls[0].kind=LeadCouponKind::Parallel{copies:2,side:2.};
        check(x,"second_size_reserved_for_validation");
        let mut x=m.clone();x.training_controls[0].current_a=[-3.;2];
        check(x,"single_or_total_control_current_outside_fixture_aperture"); // m*i=-6, not -3.
        let mut x=m.clone();x.fixture_aperture_a=[0.,1.];check(x,"raw_anchor_outside_fixture_aperture");
        let mut x=m.clone();x.anchors_iv[1][0]=0.;assert!(predict_shared_chord_terminal_current(&x,[1.;2]).is_err());
        let mut x=m.clone();x.training_controls[0].current_a=[f64::NAN;2];
        assert!(predict_shared_chord_terminal_current(&x,[1.;2]).is_err());
        assert!(predict_shared_chord_terminal_current(&m,[1.,-1.]).is_err());
        let ok=issue(&m,[1.;2]);assert!(ok.voltage_bounds_at(f64::NAN).is_err());
        assert!(ok.witness_at(f64::INFINITY).is_err());assert!(ok.score_current([1.,0.]).is_err());
    }

    #[test]
    fn independent_original_anchor_oracle_signed_curvature_all_corners_and_attained_witnesses() {
        let mut m=primary();
        m.r_prior_ohm=[0.,1.];m.k_prior_v_per_a3=[0.,1.];m.training_controls=vec![control(0.5,[0.,0.5])];
        m.orientation=ChordOrientation::CurrentParametrized;
        let vertices=[[z(),z()],[q(1,1),z()],[z(),q(4,7)]];
        let mut total=0;let mut hits=0;
        for s in 0..36 {
            let a=-2.+(s%5) as f64/4.;let b=1.+(s%3) as f64/4.;
            m.anchors_iv=[[a,((7*s)%19) as f64/4.-2.],[b,((3*s+5)%19) as f64/4.-2.]];
            let c=((s*5)%11) as f64/4.-1.25;m.local_curvature_v_per_a2=[c,c+(s%5) as f64/4.];
            let v=(s%7) as f64/4.-1.;let vs=[v,v+(s%4) as f64/4.];
            let p=issue(&m,vs);
            assert_ne!(p.status,FoldedStatus::Hold);
            for j in (a*16.) as i32..=(b*16.) as i32 {
                let amp=j as f64/16.;let i=f(amp);
                // Do not use the factorization, sign split, roots or the
                // production coupon fitter for this independent oracle.
                let mut values=vec![];
                for vtx in &vertices {for cv in m.local_curvature_v_per_a2 {
                    values.push(raw(&m,vtx,vtx,&i,&f(cv)));
                }}
                let (l,h)=(values.iter().min().unwrap(),values.iter().max().unwrap());
                assert_eq!(p.voltage_bounds_at(amp).unwrap(),Some([l.bracket(),h.bracket()]));
                let want=*l<=f(vs[1]) && f(vs[0])<=*h;
                assert_eq!(p.score_current([amp;2]).unwrap()==FoldedRelation::IntersectsStaticSupport,want,
                          "source {s}, current {amp}");
                let w=p.witness_at(amp).unwrap();assert_eq!(w.is_some(),want);
                if let Some(w)=w {
                    let [r,k,c,x,v]=w.exact;
                    assert!(z()<=r && z()<=k && r.add(&q(7,4).mul(&k))<=q(1,1));
                    assert!(c>=f(m.local_curvature_v_per_a2[0])&&c<=f(m.local_curvature_v_per_a2[1]));
                    assert!(v>=f(vs[0])&&v<=f(vs[1]));
                    let par=[r,k];assert_eq!(x.add(&lead(&par,&i)),v);assert_eq!(raw(&m,&par,&par,&i,&c),v);
                    hits+=1;
                }
                total+=1;
            }
        }
        assert!(total>1500 && hits>50 && hits<total);
    }

    #[test]
    fn nonconstant_curvature_realizations_are_preserved_without_claiming_a_single_quadratic_sweep() {
        let mut m=primary();m.orientation=ChordOrientation::CurrentParametrized;
        m.r_prior_ohm=[0.,1.];m.k_prior_v_per_a3=[0.,1.];
        for s in 0..12 {
            let r=(s%3) as f64/8.;let k=(s%4) as f64/8.;
            let c=((3*s)%7) as f64/8.-0.5;let d=(s%5) as f64/32.-1./16.;
            // A cubic local curve x with genuinely varying curvature
            // 2c+6dI; geometry and entire observed terminal curve are dyadic.
            let vt=|i:f64| 0.25+(r-1.5)*i+c*i*i+(d+k)*i*i*i;
            m.anchors_iv=[[-1.,vt(-1.)],[2.,vt(2.)]];
            let endpoints=[2.*c-6.*d,2.*c+12.*d];
            m.local_curvature_v_per_a2=[endpoints[0].min(endpoints[1]),endpoints[0].max(endpoints[1])];
            m.training_controls=vec![control(0.5,[r/2.+7.*k/8.;2])];
            for j in -4..=8 {
                let i=j as f64/4.;let p=issue(&m,[vt(i);2]);
                assert_eq!(p.score_current([i;2]).unwrap(),FoldedRelation::IntersectsStaticSupport);
                assert!(p.witness_at(i).unwrap().is_some());
            }
        }
    }
}
