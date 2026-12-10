//! How far is a delayed second-size/SHORT packet from *one* trained cubic fixture?
//!
//! Issue from a single raw 1×/m training pair only. At an actually matched
//! per-cell current j, each pair obeys V_single=X+H(j), V_array=X+H(mj),
//! H(i)=r i+k i³, r,k>=0. The two sizes have their OWN unrestricted local
//! voltages; the corrected, independent SHORT is H(h). These are five raw
//! scalar voltage bands on the same qualified sense plane and fixture; the
//! two arrays need not have the same count or sign of attained current.
//! Data from nominal current sharing, a different route/state, or an
//! uncorrected metal/lead are not evidence for this model.
//!
//! Reuses the issued exact joint polygon and original closed-band decision in
//! `iv_square_held_standards_joint`. Additionally computes the unique linear
//! identity between contrasts C (train), D (held) and S (SHORT) in rank two.
//! A line identity alone does NOT impose the nonnegative fixture cone.
//!
//! After scoring, the optional result δ* is a *diagnostic*, not a revised
//! forecast: the smallest additive half-width in volts added to EACH of the
//! five original intervals that admits the entire packet. Expanding a raw
//! single and array by δ expands their contrast by 2δ; the corrected SHORT
//! expands by δ. This is not a confidence level, a recommendation to relax
//! the instrument tolerance, or proof of a particular fault. A concrete raw
//! witness AND a nonnegative dual certificate name the attainable optimum.
//! All computations are exact on finite binary64 inputs; directed numeric
//! displays are not used to decide membership.

use crate::iv_forest_rational::Rat;
use crate::iv_square_held_standards_joint::{
    issue_held_standards, HeldStandardsDesign, HeldStandardsForecast, HeldStandardsObserved,
    JointStandardsRelation, JointStandardsScore, ParallelCalibration, ParallelRegistration,
    StandardsStatus,
};
use crate::iv_square_joint_exact_triplet::cf;

type Q2 = [Rat; 2];
type Q3 = [Rat; 3];
/// Sign and the binary integer coefficients of a canonical continued fraction.
pub type RawJointExact = (bool, Vec<String>);
/// Adjacent directed binary64 neighbors; an outward overflow neighbor is None.
pub type RawJointBracket = [Option<f64>; 2];

fn n(x: i64) -> Rat { Rat::from_i64(x) }
fn f(x: f64) -> Rat { Rat::from_f64(x) }
fn neg(x: &Rat) -> Rat { n(0).sub(x) }
fn row(i: f64) -> Q2 {
    let x = f(i);
    let x3 = x.mul(&x).mul(&x);
    [x, x3]
}
fn delta(r: &ParallelRegistration) -> Q2 {
    let a = row(r.single_current_a);
    let b = row(r.array_total_a);
    [b[0].sub(&a[0]), b[1].sub(&a[1])]
}
fn det2(a: &Q2, b: &Q2) -> Rat { a[0].mul(&b[1]).sub(&a[1].mul(&b[0])) }
fn dot3(a: &Q3, b: &Q3) -> Rat { a[0].mul(&b[0]).add(&a[1].mul(&b[1])).add(&a[2].mul(&b[2])) }
fn cross3(a: &Q3, b: &Q3) -> Q3 {
    std::array::from_fn(|i| {
        let j = (i+1)%3;
        let k = (i+2)%3;
        a[j].mul(&b[k]).sub(&a[k].mul(&b[j]))
    })
}
fn contrast(c: &ParallelCalibration) -> Q2 {
    // Never subtract two raw floating-point endpoints before exact conversion.
    [f(c.array_terminal_v[0]).sub(&f(c.single_terminal_v[1])),
     f(c.array_terminal_v[1]).sub(&f(c.single_terminal_v[0]))]
}

#[derive(Clone, Debug)]
pub struct RawJointForecast {
    /// The original trained set, marginals, joint vertices and qualification.
    standards: HeldStandardsForecast,
    training: ParallelCalibration,
    design: HeldStandardsDesign,
    rows: Option<[Q2; 3]>,
}

#[derive(Clone, Debug)]
pub struct RawJointScore {
    /// Frozen original-band result, NEVER replaced by a relaxed verdict.
    pub original: JointStandardsScore,
    pub repair: Option<RawJointRepair>,
}

/// Proof of the global minimum relaxation of all five raw voltage bands.
#[derive(Clone, Debug)]
pub struct RawJointRepair {
    epsilon: Rat,
    point: [Rat; 9],
    dual: [Rat; 9],
}

impl RawJointRepair {
    pub fn epsilon_v(&self) -> RawJointBracket { self.epsilon.bracket() }
    pub fn epsilon_cf(&self) -> RawJointExact { cf(&self.epsilon) }
    /// [r,k,train-local,held-local,train-single,train-array,held-single,held-array,SHORT].
    pub fn witness_cf(&self) -> [RawJointExact; 9] { std::array::from_fn(|i| cf(&self.point[i])) }
    pub fn witness_v(&self) -> [RawJointBracket; 9] { std::array::from_fn(|i| self.point[i].bracket()) }
    /// Nonnegative multipliers λ in fixed order: lower/upper C, lower/upper D,
    /// lower/upper S, r>=0, k>=0, δ>=0. Each row is a·(r,k,δ)<=b.
    /// λA=(0,0,-1), so -λb=δ* is a lower bound for every possible witness.
    pub fn dual_cf(&self) -> [RawJointExact; 9] { std::array::from_fn(|i| cf(&self.dual[i])) }
    /// Closed decision at a caller-chosen nonnegative finite voltage tolerance:
    /// no outward rounding of δ* to a binary64 threshold.
    pub fn within_added_halfwidth(&self, extra_v: f64) -> Result<bool,String> {
        if !extra_v.is_finite() || extra_v < 0. {
            return Err("added raw voltage half-width must be nonnegative and finite".into());
        }
        Ok(self.epsilon <= f(extra_v))
    }
}

/// No held voltage is an argument. Structural rank is distinct from
/// information content of a particular zero-width or degenerate training set.
pub fn issue_raw_joint(
    training: &ParallelCalibration, design: &HeldStandardsDesign, common_fixture_qualified: bool,
) -> Result<RawJointForecast, String> {
    let standards = issue_held_standards(std::slice::from_ref(training), design, common_fixture_qualified)?;
    let rows = (standards.status == StandardsStatus::Issued).then(|| [
        delta(&training.registration), delta(&design.second), row(design.short.total_current_a)
    ]);
    Ok(RawJointForecast { standards, training: training.clone(), design: design.clone(), rows })
}

impl RawJointForecast {
    /// Read-only access to the unchanged training-only polygon and its support.
    pub fn standards(&self) -> &HeldStandardsForecast { &self.standards }
    fn minors(&self) -> Option<Q3> {
        let [c,d,s] = self.rows.as_ref()?;
        Some([det2(c,d),det2(c,s),det2(d,s)])
    }
    /// Unissued designs report rank zero; an issued single nonzero train row
    /// guarantees at least rank one. Rank two does not guarantee both held
    /// channels are informative beyond training: inspect the pairwise minors.
    pub fn design_rank(&self) -> usize {
        self.minors().map_or(0, |ms| if ms.iter().any(|v| v != &n(0)) { 2 } else { 1 })
    }
    /// det(C,D), det(C,S), det(D,S), using raw unnormalized rows.
    pub fn design_minors_cf(&self) -> Option<[RawJointExact; 3]> { let m = self.minors()?; Some(std::array::from_fn(|i| cf(&m[i]))) }
    /// Coefficients on [C,D,S] giving an exact identity, normalized to make
    /// its first nonzero entry one. None for a non-issued or rank-one design
    /// (a rank-one design has TWO identities, not this unique rank-two one).
    pub fn design_relation_cf(&self) -> Option<[RawJointExact; 3]> {
        let [cd,cs,ds] = self.minors()?;
        let a = [ds, neg(&cs), cd];
        let scale = a.iter().find(|x| **x != n(0))?;
        Some(std::array::from_fn(|i| cf(&a[i].div(scale))))
    }
    /// Check registration and the ORIGINAL frozen hard bands first. Report an
    /// all-raw minimum change only for an issued, qualified prediction. Both
    /// sizes' source ordinates are reconstructed rather than conflated.
    pub fn score_raw(&self, held: &HeldStandardsObserved) -> Result<RawJointScore,String> {
        let original = self.standards.score_joint(held)?;
        if original.relation == JointStandardsRelation::NoPrediction {
            return Ok(RawJointScore { original, repair: None });
        }
        let rows = self.rows.as_ref().ok_or("missing issued prediction rows")?;
        let spans = [contrast(&self.training), contrast(&held.second), held.corrected_short_v.map(f)];
        let faces = faces(rows, &spans);
        let (p,dual) = solve(&faces).ok_or("failed to certify the five-raw-band optimum")?;
        let [r,k,e] = p;
        let a = raw_witness(&self.training, &r, &k, &e)?;
        let b = raw_witness(&held.second, &r, &k, &e)?;
        let s = value(self.design.short.total_current_a, &r, &k);
        if s < spans[2][0].sub(&e) || s > spans[2][1].add(&e) {
            return Err("corrected SHORT outside attained certificate".into());
        }
        if (e == n(0)) != (original.relation == JointStandardsRelation::JointlyCompatible) {
            return Err("original joint verdict and certified zero-distance decision disagree".into());
        }
        let [u,one,array] = a;
        let [w,two,more] = b;
        let repair = RawJointRepair { epsilon:e, point:[r,k,u,w,one,array,two,more,s], dual };
        Ok(RawJointScore { original, repair: Some(repair) })
    }
}

fn value(i: f64, r: &Rat, k: &Rat) -> Rat {
    let q = row(i);
    q[0].mul(r).add(&q[1].mul(k))
}
fn raw_witness(c: &ParallelCalibration,r: &Rat,k: &Rat,e: &Rat) -> Result<Q3,String> {
    let a = value(c.registration.single_current_a,r,k);
    let b = value(c.registration.array_total_a,r,k);
    let lo = f(c.single_terminal_v[0]).sub(e).sub(&a).max(f(c.array_terminal_v[0]).sub(e).sub(&b));
    let hi = f(c.single_terminal_v[1]).add(e).sub(&a).min(f(c.array_terminal_v[1]).add(e).sub(&b));
    if hi < lo { return Err("raw common local voltage fails certificate".into()); }
    Ok([lo.clone(),lo.add(&a),lo.add(&b)])
}

#[derive(Clone)]
struct Face { a:Q3, b:Rat }
fn faces(rows:&[Q2;3], spans:&[Q2;3]) -> [Face;9] {
    std::array::from_fn(|i| {
        if i < 6 {
            let j = i/2;
            let w = n(if j < 2 { -2 } else { -1 });
            let [a,b] = &rows[j];
            if i%2 == 0 {
                Face { a:[neg(a),neg(b),w], b:neg(&spans[j][0]) }
            } else {
                Face { a:[a.clone(),b.clone(),w], b:spans[j][1].clone() }
            }
        } else {
            Face { a: std::array::from_fn(|j| n(if j == i-6 { -1 } else { 0 })), b:n(0) }
        }
    })
}

/// Rank-three active basis with an exact feasible primal and nonnegative dual.
/// Feasible for finite intervals by setting r=k=0 and choosing δ large.
/// The ≥0 orthant makes the polyhedron pointed; its finite lower bound is
/// attained on a face with a vertex. There, -e_δ is in the positive cone of
/// active normals; a (possibly degenerate) three-row basis suffices.
fn solve(fs: &[Face;9]) -> Option<(Q3,[Rat;9])> {
    for i in 0..fs.len()-2 {
        for j in i+1..fs.len()-1 {
            for k in j+1..fs.len() {
                let idx = [i,j,k];
                let co = [cross3(&fs[j].a,&fs[k].a), cross3(&fs[k].a,&fs[i].a), cross3(&fs[i].a,&fs[j].a)];
                let det = dot3(&fs[i].a,&co[0]);
                if det == n(0) { continue; }
                // λA=-(0,0,1); negative multipliers cannot prove optimality.
                let lm: Q3 = std::array::from_fn(|u| neg(&co[u][2]).div(&det));
                if lm.iter().any(|v| v < &n(0)) { continue; }
                let p:Q3 = std::array::from_fn(|u| {
                    (0..3).fold(n(0),|s,t| s.add(&co[t][u].mul(&fs[idx[t]].b))).div(&det)
                });
                if fs.iter().any(|e| dot3(&e.a,&p) > e.b) { continue; }
                let mut dual:[Rat;9] = std::array::from_fn(|_| n(0));
                for (u,v) in idx.into_iter().zip(lm) { dual[u]=v; }
                return Some((p,dual));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_held_standards_joint::ShortRegistration;
    fn q(a:i64,b:i64)->Rat { n(a).div(&n(b)) }
    fn reg(id:&str,side:f64,m:u32,j:f64)->ParallelRegistration {
        ParallelRegistration { id:id.into(), side, copies:m, single_current_a:j,
                               array_total_a:(m as f64)*j, qualified:true }
    }
    fn raw(registration:ParallelRegistration,one:[f64;2],many:[f64;2])->ParallelCalibration {
        ParallelCalibration { registration,single_terminal_v:one,array_terminal_v:many }
    }
    fn design(m:u32,j:f64,h:f64)->HeldStandardsDesign {
        HeldStandardsDesign {second:reg("second",2.,m,j),
            short:ShortRegistration {id:"short".into(),total_current_a:h,qualified:true}}
    }
    fn held(d:&HeldStandardsDesign,s:[f64;2],single:[f64;2],array:[f64;2])->HeldStandardsObserved {
        HeldStandardsObserved {short:d.short.clone(),corrected_short_v:s,
                               second:raw(d.second.clone(),single,array)}
    }
    // Replay the primal *through its five original readings*, not through
    // their marginal contrasts. Verify each dual row and its objective.
    fn check(t:&ParallelCalibration,h:&HeldStandardsObserved,rp:&RawJointRepair) {
        let e=&rp.epsilon;
        let [r,k,u,v,ts,ta,ds,da,s] = &rp.point;
        assert!(r >= &n(0) && k >= &n(0) && e >= &n(0));
        for (observed, band) in [(ts,t.single_terminal_v),(ta,t.array_terminal_v),
            (ds,h.second.single_terminal_v),(da,h.second.array_terminal_v),(s,h.corrected_short_v)] {
            assert!(observed >= &f(band[0]).sub(e) && observed <= &f(band[1]).add(e));
        }
        for (l,reg,a,b) in [(u,&t.registration,ts,ta),(v,&h.second.registration,ds,da)] {
            assert_eq!(l.add(&value(reg.single_current_a,r,k)),*a);
            assert_eq!(l.add(&value(reg.array_total_a,r,k)),*b);
        }
        assert_eq!(value(h.short.total_current_a,r,k),*s);
        let fs=faces(&[delta(&t.registration),delta(&h.second.registration),row(h.short.total_current_a)],
            &[contrast(t),contrast(&h.second),h.corrected_short_v.map(f)]);
        let lam=&rp.dual;
        assert!(lam.iter().all(|x| x >= &n(0)));
        for j in 0..3 {
            let target=if j==2{-1}else{0};
            assert_eq!((0..9).fold(n(0),|s,i|s.add(&lam[i].mul(&fs[i].a[j]))),n(target));
        }
        assert_eq!((0..9).fold(n(0),|s,i|s.sub(&lam[i].mul(&fs[i].b))),*e);
    }

    #[test]
    fn independently_planted_worlds_and_sharp_swapped_raw_radius() {
        let d=design(2,0.5,1.);
        let t=raw(reg("first",1.,2,1.),[10.;2],[14.;2]);
        let p=issue_raw_joint(&t,&d,true).unwrap();
        assert_eq!(p.design_rank(),2);
        assert_eq!(p.design_minors_cf().unwrap(),[q(-21,8),n(-6),q(-3,8)].map(|x|cf(&x)));
        assert_eq!(p.design_relation_cf().unwrap(),[n(1),n(-16),n(7)].map(|x|cf(&x)));
        // The second-size source is allowed to have its own arbitrary offset.
        let b=4.;
        for (s,g) in [(13./4.,107./64.),(23./8.,193./128.)] {
            let h=held(&d,[s;2],[b;2],[b+g;2]);
            let z=p.score_raw(&h).unwrap();
            assert_eq!(z.original.relation,JointStandardsRelation::JointlyCompatible);
            let repair=z.repair.unwrap();
            assert_eq!(repair.epsilon,n(0)); check(&t,&h,&repair);
        }
        let x=held(&d,[23./8.;2],[b;2],[b+107./64.;2]);
        let z=p.score_raw(&x).unwrap();
        assert_eq!(z.original.relation,JointStandardsRelation::MarginalsOnly);
        let a=z.repair.unwrap();
        check(&t,&x,&a);
        assert_eq!(a.epsilon,q(21,328));
        assert_eq!(a.point[0],q(899,328)); assert_eq!(a.point[1],q(65,328));
        assert!(!a.within_added_halfwidth(a.epsilon_v()[0].unwrap()).unwrap());
        assert!(a.within_added_halfwidth(a.epsilon_v()[1].unwrap()).unwrap());
        assert!(a.within_added_halfwidth(-1.).is_err());
        assert!(a.within_added_halfwidth(f64::NAN).is_err());
    }

    #[test]
    fn one_raw_interval_and_a_derived_contrast_have_different_distance_units() {
        let t=raw(reg("cal",1.,2,1.),[10.;2],[14.;2]);
        let d=design(2,0.5,1.);
        let p=issue_raw_joint(&t,&d,true).unwrap();
        let b=4.;
        let s=23./8.;
        let g=107./64.;
        let e=1./32.;
        // Existing asymmetric band budgets already present before δ is asked.
        // Adding equal half-width to five raw bands reduces δ* by exactly e.
        let mut wide=t.clone();
        wide.single_terminal_v=[10.-e,10.+e];
        wide.array_terminal_v=[14.-e,14.+e];
        let h=held(&d,[s-e,s+e],[b-e,b+e],[b+g-e,b+g+e]);
        let r=issue_raw_joint(&wide,&d,true).unwrap().score_raw(&h).unwrap().repair.unwrap();
        assert_eq!(r.epsilon,q(21,328).sub(&f(e)));
        check(&wide,&h,&r);
        let h=held(&d,[s,s+e],[b;2],[b+g;2]);
        let r=p.score_raw(&h).unwrap().repair.unwrap();
        assert_eq!(r.epsilon,q(21,328).sub(&q(7,41).mul(&f(e))));
        check(&t,&h,&r);
    }

    #[test]
    fn rank_one_blind_and_nonnegative_constraints_are_not_a_planted_line_test() {
        let t=raw(reg("train",1.,2,1.),[0.;2],[4.;2]);
        let d=design(2,-1.,0.);
        let p=issue_raw_joint(&t,&d,true).unwrap();
        assert_eq!(p.design_rank(),1); assert!(p.design_relation_cf().is_none());
        let h=held(&d,[0.;2],[2.;2],[-2.;2]);
        let a=p.score_raw(&h).unwrap().repair.unwrap();
        assert_eq!(a.epsilon,n(0)); check(&t,&h,&a);
        let h=held(&d,[-0.5;2],[2.;2],[-2.;2]); // H(0)=0 always
        let a=p.score_raw(&h).unwrap().repair.unwrap();
        assert_eq!(a.epsilon,q(1,2)); check(&t,&h,&a);

        let d=design(2,0.5,1.);
        let p=issue_raw_joint(&t,&d,true).unwrap();
        let h=held(&d,[0.;2],[0.;2],[0.25;2]);
        // 16D = C+7S exactly, but the only unrestricted fit has negative r.
        let a=p.score_raw(&h).unwrap().repair.unwrap();
        assert!(a.epsilon>n(0)); check(&t,&h,&a);
    }

    #[test]
    fn exact_cancellation_hidden_below_one_binary64_ulp() {
        let t=raw(reg("cal",1.,2,1.),[2f64.powi(-60);2],[1.;2]);
        let d=design(2,1.,0.);
        let p=issue_raw_joint(&t,&d,true).unwrap();
        let h=held(&d,[0.;2],[0.;2],[1.;2]);
        let a=p.score_raw(&h).unwrap().repair.unwrap();
        assert_eq!(a.epsilon,f(2f64.powi(-62)));
        assert!(a.within_added_halfwidth(2f64.powi(-62)).unwrap());
        assert!(!a.within_added_halfwidth(0.).unwrap());
        check(&t,&h,&a);
    }

    #[test]
    fn frozen_qualifications_and_registration_block_repairs() {
        let t=raw(reg("cal",1.,3,1.),[-4.,-3.],[-1.,2.]);
        let d=design(5,-0.25,-0.5);
        let mut h=held(&d,[-2.,0.],[3.,4.],[-1.,1.]);
        let p=issue_raw_joint(&t,&d,false).unwrap();
        assert_eq!(p.design_rank(),0); assert!(p.design_relation_cf().is_none());
        assert!(p.score_raw(&h).unwrap().repair.is_none());
        let p=issue_raw_joint(&t,&d,true).unwrap();
        let a=p.score_raw(&h).unwrap().repair.unwrap(); check(&t,&h,&a);
        h.short.qualified=false;
        assert!(p.score_raw(&h).unwrap().repair.is_none());
        h.short.qualified=true;
        h.second.registration.id="different".into();
        assert!(p.score_raw(&h).is_err());
        let infeasible=raw(reg("cal",1.,2,1.),[2.;2],[1.;2]);
        let p=issue_raw_joint(&infeasible,&d,true).unwrap();
        assert_eq!(p.standards.status,StandardsStatus::CalibrationIncompatible);
        assert!(p.score_raw(&held(&d,[1.,2.],[3.,4.],[4.,5.])).unwrap().repair.is_none());
    }

    // Independent projection oracle: eliminate r then k via signed
    // Fourier–Motzkin pairs; no vertex selection, inverse or dual routine.
    fn projected_delta(mut fs: Vec<Face>) -> Rat {
        for j in 0..2 {
            let mut next:Vec<_>=fs.iter().filter(|s|s.a[j]==n(0)).cloned().collect();
            for p in fs.iter().filter(|s|s.a[j]>n(0)) {
                for m in fs.iter().filter(|s|s.a[j]<n(0)) {
                    let u=neg(&m.a[j]);
                    let v=&p.a[j];
                    next.push(Face { a:std::array::from_fn(|i| u.mul(&p.a[i]).add(&v.mul(&m.a[i]))),
                                     b:u.mul(&p.b).add(&v.mul(&m.b)) });
                }
            }
            fs=next;
        }
        let lower=fs.iter().filter(|s|s.a[2]<n(0)).map(|s|s.b.div(&s.a[2])).max().unwrap();
        assert!(fs.iter().all(|s|s.a[2].mul(&lower)<=s.b));
        lower
    }
    #[test]
    fn independent_elimination_agrees_with_exact_primal_and_dual_certificates() {
        let mut pos=0; let mut zero=0; let mut axis=0;
        for (m,j,h) in [(2,0.5,1.),(3,-0.25,-1.),(2,1.,0.),(4,0.,-0.5)] {
            let d=design(m,j,h);
            for (cs,ca) in [(0.,3.),(2.,2.),(-2.,5.)] {
                let t=raw(reg("first",1.,2,1.),[cs-0.25,cs],[ca,ca+0.5]);
                let p=issue_raw_joint(&t,&d,true).unwrap();
                for v in [-2.,0.,0.5,3.] { for s in [-1.,0.,2.] {
                    let obs=held(&d,[s-0.25,s+0.5],[0.,0.5],[v,v+0.25]);
                    let r=p.score_raw(&obs).unwrap().repair.unwrap();
                    let fs=faces(&[delta(&t.registration),delta(&d.second),row(h)],
                                 &[contrast(&t),contrast(&obs.second),obs.corrected_short_v.map(f)]);
                    assert_eq!(projected_delta(fs.to_vec()),r.epsilon);
                    check(&t,&obs,&r);
                    if r.epsilon==n(0) {zero+=1;} else {pos+=1;}
                    if r.point[0]==n(0) || r.point[1]==n(0) {axis+=1;}
                }}
            }
        }
        assert_eq!(pos+zero,144); assert!(pos>0 && zero>0 && axis>0);
    }
}

#[path = "iv_multiplicity_held_weighted.rs"]
pub mod weighted;
