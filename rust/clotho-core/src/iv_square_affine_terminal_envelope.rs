//! Issue current support at a *terminal* voltage, without supplying its current.
//!
//! On a qualified static branch the local current y is bounded by two affine,
//! nondecreasing functions L(x) and U(x) on a closed local-voltage window.
//! The known same-plane lead is H(y) = r y + k y³ with r,k nonnegative;
//! the actually applied terminal voltage satisfies V = x + H(y).
//! Neither V nor a nominal setting is substituted for the unobserved x.
//!
//! At fixed V the strip imposes y >= L(V-H(y)) and y <= U(V-H(y)).
//! Each side is a strictly increasing polynomial inequality in y. The two
//! vertical window edges can also be active: H(y) = V-x_edge. All boundaries
//! are closed. Endpoint signs and observations use rational arithmetic; the
//! directed f64 neighbors are only displays, never acceptance tolerances.
//!
//! An attained support statement additionally requires a model class containing
//! every convex mixture (1-t)L+tU on this branch, or equivalent independently
//! certified attainability. A single unknown curve merely inside the envelope
//! generally gives an outer bound only. Registration, this family, global
//! branch selection, and absence of state changes are not inferred here.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

pub type TerminalDisplayBand = [Option<f64>; 2];

#[derive(Clone, Copy, Debug)]
pub struct AffineTerminalEnvelope {
    /// Local voltage window, ascending. A singleton requires constant endpoint values.
    pub local_v: [f64; 2],
    /// Currents L(x0), L(x1) and U(x0), U(x1), NOT slope/intercept pairs.
    pub lower_a: [f64; 2],
    pub upper_a: [f64; 2],
    pub r_ohm: f64,
    pub k_v_per_a3: f64,
    /// Same state and sense plane, known H and a continuous nondecreasing
    /// selected local branch, with no unmodelled alternate solution.
    pub qualified: bool,
    /// Independent evidence that the actual x for this query lies in local_v.
    /// Without it, V must be reached *within the window by every allowed curve*.
    pub local_window_attested: bool,
    /// Every point in the strip is reachable by an admitted continuous
    /// nondecreasing law (e.g. the entire family of affine mixtures is admitted).
    /// Merely bounding a law or conditioning on two prior observations is not enough.
    pub strip_attainable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalEnvelopeStatus { AttainableInterval, OuterEnclosure, Hold, IncompatibleAttestedWindow }
impl TerminalEnvelopeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AttainableInterval => "attainable_interval",
            Self::OuterEnclosure => "outer_enclosure",
            Self::Hold => "hold",
            Self::IncompatibleAttestedWindow => "incompatible_attested_window",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalRelation { IntersectsAttainable, NotExcluded, Disjoint, NoPrediction }
impl TerminalRelation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::IntersectsAttainable => "intersects_attainable",
            Self::NotExcluded => "not_excluded",
            Self::Disjoint => "disjoint",
            Self::NoPrediction => "no_prediction",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalBoundary { LowerLine, UpperLine, LocalLeft, LocalRight }
impl TerminalBoundary {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LowerLine => "lower_affine",
            Self::UpperLine => "upper_affine",
            Self::LocalLeft => "left_local_voltage",
            Self::LocalRight => "right_local_voltage",
        }
    }
}

// One strictly increasing odd left side A*y+B*y³, equated to C. A and B
// are nonnegative and at least one is positive. The equality has one real root.
#[derive(Clone, Debug)]
struct Root { a: Rat, b: Rat, c: Rat }
fn r(v: f64) -> Rat { Rat::from_f64(v) }
fn n(v: i64) -> Rat { Rat::from_i64(v) }
fn lhs(a: &Rat, b: &Rat, y: &Rat) -> Rat {
    if b.sign() == Ordering::Equal { return a.mul(y); }
    y.mul(&a.add(&b.mul(y).mul(y)))
}
impl Root {
    fn constant(y: Rat) -> Self { Self { a:n(1), b:n(0), c:y } }
    fn cmp(&self, y: &Rat) -> Ordering { lhs(&self.a,&self.b,y).cmp(&self.c) }

    fn bracket(&self, abs_cap: f64) -> Result<TerminalDisplayBand,String> {
        if self.b.sign() == Ordering::Equal {
            if self.a.sign() != Ordering::Greater {
                return Err("internal zero polynomial boundary".into());
            }
            return Ok(self.c.div(&self.a).bracket());
        }
        if self.c.sign() == Ordering::Equal { return Ok([Some(0.0);2]); }
        // A finite outer current bound follows from the closed input strip.
        // Positive finite float bit patterns are already in numerical order.
        let negative = self.c.sign() == Ordering::Less;
        let target = if negative { n(0).sub(&self.c) } else { self.c.clone() };
        let compare = |b|lhs(&self.a,&self.b,&r(f64::from_bits(b))).cmp(&target);
        let map = |lo: f64, hi: f64| {
            if negative { [Some(-hi), Some(if lo == 0.0 { 0.0 } else { -lo })] }
            else { [Some(lo),Some(hi)] }
        };
        let (mut left,mut right) = (0u64,abs_cap.to_bits());
        match compare(right) {
            Ordering::Less => return Err("internal current bound does not cover the terminal root".into()),
            Ordering::Equal => return Ok(map(abs_cap,abs_cap)),
            Ordering::Greater => {}
        }
        while right-left>1 {
            let mid=left+(right-left)/2;
            match compare(mid) {
                Ordering::Less => left=mid,
                Ordering::Greater => right=mid,
                Ordering::Equal => { let v=f64::from_bits(mid); return Ok(map(v,v)); }
            }
        }
        Ok(map(f64::from_bits(left),f64::from_bits(right)))
    }
}

#[derive(Clone, Debug)]
pub struct TerminalPrediction {
    pub status: TerminalEnvelopeStatus,
    pub reason: &'static str,
    /// Lower() and upper() endpoint displays bracket their respective exact
    /// roots separately. Their adjacent f64s are not admissibility thresholds.
    pub lower_a: Option<TerminalDisplayBand>,
    pub upper_a: Option<TerminalDisplayBand>,
    pub lower_origin: Option<TerminalBoundary>,
    pub upper_origin: Option<TerminalBoundary>,
    roots: Option<[Root; 2]>,
}
impl TerminalPrediction {
    fn empty(status:TerminalEnvelopeStatus, reason:&'static str)->Self {
        Self {status,reason,lower_a:None,upper_a:None,lower_origin:None,upper_origin:None,roots:None}
    }
    /// A hard current interval, not a midpoint or an observation with imputed precision.
    /// Denote the root polynomials by Plo,Phi. Intersection is equivalent to
    /// Plo(observed_hi)>=0 AND Phi(observed_lo)<=0; closed equality is admitted.
    pub fn score_current(&self, observed_a:[f64;2])->Result<TerminalRelation,String> {
        if !ordered(observed_a) {return Err("finite, ordered observed current interval required".into());}
        let Some([lo,hi])=&self.roots else {return Ok(TerminalRelation::NoPrediction);};
        if lo.cmp(&r(observed_a[1]))==Ordering::Less || hi.cmp(&r(observed_a[0]))==Ordering::Greater {
            Ok(TerminalRelation::Disjoint)
        } else if self.status==TerminalEnvelopeStatus::AttainableInterval {
            Ok(TerminalRelation::IntersectsAttainable)
        } else { Ok(TerminalRelation::NotExcluded) }
    }
}

fn ordered(b:[f64;2])->bool {b[0].is_finite()&&b[1].is_finite()&&b[0]<=b[1]}
fn line(x:&[Rat;2],y:&[Rat;2],v:&Rat,a:&Rat,b:&Rat)->Root {
    let dx=x[1].sub(&x[0]); let di=y[1].sub(&y[0]);
    if di.sign()==Ordering::Equal {return Root::constant(y[0].clone());}
    // No division by the local window length, no nearest coefficient fit.
    Root {a:dx.add(&di.mul(a)), b:di.mul(b), c:dx.mul(&y[0]).add(&di.mul(&v.sub(&x[0])))}
}

pub fn predict_affine_terminal_current(model:&AffineTerminalEnvelope,terminal_v:f64)
    ->Result<TerminalPrediction,String> {
    use TerminalBoundary::*;
    use TerminalEnvelopeStatus::*;
    if !ordered(model.local_v)||!ordered(model.lower_a)||!ordered(model.upper_a)||
       !terminal_v.is_finite()||!model.r_ohm.is_finite()||model.r_ohm<0.0||
       !model.k_v_per_a3.is_finite()||model.k_v_per_a3<0.0||
       (0..2).any(|j|model.lower_a[j]>model.upper_a[j])||
       (model.local_v[0]==model.local_v[1] &&
           (model.lower_a[0]!=model.lower_a[1]||model.upper_a[0]!=model.upper_a[1])) {
        return Err("expected finite nondecreasing ordered affine bounds, valid local window and nonnegative fixed cubic lead".into());
    }
    if !model.qualified {
        return Ok(TerminalPrediction::empty(Hold,"branch_or_common_lead_unqualified"));
    }
    let v=r(terminal_v); let a=r(model.r_ohm); let b=r(model.k_v_per_a3);
    let x=model.local_v.map(r); let lo=model.lower_a.map(r); let hi=model.upper_a.map(r);
    let at=|j:usize,y:&Rat|x[j].add(&lhs(&a,&b,y));
    // Terminal range of lower envelope [ll,lr], upper envelope [ul,ur].
    let (ll,lr,ul,ur)=(at(0,&lo[0]),at(1,&lo[1]),at(0,&hi[0]),at(1,&hi[1]));
    if v<ll || v>ur {
        return Ok(if model.local_window_attested {
            TerminalPrediction::empty(IncompatibleAttestedWindow,"no_point_in_attested_window_reaches_terminal_voltage")
        } else { TerminalPrediction::empty(Hold,"terminal_voltage_outside_qualified_fan") });
    }
    if !model.local_window_attested && (v<ul || v>lr) {
        return Ok(TerminalPrediction::empty(Hold,"only_some_curves_reach_voltage_in_qualified_window"));
    }
    let edge=|j:usize|Root {a:a.clone(),b:b.clone(),c:v.sub(&x[j])};
    // Without an externally attested query location, neither clipping arm is used.
    // Selecting the branch uses the exact images of the *measured window ends*.
    let (l,lt)=if v>lr { (edge(1),LocalRight) } else { (line(&x,&lo,&v,&a,&b),LowerLine) };
    let (u,ut)=if v<ul { (edge(0),LocalLeft) } else { (line(&x,&hi,&v,&a,&b),UpperLine) };
    let cap=model.lower_a[0].abs().max(model.upper_a[1].abs());
    let lb=l.bracket(cap)?; let ub=u.bracket(cap)?;
    let (status,reason)=if model.strip_attainable {
        (AttainableInterval,"sharp_image_of_qualified_attainable_affine_strip")
    }else{(OuterEnclosure,"conditional_enclosure_only_not_attainability_of_member_curves")};
    Ok(TerminalPrediction {status,reason,lower_a:Some(lb),upper_a:Some(ub),lower_origin:Some(lt),
        upper_origin:Some(ut),roots:Some([l,u])})
}

#[cfg(test)]
mod tests {
    use super::*;
    use TerminalBoundary::*;
    use TerminalEnvelopeStatus::*;
    use TerminalRelation::*;

    fn model(x:[f64;2],l:[f64;2],u:[f64;2],r:f64,k:f64)->AffineTerminalEnvelope {
        AffineTerminalEnvelope {local_v:x,lower_a:l,upper_a:u,r_ohm:r,k_v_per_a3:k,
            qualified:true,local_window_attested:false,strip_attainable:true}
    }
    fn predict(m:&AffineTerminalEnvelope,v:f64)->TerminalPrediction {
        predict_affine_terminal_current(m,v).unwrap()
    }
    fn exact(v:f64)->Option<TerminalDisplayBand>{Some([Some(v);2])}
    fn bounds(p:&TerminalPrediction)->[f64;2] {
        [p.lower_a.unwrap()[0].unwrap(),p.upper_a.unwrap()[1].unwrap()]
    }
    fn check(m:&AffineTerminalEnvelope,v:f64,i:[f64;2])->TerminalRelation{
        predict(m,v).score_current(i).unwrap()
    }

    #[test]
    fn preissued_terminal_irrational_root_is_not_a_rounded_exact_score() {
        // Only the *qualified consolidated segment* is input. Recovering its
        // affine support from previous observations belongs to the source model.
        let m=model([2.,4.],[6.,12.],[6.,12.],1./8.,1./64.);
        let p=predict(&m,10.);
        assert_eq!(p.status,AttainableInterval);
        assert_eq!(p.lower_origin,Some(LowerLine)); assert_eq!(p.upper_origin,Some(UpperLine));
        assert_eq!(p.lower_a,p.upper_a);
        let [a,b]=bounds(&p);
        assert!(a>7.49052 && b<7.49053);
        assert_eq!(a.to_bits()+1,b.to_bits());
        let residue=|v:f64| {
            let t=r(v);
            n(3).mul(&t).mul(&t).mul(&t).add(&n(88).mul(&t)).cmp(&n(1920))
        };
        assert_eq!(residue(a),Ordering::Less); assert_eq!(residue(b),Ordering::Greater);
        for bad in [a,b,7.5] {assert_eq!(p.score_current([bad;2]).unwrap(),Disjoint);}
        assert_eq!(p.score_current([a,b]).unwrap(),IntersectsAttainable);
    }

    #[test]
    fn window_edges_change_the_inverse_and_need_independent_location() {
        let mut m=model([0.,1.],[0.,0.],[4.,4.],1.,0.);
        // No common guaranteed terminal span: a different true flat curve
        // can reach V=2 outside the supplied local window.
        for v in [-1.,0.5,2.,4.5,6.] {
            let p=predict(&m,v);
            assert_eq!(p.status,Hold); assert!(p.lower_a.is_none());
            assert_eq!(p.score_current([-5.,8.]).unwrap(),NoPrediction);
        }
        m.local_window_attested=true;
        for (v,l,u,lb,ub) in [(0.,0.,0.,LowerLine,LocalLeft),(0.5,0.,0.5,LowerLine,LocalLeft),
             (2.,1.,2.,LocalRight,LocalLeft),(4.5,3.5,4.,LocalRight,UpperLine),
             (5.,4.,4.,LocalRight,UpperLine)] {
            let p=predict(&m,v);
            assert_eq!((p.lower_a,p.upper_a,p.lower_origin,p.upper_origin),(exact(l),exact(u),Some(lb),Some(ub)));
            assert_eq!(p.status,AttainableInterval); assert_eq!(p.score_current([l,l]).unwrap(),IntersectsAttainable);
            assert_eq!(p.score_current([u,u]).unwrap(),IntersectsAttainable);
        }
        assert_eq!(predict(&m,5.000000000000001).status,IncompatibleAttestedWindow);
    }

    #[test]
    fn coverage_gate_and_outer_attainability_are_different_claims() {
        let mut m=model([0.,4.],[0.,1.],[2.,4.],1.,0.);
        m.strip_attainable=false;
        for v in [2.,3.,5.] {
            let p=predict(&m,v);
            assert_eq!(p.status,OuterEnclosure);
            assert_eq!(p.score_current([-10.,10.]).unwrap(),NotExcluded);
            assert_eq!(p.score_current([10.;2]).unwrap(),Disjoint);
        }
        assert_eq!(predict(&m,1.).status,Hold);
        m.local_window_attested=true;
        assert_eq!(check(&m,1.,[0.,1.]),NotExcluded);
        m.qualified=false;
        assert_eq!(predict(&m,8.).status,Hold);
        assert_eq!(check(&m,8.,[1.,2.]),NoPrediction);
        assert!(predict(&m,8.).score_current([f64::NAN,0.]).is_err());
    }

    #[test]
    fn degree_drop_signed_domain_and_pinned_voltage_are_exact() {
        let mut m=model([-1.,2.],[-1.,2.],[-1.,2.],2.,0.);
        let p=predict(&m,-1.);
        let [a,b]=bounds(&p);
        assert_eq!((-a).to_bits(),(-b).to_bits()+1);
        assert!(n(3).mul(&r(a))<n(-1)&&n(3).mul(&r(b))>n(-1));
        assert_eq!(p.score_current([a,b]).unwrap(),IntersectsAttainable);
        assert_eq!(p.score_current([a,a]).unwrap(),Disjoint);
        m.r_ohm=0.;
        assert_eq!(predict(&m,-0.375).lower_a,exact(-0.375));
        let mut d=model([3.,3.],[-2.,-2.],[2.,2.],0.,0.);
        let p=predict(&d,3.);
        assert_eq!((p.lower_a,p.upper_a),(exact(-2.),exact(2.)));
        assert_eq!(predict(&d,2.).status,Hold);
        d.k_v_per_a3=1.;
        assert_eq!(predict(&d,3.).status,Hold);
        d.local_window_attested=true;
        let p=predict(&d,2.);
        assert_eq!((p.lower_a,p.upper_a),(exact(-1.),exact(-1.)));
        let p=predict(&d,3.);
        assert_eq!((p.lower_a,p.upper_a),(exact(0.),exact(0.)));
    }

    #[test]
    fn exact_arithmetic_preserves_tiny_currents_and_huge_voltage_span() {
        let tiny=f64::from_bits(1);
        for k in [0.,1.] {
            let m=model([-1.,1.],[-tiny,tiny],[-tiny,tiny],0.,k);
            for (v,near) in [(0.5,[0.,tiny]),(-0.5,[-tiny,0.])] {
                let p=predict(&m,v);
                assert_eq!(bounds(&p),near);
                assert_eq!(p.lower_a,p.upper_a);
                assert_eq!(p.score_current(near).unwrap(),IntersectsAttainable);
                for x in near {assert_eq!(p.score_current([x;2]).unwrap(),Disjoint);}
            }
        }
        let huge=f64::MAX;
        let m=model([-huge,huge],[-1.,1.],[-1.,1.],huge,0.);
        let p=predict(&m,huge);
        assert_eq!((p.lower_a,p.upper_a),(exact(0.5),exact(0.5)));
        // Each full-span subtraction would overflow binary64 before inversion.
        assert_eq!(check(&m,-huge,[-0.5;2]),IntersectsAttainable);
    }

    #[test]
    fn actual_terminal_score_matches_direct_exact_strip_inequalities() {
        let mut cases=0;
        for (l,u) in [([-2.,0.],[-1.,3.]),([-1.,2.],[-1.,2.]),([-1.,-1.],[2.,2.])] {
            for (a,b) in [(0.,0.),(0.5,0.),(0.,0.25),(0.5,0.125)] {
                let mut m=model([-1.,2.],l,u,a,b);
                m.local_window_attested=true;
                for k in -12..=16 {
                    let v=k as f64/4.; let p=predict(&m,v);
                    for h in -12..=16 {
                        let i=h as f64/4.; let z=r(i);
                        let x=r(v).sub(&r(a).mul(&z)).sub(&r(b).mul(&z).mul(&z).mul(&z));
                        let yl=r(l[0]).mul(&n(3)).add(&r(l[1]-l[0]).mul(&x.add(&n(1))));
                        let yu=r(u[0]).mul(&n(3)).add(&r(u[1]-u[0]).mul(&x.add(&n(1))));
                        let expected=x>=n(-1)&&x<=n(2)&&yl<=n(3).mul(&z)&&n(3).mul(&z)<=yu;
                        assert_eq!(p.score_current([i;2]).unwrap()==IntersectsAttainable,expected);
                        cases+=1;
                    }
                }
            }
        }
        assert_eq!(cases,10092);
    }

    #[test]
    fn invalid_inputs_never_acquire_a_certificate() {
        for m in [
            model([1.,0.],[0.,1.],[0.,1.],0.,0.),
            model([0.,1.],[1.,0.],[1.,2.],0.,0.),
            model([0.,1.],[0.,2.],[1.,1.],0.,0.),
            model([0.,0.],[0.,1.],[1.,2.],0.,0.),
            model([0.,1.],[0.,1.],[0.,1.],-1.,0.),
            model([0.,1.],[0.,1.],[0.,1.],0.,f64::NAN)] {
            assert!(predict_affine_terminal_current(&m,0.).is_err());
        }
        let m=model([0.,1.],[0.,1.],[0.,1.],0.,0.);
        assert!(predict_affine_terminal_current(&m,f64::INFINITY).is_err());
        assert!(predict(&m,0.).score_current([2.,1.]).is_err());
    }
}
