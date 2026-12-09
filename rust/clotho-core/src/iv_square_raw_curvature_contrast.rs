//! Frozen raw-voltage contrast on *achieved*, current-controlled reads.
//!
//! Let V(i)=X(i)+r i+k i^3 at the same terminal plane, with two exact raw
//! anchors (a,A),(b,B) on one state/branch. Linear fixture r cancels from
//! EVERY anchored contrast, but it constrains k through the same matched
//! calibration polygon. For registered weights w and currents i,
//!
//! D = sum w (V(i)-chord(A,B;i)) = k Q + integral K(t) X''(t) dt,
//! Q = sum w (i-a)(i-b)(i+a+b),
//! K(t) = sum w [(i-t)_+ - (i-a)(b-t)/(b-a)].
//!
//! The signed areas of this continuous piecewise affine K are integrated
//! exactly, including roots strictly BETWEEN read currents. No sampling,
//! nominal-current replacement, common constant curvature, or independent
//! per-read fixture is used. Asymmetric lower/upper curvature is allowed.
//! In the full C1,1 family, the extrema of a single contrast are attained by
//! taking the appropriate curvature bound on each sign region. In C2 the
//! same suprema/infima hold by interpolation near switches; they are NOT
//! attained at an isolated sign switch unless the curvature interval is
//! degenerate. Positive-length zero intervals allow a continuous bridge.
//!
//! A compatible projection does NOT certify joint consistency. Conditioning
//! this contrast on the other raw V readings gives a necessary outer bound
//! for a held raw V, not the sharp joint conditional set. No observation of
//! that held V is accepted at issue time. This is not a fixed-V inverse,
//! read-disturb model, instrument-control command, or coverage estimate.

use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::cf;
use crate::iv_square_lead_coupon::{fit_lead_coupon, LeadCoupon, LeadCouponKind, LeadCouponStatus};
use std::cmp::Ordering;

type R = Rat;
type ExactBand = [R; 2];
/// Enclosing binary64 neighbors of one exact endpoint, only for display.
pub type ContrastBracket = [Option<f64>; 2];

fn n(i: i64) -> R { R::from_i64(i) }
fn f(x: f64) -> R { R::from_f64(x) }
fn neg(x: &R) -> R { n(0).sub(x) }
fn valid(x: [f64; 2]) -> bool { x[0].is_finite() && x[1].is_finite() && x[0] <= x[1] }
fn scaled(w: &R, b: &ExactBand) -> ExactBand {
    let l = w.mul(&b[0]); let h = w.mul(&b[1]);
    if w.sign() == Ordering::Less { [h, l] } else { [l, h] }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurvatureRegularity {
    /// X' Lipschitz, X'' in the specified hard interval almost everywhere.
    LipschitzFirstDerivative,
    /// X'' continuous on the closed anchor panel, within the hard interval.
    ContinuousSecondDerivative,
}
#[derive(Clone, Copy, Debug)]
pub struct ContrastRead {
    /// Qualified achieved current at the raw terminal read, not its command.
    pub current_a: f64,
    /// Exactly numerator/denominator. Zero weights are allowed except at a
    /// held node; all-zero contrast and zero denominator are rejected.
    pub numerator: i32,
    pub denominator: u32,
}
#[derive(Clone, Debug)]
pub struct RawContrastModel {
    /// [[achieved current A, raw voltage V]; 2], strictly increasing in current.
    pub anchors_iv: [[f64; 2]; 2],
    /// Second size and metal SHORT are reserved for external tests; no mixing.
    pub source_side: f64,
    pub training_side: f64,
    pub training_controls: Vec<LeadCoupon>,
    pub r_prior_ohm: [f64; 2],
    pub k_prior_v_per_a3: [f64; 2],
    /// Covers both complete anchor panel and per-cell AND total control currents.
    pub fixture_aperture_a: [f64; 2],
    pub curvature_v_per_a2: [f64; 2],
    pub regularity: CurvatureRegularity,
    /// A single current-parametrized branch with common state, sense plane,
    /// gain, fixture, achieved-current registration and matched training.
    pub same_state_plane_and_currents_qualified: bool,
    /// The declared regularity and hard bounds hold over the ENTIRE panel.
    pub curvature_and_aperture_qualified: bool,
    /// Every bounded curvature in the named family and each admitted
    /// fixture are jointly permitted after fixing the two raw anchors. If
    /// false, exclusions remain sound; no attained/sharp claim is made for
    /// the physical subfamily.
    pub full_independent_family: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContrastScope {
    SharpSingleContrast,
    /// The physical family may have extra coupling/restrictions.
    NecessarySingleContrast,
    /// Only one projection was conditioned, not all previous point equations.
    ConditionalOuter,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContrastScore { Hold, Excluded, NotExcluded }

#[derive(Clone, Debug)]
pub struct RawContrastBand {
    exact: ExactBand,
    closed: [bool; 2],
    scope: ContrastScope,
}
impl RawContrastBand {
    /// Independent endpoint displays; never compare their rounded values.
    pub fn endpoints(&self) -> [ContrastBracket; 2] {
        [self.exact[0].bracket(), self.exact[1].bracket()]
    }
    /// Exact endpoints as sign and continued-fraction coefficients.
    pub fn exact_cf(&self) -> [(bool, Vec<String>); 2] {
        [cf(&self.exact[0]), cf(&self.exact[1])]
    }
    /// Inclusion in this bound, NOT a claim that known and held voltages have
    /// a joint witness when scope is ConditionalOuter/NecessarySingleContrast.
    pub fn included(&self) -> [bool; 2] { self.closed }
    pub fn scope(&self) -> ContrastScope { self.scope }
    fn intersects(&self, b: &ExactBand) -> bool {
        !(b[1] < self.exact[0] || (b[1] == self.exact[0] && !self.closed[0])
          || b[0] > self.exact[1] || (b[0] == self.exact[1] && !self.closed[1]))
    }
    pub fn score_closed(&self, observed: [f64; 2]) -> Result<ContrastScore, String> {
        if !valid(observed) { return Err("finite ordered observation band required".into()); }
        Ok(if self.intersects(&observed.map(f)) { ContrastScore::NotExcluded } else { ContrastScore::Excluded })
    }
}
#[derive(Clone, Debug)]
struct Ready {
    weights: Vec<R>,
    chord_sum: R,
    positive_area: R,
    negative_area: R,
    cubic: R,
    fixture_k: ExactBand,
    isolated_switch: bool,
    support: RawContrastBand,
}
#[derive(Clone, Debug)]
pub struct FrozenRawContrast {
    reason: Option<&'static str>,
    count: usize,
    data: Option<Ready>,
}
impl FrozenRawContrast {
    fn hold(count: usize, reason: &'static str) -> Self { Self { reason: Some(reason), count, data: None } }
    pub fn hold_reason(&self) -> Option<&'static str> { self.reason }
    pub fn contrast_support(&self) -> Option<&RawContrastBand> { self.data.as_ref().map(|d| &d.support) }
    /// Signed areas [integral max(K,0), integral min(K,0)] and Q.
    pub fn kernel_summary(&self) -> Option<[ContrastBracket; 3]> {
        self.data.as_ref().map(|d| [d.positive_area.bracket(), d.negative_area.bracket(), d.cubic.bracket()])
    }
    pub fn fixture_k_projection(&self) -> Option<[ContrastBracket; 2]> {
        self.data.as_ref().map(|d| [d.fixture_k[0].bracket(), d.fixture_k[1].bracket()])
    }
    pub fn has_isolated_sign_switch(&self) -> Option<bool> { self.data.as_ref().map(|d|d.isolated_switch) }
    /// All observed raw V bands, in the registered current order; tests ONE
    /// contrast against the projection of their closed hard box. Additional
    /// correlations can only narrow that observational box.
    pub fn score_raw_packet(&self, raw: &[[f64; 2]]) -> Result<ContrastScore, String> {
        if raw.len() != self.count || raw.iter().any(|v| !valid(*v)) {
            return Err("one finite ordered raw-voltage band per registered read required".into());
        }
        let Some(d) = &self.data else {return Ok(ContrastScore::Hold)};
        let mut measured = [neg(&d.chord_sum), neg(&d.chord_sum)];
        for (w,v) in d.weights.iter().zip(raw) {
            let s=scaled(w, &v.map(f)); measured=[measured[0].add(&s[0]), measured[1].add(&s[1])];
        }
        Ok(if d.support.intersects(&measured) { ContrastScore::NotExcluded } else { ContrastScore::Excluded })
    }
    /// Prespecified held index; `other_raw_v` MUST OMIT that read, with the
    /// remaining values in registration order. Returns None on qualification
    /// HOLD, not an unbounded prediction. Endpoints remain exact internally.
    pub fn preissue_held_voltage(&self, held: usize, other_raw_v: &[[f64; 2]])
        -> Result<Option<RawContrastBand>,String> {
        if held >= self.count || other_raw_v.len()+1 != self.count || other_raw_v.iter().any(|b|!valid(*b)) {
            return Err("held index and exactly the other reads' finite raw V bands required".into());
        }
        let Some(d) = &self.data else {return Ok(None)};
        let w = &d.weights[held];
        if w.sign() == Ordering::Equal { return Err("zero held-read weight cannot predict voltage".into()); }
        let mut b=[d.support.exact[0].add(&d.chord_sum),d.support.exact[1].add(&d.chord_sum)];
        let mut rest=other_raw_v.iter();
        for (ix, wi) in d.weights.iter().enumerate() {
            if ix==held {continue;}
            let v=rest.next().expect("validated read count");
            let s=scaled(wi,&v.map(f)); b=[b[0].sub(&s[1]),b[1].sub(&s[0])];
        }
        let interval=scaled(&n(1).div(w),&b);
        let mut closed=d.support.closed;
        if w.sign()==Ordering::Less {closed.swap(0,1);}
        Ok(Some(RawContrastBand{exact:interval,closed,scope:ContrastScope::ConditionalOuter}))
    }
}

#[derive(Default)]
struct KernelTopology { last: Option<Ordering>, isolated: bool }
impl KernelTopology {
    fn signed(&mut self, s:Ordering) {
        if s!=Ordering::Equal {
            self.isolated |= self.last.is_some_and(|old|old!=s);
            self.last=Some(s);
        }
    }
    fn segment(&mut self, a:&R,b:&R) {
        if a.sign()==Ordering::Equal && b.sign()==Ordering::Equal {self.last=None;}
        else {self.signed(a.sign()); self.signed(b.sign());}
    }
}
/// Exact signed piecewise-affine quadrature. Width is positive. At an
/// interior root each triangular area is dx * endpoint^2 /(2 * (p+n)).
fn areas(dx:&R, y:&R,z:&R) -> ExactBand {
    let zero=n(0); let two=n(2);
    if y>=&zero && z>=&zero {return [dx.mul(&y.add(z)).div(&two),zero];}
    if y<=&zero && z<=&zero {return [zero,dx.mul(&y.add(z)).div(&two)];}
    let (p,m)=if y>&zero {(y,neg(z))}else{(z,neg(y))};
    let denom=two.mul(&p.add(&m));
    [dx.mul(&p.mul(p)).div(&denom), neg(&dx.mul(&m.mul(&m)).div(&denom))]
}

/// Freeze without accepting ANY interior raw voltage. The physical
/// qualification flags are required upstream evidence, never inferred here.
pub fn freeze_raw_curvature_contrast(m: &RawContrastModel, reads: &[ContrastRead])
    -> Result<FrozenRawContrast, String> {
    let [[a,va],[b,vb]]=m.anchors_iv; let count=reads.len();
    if !(1..=64).contains(&count) || !valid([a,b]) || a==b || !va.is_finite() || !vb.is_finite()
        || !valid(m.r_prior_ohm) || m.r_prior_ohm[0]<0. || !valid(m.k_prior_v_per_a3) || m.k_prior_v_per_a3[0]<0.
        || !valid(m.curvature_v_per_a2) || !valid(m.fixture_aperture_a) || !m.source_side.is_finite()
        || m.source_side<=0. || !m.training_side.is_finite() || m.training_side<=0. || m.training_controls.len()>64 {
        return Err("finite ordered bounds/anchors, positive sides and at most 64 reads and controls required".into());
    }
    let mut prev=a;
    for x in reads {
        if !x.current_a.is_finite() || x.current_a<=prev || x.current_a>=b || x.denominator==0 {
            return Err("registered finite interior achieved currents strictly increasing; nonzero weight denominators required".into());
        }
        prev=x.current_a;
    }
    if reads.iter().all(|x|x.numerator==0) {return Err("zero contrast".into());}
    let hold=|s|Ok(FrozenRawContrast::hold(count,s));
    if !m.same_state_plane_and_currents_qualified {return hold("state_plane_achieved_registration_or_shared_fixture_unqualified");}
    if !m.curvature_and_aperture_qualified {return hold("whole_panel_regular_curvature_or_aperture_unqualified");}
    if m.source_side!=m.training_side {return hold("second_size_reserved_for_external_validation");}
    if m.training_controls.is_empty() {return hold("no_same_size_matched_training_control");}
    if a<m.fixture_aperture_a[0] || b>m.fixture_aperture_a[1] {return hold("anchor_panel_outside_fixture_aperture");}
    let ap=m.fixture_aperture_a.map(f);
    for row in &m.training_controls {
        match row.kind {
            LeadCouponKind::MetalShort => return hold("metal_short_reserved_for_external_validation"),
            LeadCouponKind::Parallel{copies,side} => {
                if !valid(row.current_a) || !valid(row.voltage_v) || copies<2 || !side.is_finite() || side<=0. {
                    return Err("invalid matched training control".into());
                }
                if side!=m.training_side {return hold("second_size_reserved_for_external_validation");}
                let mul=n(i64::from(copies)); let [lo,hi]=row.current_a.map(f);
                if lo<ap[0] || hi>ap[1] || lo.mul(&mul)<ap[0] || hi.mul(&mul)>ap[1] {return hold("single_or_total_control_outside_aperture");}
            }
        }
    }
    let fit=fit_lead_coupon(m.r_prior_ohm,m.k_prior_v_per_a3,&m.training_controls,true)?;
    match fit.status {
        LeadCouponStatus::Unqualified=>return hold("matched_control_unqualified"),
        LeadCouponStatus::Incompatible=>return hold("incompatible_fixture_controls"),
        LeadCouponStatus::Feasible=>(),
    }
    let k=fit.exact_vertices().iter().map(|p|&p[1]);
    let fixture_k=[k.clone().min().ok_or("missing fixture vertex")?.clone(),k.max().ok_or("missing fixture vertex")?.clone()];
    let (a,b,va,vb)=(f(a),f(b),f(va),f(vb)); let dx=b.sub(&a);
    let weights:Vec<_>=reads.iter().map(|p|n(i64::from(p.numerator)).div(&n(i64::from(p.denominator)))).collect();
    let mut slope=n(0); let mut cubic=n(0); let mut chord_sum=n(0);
    for (p,w) in reads.iter().zip(&weights) {
        let i=f(p.current_a); let di=i.sub(&a); let id=i.sub(&b);
        slope=slope.add(&w.mul(&id).div(&dx));
        cubic=cubic.add(&w.mul(&di).mul(&id).mul(&i.add(&a).add(&b)));
        chord_sum=chord_sum.add(&w.mul(&va.add(&di.mul(&vb.sub(&va)).div(&dx))));
    }
    let mut x=a; let mut y=n(0); let mut positive_area=n(0); let mut negative_area=n(0);
    let mut topology=KernelTopology::default();
    for j in 0..=count {
        let next=if j==count {b.clone()}else{f(reads[j].current_a)};
        let width=next.sub(&x); let z=y.add(&width.mul(&slope));
        let s=areas(&width,&y,&z); positive_area=positive_area.add(&s[0]); negative_area=negative_area.add(&s[1]);
        topology.segment(&y,&z);
        if j<count {slope=slope.add(&weights[j]);}
        x=next; y=z;
    }
    debug_assert_eq!(y,n(0));
    let [l,u]=m.curvature_v_per_a2.map(f);
    let ka=scaled(&cubic,&fixture_k);
    let bounds=[ka[0].add(&l.mul(&positive_area)).add(&u.mul(&negative_area)),
                ka[1].add(&u.mul(&positive_area)).add(&l.mul(&negative_area))];
    let closed=m.regularity==CurvatureRegularity::LipschitzFirstDerivative || l==u || !topology.isolated;
    let scope=if m.full_independent_family {ContrastScope::SharpSingleContrast}else{ContrastScope::NecessarySingleContrast};
    let support=RawContrastBand{exact:bounds,closed:[closed;2],scope};
    let data=Ready{weights,chord_sum,positive_area,negative_area,cubic,fixture_k,isolated_switch:topology.isolated,support};
    Ok(FrozenRawContrast{reason:None,count,data:Some(data)})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q(x:i64,y:i64)->R {n(x).div(&n(y))}
    fn read(i:f64,w:i32,d:u32)->ContrastRead {
        ContrastRead{current_a:i,numerator:w,denominator:d}
    }
    fn panel()->Vec<ContrastRead> {vec![read(0.5,-4,3),read(1.,2,1),read(1.5,-4,3)]}
    fn model()->RawContrastModel {
        RawContrastModel{anchors_iv:[[0.,3.],[2.,0.]],source_side:1.,training_side:1.,
            training_controls:vec![LeadCoupon{id:"matched_1x2".into(),kind:LeadCouponKind::Parallel{copies:2,side:1.},
                current_a:[0.5;2],voltage_v:[0.,0.5],qualified:true}],
            r_prior_ohm:[0.,1.],k_prior_v_per_a3:[0.,1.],fixture_aperture_a:[-8.,8.],
            curvature_v_per_a2:[-3./16.,3./16.],regularity:CurvatureRegularity::LipschitzFirstDerivative,
            same_state_plane_and_currents_qualified:true,curvature_and_aperture_qualified:true,full_independent_family:true}
    }
    fn obs()->[[f64;2];3] {[[459./256.;2],[47./64.;2],[27./256.;2]]}
    fn pos(x:R)->R{x.max(n(0))}
    // Independent forward source: explicitly de-embed both raw endpoints,
    // integrate a piecewise constant local acceleration twice, then embed the
    // SAME original fixture in each simulated raw read. No kernel quadrature.
    fn raw(m:&RawContrastModel, i:&R, r:&R,k:&R, cuts:&[R],u:&[R])->R {
        let [[a,va],[b,vb]]=m.anchors_iv;
        let(a,va,b,vb)=(f(a),f(va),f(b),f(vb));
        let h=|x:&R| r.mul(x).add(&k.mul(x).mul(x).mul(x));
        let sq=|z:R|z.mul(&z);
        let integral=|x:&R| cuts.windows(2).zip(u).fold(n(0), |s,(edges,c)|{
            let l=sq(pos(x.sub(&edges[0])));let h=sq(pos(x.sub(&edges[1])));
            s.add(&c.mul(&l.sub(&h)).div(&n(2)))
        });
        let xa=va.sub(&h(&a));
        let slope=vb.sub(&h(&b)).sub(&xa).sub(&integral(&b)).div(&b.sub(&a));
        xa.add(&slope.mul(&i.sub(&a))).add(&integral(i)).add(&h(i))
    }
    #[test]
    fn foil_rejects_preissued_center_and_recovers_exact_threshold() {
        let mut m=model(); let p=panel();let v=obs();
        let s=freeze_raw_curvature_contrast(&m,&p).unwrap();let d=s.data.as_ref().unwrap();
        assert_eq!(d.fixture_k,[n(0),q(4,7)]);assert_eq!((d.positive_area.clone(),d.negative_area.clone(),d.cubic.clone()),(q(1,9),q(-1,9),n(0)));
        assert_eq!(d.support.exact,[q(-1,24),q(1,24)]);
        assert_eq!(s.score_raw_packet(&v),Ok(ContrastScore::Excluded));
        let prediction=s.preissue_held_voltage(1,&[v[0],v[2]]).unwrap().unwrap();
        assert_eq!(prediction.scope(),ContrastScope::ConditionalOuter);
        assert_eq!(prediction.exact,[q(143,192),q(151,192)]);
        assert_eq!(prediction.exact[0].sub(&f(v[1][0])),q(1,96));
        assert_eq!(prediction.score_closed(v[1]),Ok(ContrastScore::Excluded));
        let [below,above]=prediction.endpoints()[0];
        assert_eq!(prediction.score_closed([below.unwrap();2]),Ok(ContrastScore::Excluded));
        assert_eq!(prediction.score_closed([above.unwrap();2]),Ok(ContrastScore::NotExcluded));
        assert_ne!(below,above);
        let eps=q(1,224);let shift=q(14,3).mul(&eps);
        assert_eq!(q(-1,16).add(&shift),d.support.exact[0]); // equality in hard-box projection
        m.curvature_v_per_a2=[-9./32.,9./32.];
        let s=freeze_raw_curvature_contrast(&m,&p).unwrap();
        let band=s.contrast_support().unwrap();
        assert_eq!(band.scope(),ContrastScope::SharpSingleContrast);assert_eq!(band.included(),[true;2]);
        assert_eq!(band.exact,[q(-1,16),q(1,16)]);
        assert_eq!(s.score_raw_packet(&v),Ok(ContrastScore::NotExcluded));
        // Open extrema in C2 are not the C1,1 attained equality, even for a
        // singleton raw observation exactly equal to the projected boundary.
        m.regularity=CurvatureRegularity::ContinuousSecondDerivative;
        let c=freeze_raw_curvature_contrast(&m,&p).unwrap();
        assert_eq!(c.contrast_support().unwrap().included(),[false;2]);
        assert_eq!(c.score_raw_packet(&v),Ok(ContrastScore::Excluded));
        assert_eq!(c.preissue_held_voltage(1,&[v[0],v[2]]).unwrap().unwrap().score_closed(v[1]),Ok(ContrastScore::Excluded));
        assert_eq!(c.contrast_support().unwrap().score_closed([0.;2]),Ok(ContrastScore::NotExcluded));
    }
    #[test]
    fn actual_full_witness_at_equality_and_three_pair_witnesses_below_it() {
        let m=model();let p=panel();let v=obs();
        let xs=[n(0),q(1,2),q(2,3),n(1),q(4,3),q(3,2),n(2)];
        let scenarios=[
            (q(1,4),q(9,32),[-1,-1,1,1,-1,-1],[true,true,true]),
            (q(49,192),q(11,64),[-1,-1,-1,1,1,1],[true,true,false]),
            (q(47,192),q(1,64),[-1,-1,-1,1,1,1],[true,false,true]),
            (q(29,120),q(117,800),[1,1,1,1,-1,-1],[false,true,true])];
        for (k,mag,signs,uses) in scenarios {
            assert!(k<=q(4,7));let u=signs.map(|s|n(s).mul(&mag));
            if uses!=[true;3] {assert!(mag<q(3,16));}
            for (j,t) in p.iter().enumerate() {
                let voltage=raw(&m,&f(t.current_a),&n(0),&k,&xs,&u);
                assert_eq!(voltage==f(v[j][0]),uses[j]);
            }
        }
    }
    #[test]
    fn zero_interval_permits_continuous_switch_but_an_isolated_touch_does_not_require_switch() {
        let mut m=model();m.anchors_iv=[[0.,0.],[6.,0.]];m.r_prior_ohm=[0.;2];m.k_prior_v_per_a3=[0.;2];
        m.curvature_v_per_a2=[-0.125,0.375];m.regularity=CurvatureRegularity::ContinuousSecondDerivative;
        let p=[read(1.,-2,1),read(2.,1,1),read(3.,0,1),read(4.,-1,1),read(5.,2,1)];
        let s=freeze_raw_curvature_contrast(&m,&p).unwrap();let d=s.data.unwrap();
        assert_eq!((d.positive_area,d.negative_area),(n(1),n(-1)));
        assert!(!d.isolated_switch);assert_eq!(d.support.included(),[true;2]);
        assert_eq!(d.support.exact,[q(-1,2),q(1,2)]);
        // Two positive hats touching at one zero; no curvature change needed.
        m.anchors_iv=[[0.,0.],[4.,0.]];
        let p=[read(1.,-2,1),read(2.,2,1),read(3.,-2,1)];
        let s=freeze_raw_curvature_contrast(&m,&p).unwrap();let d=s.data.unwrap();
        assert_eq!((d.positive_area,d.negative_area),(n(2),n(0)));assert!(!d.isolated_switch);
        assert_eq!(d.support.exact,[q(-1,4),q(3,4)]);assert_eq!(d.support.included(),[true;2]);
    }
    #[test]
    fn singleton_constant_curvature_and_nonjoint_prefix() {
        let mut m=model();m.curvature_v_per_a2=[0.;2];m.r_prior_ohm=[0.;2];m.k_prior_v_per_a3=[0.;2];
        m.anchors_iv=[[0.,0.],[2.,0.]];m.regularity=CurvatureRegularity::ContinuousSecondDerivative;
        let p=panel();let s=freeze_raw_curvature_contrast(&m,&p).unwrap();
        assert_eq!(s.has_isolated_sign_switch(),Some(true));
        let b=s.contrast_support().unwrap();
        assert_eq!(b.included(),[true;2]);assert_eq!(b.exact,[n(0),n(0)]);
        // The true affine anchored curve must be identically zero. The left
        // +1 and right -1 are each impossible but cancel in this projection.
        let out=s.preissue_held_voltage(1,&[[1.;2],[-1.;2]]).unwrap().unwrap();
        assert_eq!(out.scope(),ContrastScope::ConditionalOuter);assert_eq!(out.exact,[n(0),n(0)]);
        assert_eq!(s.score_raw_packet(&[[1.;2],[0.;2],[-1.;2]]),Ok(ContrastScore::NotExcluded));
        assert_eq!(out.score_closed([0.;2]),Ok(ContrastScore::NotExcluded));
        // Reversing the queried weight also reverses interval division.
        let w=s.preissue_held_voltage(0,&[[0.;2],[-2.,-1.]]).unwrap().unwrap();assert_eq!(w.exact,[n(1),n(2)]);
        m.full_independent_family=false;
        let s=freeze_raw_curvature_contrast(&m,&p).unwrap();
        assert_eq!(s.contrast_support().unwrap().scope(),ContrastScope::NecessarySingleContrast);
        assert_eq!(s.score_raw_packet(&[[1.;2],[1.;2],[-1.;2]]),Ok(ContrastScore::Excluded));
    }
    #[test]
    fn independent_piecewise_primal_extrema_on_signed_irregular_panels() {
        let mut m=model();m.anchors_iv=[[-2.,0.625],[1.5,-1.75]];m.curvature_v_per_a2=[-0.375,0.625];
        let a=f(-2.);let b=f(1.5); let x=[-1.875,-0.625,0.,0.4375,1.125];
        for seed in 1..=24 {
            let mut p:Vec<_>=x.iter().enumerate().map(|(j,&i)|{
                let j=j as u32;let w=((seed*13+j*j*11+seed*j*3)%9) as i32-4;
                read(i,w,1+(j+seed)%3)
            }).collect();
            if p.iter().all(|p|p.numerator==0) {p[0].numerator=1;}
            let fz=freeze_raw_curvature_contrast(&m,&p).unwrap();let d=fz.data.unwrap();
            let weights:Vec<_>=p.iter().map(|p|q(p.numerator.into(),p.denominator.into())).collect();
            // Direct O(n^2) construction of G and its sign cells from the
            // defining integral, independent of production's derivative sweep.
            let kernel=|t:&R|p.iter().zip(&weights).fold(n(0),|sum,(p,w)|{
                let i=f(p.current_a);
                sum.add(&w.mul(&pos(i.sub(t)).sub(&i.sub(&a).mul(&b.sub(t)).div(&b.sub(&a)))))
            });
            let coarse:Vec<_>=std::iter::once(a.clone()).chain(x.iter().copied().map(f)).chain(std::iter::once(b.clone())).collect();
            let mut cuts=vec![a.clone()];
            for int in coarse.windows(2) {
                let lo=&int[0];let hi=&int[1];let kl=kernel(lo);let kh=kernel(hi);
                if kl.mul(&kh).sign()==Ordering::Less {
                    cuts.push(lo.add(&hi.sub(lo).mul(&kl).div(&kl.sub(&kh))));
                }
                cuts.push(hi.clone());
            }
            let mut extrema=Vec::new();
            for one in [false,true] {
                let u:Vec<_>=cuts.windows(2).map(|pair|{
                    let positive=kernel(&pair[0].add(&pair[1]).div(&n(2))).sign()==Ordering::Greater;
                    if positive==one {q(5,8)}else{q(-3,8)}
                }).collect();
                for k in [n(0),q(4,7)] {
                    let total=p.iter().zip(&weights).fold(n(0),|s,(r,w)| {
                        let i=f(r.current_a);
                        let chord=f(0.625).mul(&b.sub(&i)).add(&f(-1.75).mul(&i.sub(&a))).div(&b.sub(&a));
                        s.add(&w.mul(&raw(&m,&i,&n(0),&k,&cuts,&u).sub(&chord)))
                    });
                    extrema.push(total);
                }
            }
            assert_eq!(d.support.exact,[extrema.iter().min().unwrap().clone(),extrema.iter().max().unwrap().clone()]);
        }
    }
    #[test]
    fn qualification_and_missing_registered_observables_fail_closed() {
        let m=model();let p=panel();let v=obs();
        let mut unqualified=Vec::new();
        let mut z=m.clone();z.same_state_plane_and_currents_qualified=false;unqualified.push(z);
        let mut z=m.clone();z.curvature_and_aperture_qualified=false;unqualified.push(z);
        let mut z=m.clone();z.source_side=2.;unqualified.push(z);
        let mut z=m.clone();z.training_controls[0].qualified=false;unqualified.push(z);
        let mut z=m.clone();z.training_controls.clear();unqualified.push(z);
        let mut z=m.clone();z.training_controls[0].kind=LeadCouponKind::MetalShort;unqualified.push(z);
        let mut z=m.clone();z.training_controls[0].kind=LeadCouponKind::Parallel{copies:2,side:2.};unqualified.push(z);
        let mut z=m.clone();z.training_controls[0].current_a=[5.;2];unqualified.push(z);
        let mut z=m.clone();z.fixture_aperture_a=[0.,1.5];unqualified.push(z);
        let mut z=m.clone();z.training_controls[0].voltage_v=[-2.,-1.];unqualified.push(z);
        for z in unqualified {
            let s=freeze_raw_curvature_contrast(&z,&p).unwrap();assert!(s.hold_reason().is_some());
            assert!(s.contrast_support().is_none());assert!(s.preissue_held_voltage(1,&[v[0],v[2]]).unwrap().is_none());
            assert_eq!(s.score_raw_packet(&v),Ok(ContrastScore::Hold));
        }
        for bad in [vec![],vec![read(1.,1,0)],vec![read(1.,0,1)],vec![read(0.,1,1)],vec![read(2.,1,1)],
                    vec![read(1.5,1,1),read(1.,2,1)],vec![read(1.,1,1),read(1.,2,1)],
                    vec![read(f64::NAN,1,1)],vec![read(1.,1,1);65]] {
            assert!(freeze_raw_curvature_contrast(&m,&bad).is_err());
        }
        let mut zero=p.clone();zero[1].numerator=0;
        let s=freeze_raw_curvature_contrast(&m,&zero).unwrap();
        assert!(s.preissue_held_voltage(1,&[v[0],v[2]]).is_err());
        assert!(s.preissue_held_voltage(3,&v).is_err());assert!(s.preissue_held_voltage(0,&v).is_err());
        assert!(s.preissue_held_voltage(0,&[[1.,0.],v[2]]).is_err());
        assert!(s.score_raw_packet(&v[..2]).is_err());assert!(s.score_raw_packet(&[[0.,f64::INFINITY];3]).is_err());
        assert!(s.contrast_support().unwrap().score_closed([f64::NAN,0.]).is_err());
    }
}

#[path = "iv_square_multi_contrast_outer.rs"]
pub mod multi_contrast_outer;
