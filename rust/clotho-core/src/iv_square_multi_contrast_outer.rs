//! Predict one raw terminal voltage from two other raw readings on the same
//! registered three-interior-current panel and two exact anchors. The target
//! voltage is absent at issue; all directions and the target index are frozen.
//!
//! For a direction `w`, subtract the known readings and divide by the nonzero
//! target weight. With cubic fixture coefficient `k` the necessary strip is
//! `L_w + s_w k <= V <= U_w + s_w k`, with `s_w = Q_w / w_target`.
//! Keeping the SAME `k` throughout can be stricter than intersecting voltage
//! intervals already marginalized over different `k`s. The two endpoints of a
//! given outer voltage interval need not have the same `k`. Linear fixture
//! resistance is eliminated by the chord; `k` still comes from the calibrated
//! (r,k) polygon. No fixture is fitted to the target.
//!
//! This exact rational polygon is an OUTER relaxation. Different directions
//! may require different curvature histories or different positions within a
//! known voltage error band. Membership never establishes a common physical
//! curve, equality of the two device sizes, or experimental coverage. In the
//! C2 model a strict support inequality stays strict, even if every vertex
//! of the *closed* intersection is on its boundary. All projected endpoint
//! inclusion flags describe the relaxation only.

use super::{freeze_raw_curvature_contrast, scaled, ContrastRead, ContrastScope, ExactBand,
    FrozenRawContrast, RawContrastBand, RawContrastModel, R, f, n, neg, valid};
use crate::iv_square_lead_coupon::clip_closed;

/// Rational weights (numerator, strictly positive denominator), in increasing
/// achieved-current order. A negative target coefficient is permitted.
pub type ContrastDirection = [(i32, u32); 3];

type Point = [R; 2]; // (k, raw target V)
#[derive(Clone, Debug)]
struct Cut { a: R, b: R, c: R, strict: bool }
impl Cut {
    fn strictly_contains(&self, p:&Point)->bool {
        self.a.mul(&p[0]).add(&self.b.mul(&p[1])) < self.c
    }
}

fn corners(x:&ExactBand,y:&ExactBand)->Vec<Point>{
    let p=|i:usize,j:usize| [x[i].clone(),y[j].clone()];
    match (x[0]==x[1],y[0]==y[1]) {
        (true,true)=>vec![p(0,0)], (true,false)=>vec![p(0,0),p(0,1)],
        (false,true)=>vec![p(0,0),p(1,0)],
        (false,false)=>vec![p(0,0),p(1,0),p(1,1),p(0,1)],
    }
}
// If every strict inequality is strict at some vertex, their mean is strict
// for all of them. Applies equally to a segment, singleton, or exposed face.
fn has_member(points:&[Point],cuts:&[Cut])->bool{
    !points.is_empty() && cuts.iter().filter(|c|c.strict)
        .all(|c|points.iter().any(|p|c.strictly_contains(p)))
}
fn project(points:&[Point],cuts:&[Cut],axis:usize)->Option<RawContrastBand>{
    if !has_member(points,cuts){return None;}
    let x=points.iter().map(|p|&p[axis]);
    let exact=[x.clone().min()?.clone(),x.max()?.clone()];
    let closed=std::array::from_fn(|j| {
        cuts.iter().filter(|c|c.strict).all(|c|points.iter()
            .any(|p|p[axis]==exact[j] && c.strictly_contains(p)))
    });
    Some(RawContrastBand{exact,closed,scope:ContrastScope::ConditionalOuter})
}
fn intersection(a:&RawContrastBand,b:&RawContrastBand)->Option<RawContrastBand>{
    let exact=[a.exact[0].clone().max(b.exact[0].clone()),
               a.exact[1].clone().min(b.exact[1].clone())];
    let closed=std::array::from_fn(|j|(a.exact[j]!=exact[j]||a.closed[j]) &&
                                      (b.exact[j]!=exact[j]||b.closed[j]));
    (exact[0]<exact[1] || (exact[0]==exact[1]&&closed[0]&&closed[1]))
        .then_some(RawContrastBand{exact,closed,scope:ContrastScope::ConditionalOuter})
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankStatus { Hold, PrefixExcluded, ConditionalOuter }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankScore { Hold, PrefixExcluded, Excluded, NotExcluded }
#[derive(Clone, Debug)]
pub struct FrozenContrastBank { held:usize, directions:Vec<FrozenRawContrast> }
#[derive(Clone, Debug)]
pub struct IssuedContrastBank {
    status:BankStatus, reason:Option<&'static str>, pooled:Option<RawContrastBand>,
    marginal:Option<RawContrastBand>, hull:Vec<Point>, cuts:Vec<Cut>,
}
impl IssuedContrastBank {
    pub fn status(&self)->BankStatus{self.status}
    pub fn hold_reason(&self)->Option<&'static str>{self.reason}
    pub fn held_voltage_outer(&self)->Option<&RawContrastBand>{self.pooled.as_ref()}
    /// Same data and directions, but each row can pick its own calibrated `k`.
    /// This is a comparator, not an issued common-fixture voltage support.
    pub fn independent_fixture_outer(&self)->Option<&RawContrastBand>{self.marginal.as_ref()}
    /// Exact binary64-observation comparison with the already issued product.
    pub fn score_closed(&self,raw_v:[f64;2])->Result<BankScore,String>{
        if !valid(raw_v){return Err("finite ordered held raw voltage band required".into());}
        Ok(match self.status {
            BankStatus::Hold=>BankScore::Hold,BankStatus::PrefixExcluded=>BankScore::PrefixExcluded,
            BankStatus::ConditionalOuter=>{
                if self.pooled.as_ref().expect("issued voltage").intersects(&raw_v.map(f))
                    {BankScore::NotExcluded}else{BankScore::Excluded}
            }
        })
    }
    /// After release only: which `k` could explain the submitted raw target
    /// band in this *same finite relaxation*? None if held/prefix excluded or
    /// unqualified (check status/score); this does not revise the prediction.
    pub fn consistent_k_outer(&self,raw_v:[f64;2])->Result<Option<RawContrastBand>,String>{
        if !valid(raw_v){return Err("finite ordered held raw voltage band required".into());}
        if self.status!=BankStatus::ConditionalOuter{return Ok(None);}
        let [lo,hi]=raw_v.map(f);
        let h=clip_closed(&self.hull,&n(0),&n(-1),&neg(&lo));
        Ok(project(&clip_closed(&h,&n(0),&n(1),&hi),&self.cuts,0))
    }
}

/// Freeze the query BEFORE seeing either prefix or target raw voltages. Each
/// prefix and the target may appear anywhere spatially, but the two prefix
/// observations must already exist when issuing the forecast.
pub fn freeze_contrast_bank(model:&RawContrastModel, achieved_a:[f64;3], held:usize,
                            weights:&[ContrastDirection])->Result<FrozenContrastBank,String>{
    if held>=3 || !(1..=64).contains(&weights.len()) {
        return Err("one to 64 directions and a target among three interior currents required".into());
    }
    let mut directions=Vec::with_capacity(weights.len());
    for w in weights {
        if w[held].0==0 {return Err("every direction must have nonzero target weight".into());}
        let reads:[ContrastRead;3]=std::array::from_fn(|i| ContrastRead{current_a:achieved_a[i],
            numerator:w[i].0,denominator:w[i].1});
        directions.push(freeze_raw_curvature_contrast(model,&reads)?);
    }
    Ok(FrozenContrastBank{held,directions})
}
impl FrozenContrastBank {
    /// Exactly the two known hard raw-voltage bands, in increasing registered
    /// current order with the chosen target OMITTED. No observed target input.
    pub fn issue(&self,known_raw:[[f64;2];2])->Result<IssuedContrastBank,String>{
        if known_raw.iter().any(|b|!valid(*b)){return Err("finite ordered prefix raw V bands required".into());}
        let mut out=IssuedContrastBank{status:BankStatus::Hold,reason:None,pooled:None,
            marginal:None,hull:Vec::new(),cuts:Vec::new()};
        for (i,dir) in self.directions.iter().enumerate() {
            let Some(d)=dir.data.as_ref() else {out.reason=dir.hold_reason();return Ok(out)};
            let band=dir.preissue_held_voltage(self.held,&known_raw)?.expect("ready direction");
            if i==0 {
                out.hull=corners(&d.fixture_k,&band.exact);out.marginal=Some(band.clone());
            }else{
                out.marginal=out.marginal.as_ref().and_then(|m|intersection(m,&band));
            }
            let s=d.cubic.div(&d.weights[self.held]);
            // Each source of k in the raw chord is the same calibrated scalar.
            // Undo its marginalization in THIS direction before intersecting.
            let shifts=scaled(&s,&d.fixture_k);
            let lo=band.exact[0].sub(&shifts[0]);let hi=band.exact[1].sub(&shifts[1]);
            for cut in [Cut{a:s.clone(),b:n(-1),c:neg(&lo),strict:!band.closed[0]},
                        Cut{a:neg(&s),b:n(1),c:hi,strict:!band.closed[1]}] {
                out.hull=clip_closed(&out.hull,&cut.a,&cut.b,&cut.c);
                out.cuts.push(cut);
            }
        }
        out.pooled=project(&out.hull,&out.cuts,1);
        out.status=if out.pooled.is_some(){BankStatus::ConditionalOuter}else{BankStatus::PrefixExcluded};
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_lead_coupon::{LeadCoupon,LeadCouponKind};
    use crate::iv_square_raw_curvature_contrast::CurvatureRegularity::{ContinuousSecondDerivative,LipschitzFirstDerivative};
    fn q(a:i64,b:i64)->R{n(a).div(&n(b))}
    fn model()->RawContrastModel{
        RawContrastModel{anchors_iv:[[0.,3.],[2.,0.]],source_side:1.,training_side:1.,
            training_controls:vec![LeadCoupon{id:"train".into(),kind:LeadCouponKind::Parallel{copies:2,side:1.},
                current_a:[0.5;2],voltage_v:[0.,0.5],qualified:true}],r_prior_ohm:[0.,1.],k_prior_v_per_a3:[0.,1.],
            fixture_aperture_a:[-3.,3.],curvature_v_per_a2:[-3./16.,3./16.],regularity:LipschitzFirstDerivative,
            same_state_plane_and_currents_qualified:true,curvature_and_aperture_qualified:true,full_independent_family:true}
    }
    const X:[f64;3]=[0.5,1.,1.5];
    const W:[ContrastDirection;3]=[[(-4,3),(2,1),(-4,3)],[(-7,10),(1,1),(-9,14)],[(-11,20),(1,1),(-3,4)]];
    fn ints(x:[i32;3])->ContrastDirection{x.map(|i|(i,1))}
    fn known()->[[f64;2];2]{[[459./256.;2],[27./256.;2]]}
    #[test]
    fn distinct_frozen_fixture_cancelling_directions_strictly_improve_both_bounds(){
        let m=model();let old=freeze_contrast_bank(&m,X,1,&W[..1]).unwrap().issue(known()).unwrap();
        let better=freeze_contrast_bank(&m,X,1,&W).unwrap().issue(known()).unwrap();
        assert_eq!(old.held_voltage_outer().unwrap().exact,[q(143,192),q(151,192)]);
        let b=better.held_voltage_outer().unwrap();
        assert_eq!(b.exact,[q(136139,182784),q(66409,84480)]);
        assert_eq!(b.exact[0].sub(&q(143,192)),q(1,60928));
        assert_eq!(q(151,192).sub(&b.exact[1]),q(31,84480));
        assert_eq!(b.included(),[true;2]);assert_eq!(b.scope(),ContrastScope::ConditionalOuter);
        assert_eq!(better.score_closed([47./64.;2]),Ok(BankScore::Excluded));
        assert_eq!(better.score_closed([0.7625;2]),Ok(BankScore::NotExcluded));
        // Each row cancels k; any gain is not due to individually fitted k.
        assert_eq!(better.independent_fixture_outer().unwrap().exact,b.exact);
        let flipped=[W[2],W[0],W[1],W[1]].map(|row|row.map(|(a,b)|(-a,b)));
        let alt=freeze_contrast_bank(&m,X,1,&flipped).unwrap().issue(known()).unwrap();
        assert_eq!(alt.held_voltage_outer().unwrap().exact,b.exact);
    }
    #[test]
    fn three_marginal_predictions_hide_one_shared_cubic_coefficient(){
        let mut m=model();m.anchors_iv=[[0.,0.],[2.,0.]];m.curvature_v_per_a2=[0.;2];
        let dirs=[ints([0,1,0]),ints([1,1,0]),ints([0,-1,-1])];
        let bank=freeze_contrast_bank(&m,X,1,&dirs).unwrap();
        let x=bank.issue([[-15./32.;2],[-21./32.;2]]).unwrap();
        assert_eq!(x.status(),BankStatus::ConditionalOuter);
        assert_eq!(x.held_voltage_outer().unwrap().exact,[q(-3,4),q(-3,4)]);
        assert_eq!(x.consistent_k_outer([-0.75;2]).unwrap().unwrap().exact,[q(1,4),q(1,4)]);
        assert!(x.consistent_k_outer([-0.5;2]).unwrap().is_none());
        assert_eq!(x.score_closed([-0.5;2]),Ok(BankScore::Excluded));
        assert!(x.independent_fixture_outer().unwrap().intersects(&[q(-1,2),q(-1,2)]));
        // Both prior hard bands have positive width. The actual fixed-world
        // solution is V=−3k, where both observed intervals constrain k.
        let y=bank.issue([[-15./32.,-15./64.],[-63./128.,-21./64.]]).unwrap();
        assert_eq!(y.held_voltage_outer().unwrap().exact,[q(-9,16),q(-3,8)]);
        let k=y.consistent_k_outer([-0.5,-0.25]).unwrap().unwrap();
        assert_eq!(k.exact,[q(1,8),q(1,6)]);
        let z=bank.issue([[-15./32.;2],[-21./64.;2]]).unwrap();
        assert_eq!(z.status(),BankStatus::PrefixExcluded);
        assert_eq!(z.score_closed([-0.75;2]),Ok(BankScore::PrefixExcluded));
        assert!(z.independent_fixture_outer().is_some());
        // Passing an incomplete bank is not a trajectory certificate. Here
        // its only row ignores both impossible positive affine-chord reads.
        let weak=freeze_contrast_bank(&m,X,1,&dirs[..1]).unwrap().issue([[3.;2],[2.;2]]).unwrap();
        assert_eq!(weak.score_closed([-0.75;2]),Ok(BankScore::NotExcluded));
    }
    #[test]
    fn strict_faces_survive_projection_and_do_not_accept_just_touching(){
        let mut m=model();m.curvature_v_per_a2=[-9./32.,9./32.];
        for (reg,inc,score) in [(LipschitzFirstDerivative,true,BankScore::NotExcluded),
                               (ContinuousSecondDerivative,false,BankScore::Excluded)]{
            m.regularity=reg;
            let x=freeze_contrast_bank(&m,X,1,&W[..1]).unwrap().issue(known()).unwrap();
            assert_eq!(x.held_voltage_outer().unwrap().exact[0],q(47,64));
            assert_eq!(x.held_voltage_outer().unwrap().included(),[inc;2]);
            assert_eq!(x.score_closed([47./64.;2]),Ok(score));
            assert_eq!(x.consistent_k_outer([47./64.;2]).unwrap().is_some(),inc);
        }
        // Different closed-hull vertices can certify different strict cuts:
        // the segment's interior is valid even though neither vertex is.
        let cuts=[Cut{a:n(-1),b:n(0),c:n(0),strict:true},Cut{a:n(1),b:n(0),c:n(1),strict:true}];
        let line=[[n(0),n(0)],[n(1),n(1)]];
        assert!(has_member(&line,&cuts));assert!(!has_member(&line[..1],&cuts));
        assert_eq!(project(&line,&cuts,1).unwrap().included(),[false;2]);
    }
    #[test]
    fn independent_twice_integrated_piecewise_sources_survive_signed_irregular_panels(){
        // Generate originals before any bounds/directions. Every arithmetic
        // operation below is dyadic and exactly representable at these scales.
        let directions=[ints([1,-2,3]),ints([-2,1,-1]),[(1,3),(2,5),(-4,7)]];
        let mut cases=0;
        for a in [-2.,0.] { for t in 0..9 {
            let mut m=model();let k=(t%3) as f64/8.;let r=1./4.;
            let acc=[-1./8.,1./16.,3./16.,-1./16.];
            let raw=|i:f64|{
                let mut v=(t as f64-2.)/4.+(1.-t as f64/8.)*(i-a)+r*i+k*i.powi(3);
                for j in 0..4 {
                    let lower=a+j as f64/2.;let upper=lower+0.5;
                    v+=acc[(t+j)%4]*((i-lower).max(0.).powi(2)-(i-upper).max(0.).powi(2))/2.;
                }v
            };
            m.anchors_iv=[[a,raw(a)],[a+2.,raw(a+2.)]];
            let achieved=[a+0.25,a+0.75,a+1.375];let v=achieved.map(raw);
            for held in 0..3 {
                let rest:Vec<_>=(0..3).filter(|&i|i!=held).map(|i|[v[i];2]).collect();
                let out=freeze_contrast_bank(&m,achieved,held,&directions).unwrap().issue([rest[0],rest[1]]).unwrap();
                assert_eq!(out.score_closed([v[held];2]),Ok(BankScore::NotExcluded));
                assert!(out.consistent_k_outer([v[held];2]).unwrap().unwrap().intersects(&[f(k),f(k)]));
                let (p,c)=(out.held_voltage_outer().unwrap(),out.independent_fixture_outer().unwrap());
                assert!(p.exact[0]>=c.exact[0] && p.exact[1]<=c.exact[1]);cases+=1;
            }
        }}assert_eq!(cases,54);
    }
    #[test]
    fn invalid_input_and_unqualified_models_do_not_become_exclusions(){
        let m=model();
        for bad in [vec![],vec![ints([1,0,1])],vec![[(1,0),(1,1),(1,1)]],vec![W[0];65]]{
            assert!(freeze_contrast_bank(&m,X,1,&bad).is_err());
        }
        assert!(freeze_contrast_bank(&m,X,3,&W).is_err());
        assert!(freeze_contrast_bank(&m,[0.5,1.5,1.],1,&W).is_err());
        let mut m=m;m.same_state_plane_and_currents_qualified=false;
        let b=freeze_contrast_bank(&m,X,1,&W).unwrap();
        assert!(b.issue([[0.,f64::NAN],[0.,0.]]).is_err());
        let h=b.issue(known()).unwrap();assert_eq!(h.status(),BankStatus::Hold);assert!(h.hold_reason().is_some());
        assert_eq!(h.score_closed([1.;2]),Ok(BankScore::Hold));assert!(h.score_closed([1.,0.]).is_err());
        assert!(h.held_voltage_outer().is_none());assert!(h.consistent_k_outer([1.;2]).unwrap().is_none());
    }
}

#[path = "iv_square_joint_prefix_outer.rs"]
pub mod joint_prefix;
