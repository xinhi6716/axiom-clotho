//! Holdout prediction in the fixed-current-density inverse domain. No
//! holdout outcome, interpolation, full fixed-voltage curve or attribution.
use crate::{
    iv_effective_geometry::{effective_area_bounds,effective_area_difference,outward_difference,
        outward_product,EffectiveGeometry},
    iv_inverse_series_audit::{audit_inverse_series,closed,full_inverse,valid_geometry,
        InverseSeriesAudit,InverseSeriesTrace},
    iv_inverse_series_support::SeriesSupport,
};

#[derive(Clone,Copy,Debug,PartialEq)]
pub enum InverseProjectionStatus { Bounded, Insufficient, EmptyIntersection, TrainingExcluded }

#[derive(Clone,Debug)]
pub struct InverseProjection {
    pub density_a_per_um2:f64,
    pub current_a:Option<[f64;2]>,
    pub voltage_v:Option<[f64;2]>,
    pub source_brackets:usize,
    pub status:InverseProjectionStatus,
}

fn rounded_resistance(a:&SeriesSupport,prior:[f64;2])->Option<[f64;2]> {
    let SeriesSupport::Feasible{lower,upper}=a else {return None;};
    let (l,u)=(lower.numerator/lower.denominator,upper.numerator/upper.denominator);
    if !l.is_finite() || !u.is_finite() || l<0. || u<l {return Some(prior);}
    // The normal correctly rounded division is padded one binary64 step
    // on either side, then intersected with the independently finite prior.
    let lo=if l==0. {0.} else {f64::from_bits(l.to_bits()-1)};
    let hi=if u==f64::MAX {u} else {f64::from_bits(u.to_bits()+1)};
    let q=[prior[0].max(lo),prior[1].min(hi)];
    Some(if closed(q) {q} else {prior})
}

pub fn audit_and_project_inverse_series(
    training:&[InverseSeriesTrace],holdout:EffectiveGeometry,density:&[f64],
    delta_um:[f64;2],rs_prior:[f64;2],
)->Result<(InverseSeriesAudit,Vec<InverseProjection>),String>{
    if !valid_geometry(holdout) {return Err("Invalid held inverse geometry".into());}
    let audit=audit_inverse_series(training,density,delta_um,rs_prior)?;
    let rs=rounded_resistance(&audit.support,rs_prior);
    let held_area=effective_area_bounds(holdout,delta_um).ok().filter(|a|a[0]>0.);
    let mut all=Vec::with_capacity(density.len());
    for b in &audit.brackets {
        let q=b.density_a_per_um2;
        let current_a=held_area.and_then(|a|outward_product([q,q],a).ok());
        let mut r=InverseProjection {density_a_per_um2:q,current_a,voltage_v:None,source_brackets:0,
            status:InverseProjectionStatus::Insufficient};
        let Some(rs)=rs else {r.status=InverseProjectionStatus::TrainingExcluded;all.push(r);continue;};
        if current_a.is_none() {all.push(r);continue;}
        let mut limits=None::<[f64;2]>;
        for (t, &v) in training.iter().zip(&b.voltage_v) {
            let Some(v)=full_inverse(v) else {continue;};
            let Some(shift)=effective_area_difference(holdout,t.geometry,delta_um).ok()
                .and_then(|c|outward_product([q,q],c).ok())
                .and_then(|c|outward_product(rs,c).ok()) else {continue;};
            let Ok(band)=outward_difference(v,[-shift[1],-shift[0]]) else {continue;};
            r.source_brackets+=1;
            limits=Some(match limits {Some(a)=>[a[0].max(band[0]),a[1].min(band[1])],None=>band});
        }
        if let Some(limits)=limits {
            if closed(limits) {
                r.status=InverseProjectionStatus::Bounded;
                r.voltage_v=Some(limits);
            } else {
                r.status=InverseProjectionStatus::EmptyIntersection;
            }
        }
        all.push(r);
    }
    Ok((audit,all))
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::iv_monotone_inverse::MonotoneSample;
    fn g(a:f64)->EffectiveGeometry { EffectiveGeometry{area_um2:[a,a],perimeter_um:[20.,20.]} }
    fn t(id:&str,a:f64,r:f64,bias:f64)->InverseSeriesTrace{
        InverseSeriesTrace{id:id.into(),geometry:g(a),samples:[-2.,-1.,0.,1.,2.].into_iter().map(|q| {
            let i=q*a;let v=q+q*r*a+bias;
            MonotoneSample{voltage_v:[v,v],current_a:[i,i]}
        }).collect()}
    }
    #[test]
    fn signed_held_inverse_uses_train_anchors_without_held_outcome(){
        let train=[t("a",2.,3.,0.),t("b",4.,3.,0.),t("c",8.,3.,0.)];
        let (_,p)=audit_and_project_inverse_series(&train,g(10.),&[-1.,1.],[0.,0.],[3.,3.]).unwrap();
        for (r,q) in p.iter().zip([-1.,1.]) {
            assert_eq!(r.status,InverseProjectionStatus::Bounded);
            assert_eq!(r.source_brackets,3);
            assert_eq!(r.current_a,Some([q*10.,q*10.]));
            let v=r.voltage_v.unwrap();
            assert!(v[0]<=q*31. && q*31.<=v[1]);
        }
    }
    #[test]
    fn outside_coverage_or_contradictory_training_has_no_voltage_band(){
        let (_,a)=audit_and_project_inverse_series(&[t("a",2.,3.,0.),t("b",2.,3.,0.)],
            g(4.),&[5.],[0.,0.],[3.,3.]).unwrap();
        assert_eq!(a[0].status,InverseProjectionStatus::Insufficient);
        assert_eq!(a[0].voltage_v,None);
        let (_,b)=audit_and_project_inverse_series(&[t("a",2.,3.,0.),t("b",2.,3.,50.)],
            g(4.),&[1.],[0.,0.],[3.,3.]).unwrap();
        assert_eq!(b[0].status,InverseProjectionStatus::TrainingExcluded);
        assert_eq!(b[0].voltage_v,None);
    }
}
