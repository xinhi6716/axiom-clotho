//! Necessary fixed-current-density constraints for a common static transport
//! law with shared lead resistance and bounded conformal rectangular offset.
//! Interval correlations are relaxed; outer compatibility is not a fit or
//! identification. A common specific contact resistance cancels analytically.
use crate::{
    iv_effective_geometry::{effective_area_bounds,effective_area_difference,outward_difference,
        outward_product,EffectiveGeometry},
    iv_inverse_series_support::{intersect_series_support,SeriesConstraint,SeriesSupport},
    iv_monotone_inverse::{inverse_monotone_bracket,MonotoneSample},
};
use std::collections::{BTreeSet,HashSet};

#[derive(Clone,Debug)]
pub struct InverseSeriesTrace {
    pub id:String,
    pub geometry:EffectiveGeometry,
    pub samples:Vec<MonotoneSample>,
}
#[derive(Clone,Debug)]
pub struct InverseSeriesRow {
    pub density_a_per_um2:f64,
    pub j:usize,
    pub k:usize,
    pub constraint:SeriesConstraint,
}
#[derive(Clone,Debug)]
pub struct InverseDensityBrackets {
    pub density_a_per_um2:f64,
    pub voltage_v:Vec<[Option<f64>;2]>,
}
#[derive(Clone,Debug)]
pub struct InverseSeriesAudit {
    pub rows:Vec<InverseSeriesRow>,
    pub expected_rows:usize,
    pub brackets:Vec<InverseDensityBrackets>,
    pub support:SeriesSupport,
}

pub(crate) fn closed(x:[f64;2])->bool {
    x[0].is_finite() && x[1].is_finite() && x[0]<=x[1]
}

pub(crate) fn valid_geometry(g:EffectiveGeometry)->bool {
    closed(g.area_um2) && closed(g.perimeter_um) && g.area_um2[0]>0. && g.perimeter_um[0]>0.
}

pub(crate) fn full_inverse(x:[Option<f64>;2])->Option<[f64;2]> {
    match x { [Some(lo),Some(hi)] if closed([lo,hi])=>Some([lo,hi]),_=>None }
}

/// Invalid input is an error. Unavailable supports are retained as HOLD,
/// never fabricated by interpolation. Each j,k row is an independently
/// relaxed constraint for the same declared shared resistance.
pub fn audit_inverse_series(
    traces:&[InverseSeriesTrace],density:&[f64],delta_um:[f64;2],rs_ohm:[f64;2],
)->Result<InverseSeriesAudit,String>{
    if !(2..=16).contains(&traces.len()) || !(1..=128).contains(&density.len())
        || !closed(delta_um) || !closed(rs_ohm) || rs_ohm[0]<0.
    {
        return Err("Invalid inverse-series roster or declared parameter box".into());
    }
    let mut ids=BTreeSet::new();
    let mut area=Vec::with_capacity(traces.len());
    for t in traces {
        if t.id.trim().is_empty() || t.id.len()>128 || !ids.insert(&t.id)
            || !valid_geometry(t.geometry) || !(1..=4096).contains(&t.samples.len())
        {
            return Err("Invalid inverse-series trace geometry, identity, or sample shape".into());
        }
        // Validate even when a geometry is unusable or a target is out of range.
        inverse_monotone_bracket(&t.samples,[0.,0.])?;
        area.push(effective_area_bounds(t.geometry,delta_um).ok().filter(|a|a[0]>0.0));
    }
    let mut unique=HashSet::new();
    if density.iter().any(|q|!q.is_finite() || *q==0.0 || !unique.insert(q.to_bits())) {
        return Err("Densities must be finite, nonzero and distinct".into());
    }
    let expected_rows=density.len()*traces.len()*(traces.len()-1)/2;
    let mut rows=Vec::new();
    let mut brackets=Vec::with_capacity(density.len());
    for &q in density {
        let mut voltage_v=Vec::with_capacity(traces.len());
        for (t,a) in traces.iter().zip(&area) {
            let Some(target)=a.and_then(|x|outward_product([q,q],x).ok()) else {
                voltage_v.push([None,None]); continue;
            };
            voltage_v.push(inverse_monotone_bracket(&t.samples,target)?);
        }
        for j in 1..traces.len() {
            for k in 0..j {
                let (Some(vj),Some(vk))=(full_inverse(voltage_v[j]),full_inverse(voltage_v[k]))
                    else {continue;};
                let Ok(c)=effective_area_difference(traces[j].geometry,traces[k].geometry,delta_um)
                    .and_then(|a|outward_product([q,q],a)) else {continue;};
                let Ok(v)=outward_difference(vj,vk) else {continue;};
                rows.push(InverseSeriesRow {density_a_per_um2:q,j,k,
                    constraint:SeriesConstraint{coefficient:c,voltage_v:v}});
            }
        }
        brackets.push(InverseDensityBrackets{density_a_per_um2:q,voltage_v});
    }
    let constraints:Vec<_>=rows.iter().map(|r|r.constraint).collect();
    let support=intersect_series_support(&constraints,rs_ohm)?;
    Ok(InverseSeriesAudit{rows,expected_rows,brackets,support})
}

#[cfg(test)]
mod tests{
    use super::*;
    fn t(id:&str,area:f64,v0:f64)->InverseSeriesTrace {
        InverseSeriesTrace{id:id.into(),geometry:EffectiveGeometry{area_um2:[area,area],perimeter_um:[12.,12.]},
            samples:[-2.,-1.,0.,1.,2.].into_iter().map(|q|MonotoneSample{voltage_v:[v0+q,v0+q],
                current_a:[q*area,q*area]}).collect()}
    }

    #[test]
    fn unknown_support_is_not_a_contradiction(){
        let tr=[t("a",2.,0.),t("c",4.,0.)];
        let result=audit_inverse_series(&tr,&[100.],[0.,0.],[0.,0.]).unwrap();
        assert_eq!(result.expected_rows,1);
        assert!(result.rows.is_empty());
        assert!(matches!(result.support,SeriesSupport::Feasible{..}));
        assert!(result.brackets[0].voltage_v.iter().all(|v|v[1].is_none()));
    }

    #[test]
    fn voltage_difference_infeasible_even_with_padded_monotone_brackets(){
        let tr=[t("a",2.,0.),t("c",2.,10.)];
        let result=audit_inverse_series(&tr,&[-1.,1.],[0.,0.],[0.,100.]).unwrap();
        assert_eq!(result.rows.len(),2);
        assert!(result.rows.iter().all(|r|r.constraint.coefficient==[0.,0.]));
        assert!(matches!(result.support,SeriesSupport::Contradiction{..}));
    }

    #[test]
    fn reject_label_alias_density_duplicates_and_invalid_geometry(){
        assert!(audit_inverse_series(&[t("a",2.,0.),t("a",5.,0.)],&[1.],[0.,0.],[0.,1.]).is_err());
        assert!(audit_inverse_series(&[t("a",2.,0.),t("b",5.,0.)],&[1.,1.],[0.,0.],[0.,1.]).is_err());
        assert!(audit_inverse_series(&[t("a",2.,0.),t("b",0.,0.)],&[1.],[0.,0.],[0.,1.]).is_err());
    }
}
