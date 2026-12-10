//! Realized report section with a single simultaneous bounded common error.
//! Distinct from planning the worst case over as-yet-unseen common reports.
//!
//! Embed eta as one extra finite increment, with a compensating increment
//! -eta, both of cap max(|lo|,|hi|). Two exact structural constraints enforce
//! their sum zero and eta in [lo,hi]. Thus original endpoint displacement is
//! unchanged. Physical rows have their original coefficients plus (s_i,0).
//! This is a bijection on feasible states: no midpoint subtraction in f64,
//! multiplication of a floating-point offset, or row-wise error inflation.

use crate::iv_finite_reference_fusion::FiniteReferenceRow;
use crate::iv_finite_reference_section::{condition_finite_references, ObservedReference};
use crate::iv_forest_rational::Rat;
use crate::iv_fusion_shared_nuisance::SharedNuisanceRow;
use crate::iv_swapped_reference::Exact;

pub struct SharedNuisanceObservation {
    pub row: SharedNuisanceRow,
    pub report: f64,
}
pub struct SharedSectionWitness {
    pub target_values: [Exact; 2],
    pub increments: [Vec<Exact>; 2],
    pub nuisance: [Exact; 2],
    pub residuals: [Vec<Exact>; 2],
}
pub struct SharedNuisanceSection {
    pub status: &'static str,
    pub witness: Option<SharedSectionWitness>,
}
fn hold(status: &'static str) -> SharedNuisanceSection {
    SharedNuisanceSection { status, witness: None }
}

/// Exact attainable target interval given the supplied finite reports. No
/// retraining or substitution for absent rows. Order means lower-target then
/// upper-target path; residuals use input order. Does not attest availability.
pub fn condition_shared_nuisance(caps: &[f64], delta: f64, target: &[f64], nuisance: [f64; 2],
                                 observations: &[SharedNuisanceObservation], qualified: bool)
    -> Result<SharedNuisanceSection, String>
{
    let n = caps.len();
    let band = |v: [f64;2]| v[0].is_finite() && v[1].is_finite() && v[0] <= v[1];
    if n == 0 || target.len() != n || !delta.is_finite() || !band(nuisance)
        || caps.iter().any(|x| !x.is_finite() || *x<0.) || target.iter().any(|x| !x.is_finite())
        || observations.iter().any(|r| !r.report.is_finite() || !r.row.sensitivity.is_finite()
            || !band(r.row.residual) || r.row.coefficients.len()!=n
            || r.row.coefficients.iter().any(|x| !x.is_finite())) {
        return Err("Invalid observed shared-nuisance section".into());
    }
    if !qualified { return Ok(hold("HOLD_UNQUALIFIED")); }
    if n>14 || observations.len()>14 { return Ok(hold("HOLD_EXACT_WORK_LIMIT")); }
    let capacity = caps.iter().fold(Rat::from_i64(0),|s,c|s.add(&Rat::from_f64(*c)));
    if Rat::from_f64(delta.abs())>capacity { return Ok(hold("INFEASIBLE_ENDPOINTS")); }
    let eta_cap = nuisance[0].abs().max(nuisance[1].abs());
    let mut c=caps.to_vec(); c.extend([eta_cap,eta_cap]);
    let mut a=target.to_vec(); a.extend([0.,0.]);
    let observed=|coefficients:Vec<f64>, error, report| ObservedReference {
        row:FiniteReferenceRow {coefficients,raw_offset:0.,error}, report,
    };
    let mut rows:Vec<_> = observations.iter().map(|x| {
        let mut b=x.row.coefficients.clone();
        b.extend([x.row.sensitivity,0.]);
        observed(b,x.row.residual,x.report)
    }).collect();
    let mut balance=vec![0.;n+2];
    balance[n]=1.; balance[n+1]=1.;
    rows.push(observed(balance,[0.,0.],0.));
    let mut bound=vec![0.;n+2]; bound[n]=-1.;
    rows.push(observed(bound,nuisance,0.));
    let result=condition_finite_references(&c,delta,&a,0.,&rows,true)?;
    let Some(w)=result.incumbent else { return Ok(hold(result.status)); };
    let nuisance=std::array::from_fn(|i| w.increments[i][n].clone());
    let mut increments=w.increments;
    let mut residuals=w.errors;
    for d in &mut increments { d.truncate(n); }
    for e in &mut residuals { e.truncate(observations.len()); }
    Ok(SharedNuisanceSection {status:result.status, witness:Some(SharedSectionWitness {
        target_values:w.target_values,increments,nuisance,residuals,
    })})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_joint_exact_triplet::cf;
    fn obs(b:f64, s:f64, v:f64, e:[f64;2])->SharedNuisanceObservation {
        SharedNuisanceObservation{row:SharedNuisanceRow{coefficients:vec![b,0.],sensitivity:s,residual:e},report:v}
    }
    #[test]
    fn common_mode_mean_can_reject_even_when_report_difference_fits() {
        let case=|v:f64| condition_shared_nuisance(&[1.,1.],0.,&[1.,0.],[-1.,1.],
            &[obs(1.,1.,v,[-0.0625,0.0625]),obs(-1.,1.,v,[-0.0625,0.0625])],true).unwrap();
        let w=case(1.0625).witness.unwrap(); let z=cf(&Rat::from_i64(0));let o=cf(&Rat::from_i64(1));
        assert_eq!(w.target_values,[z.clone(),z.clone()]);assert_eq!(w.nuisance,[o.clone(),o]);
        for d in w.increments {assert_eq!(d,vec![z.clone(),z.clone()]);}
        for e in w.residuals {assert_eq!(e,vec![cf(&Rat::from_f64(0.0625));2]);}
        assert_eq!(case(1.125).status,"INFEASIBLE_COMMON_REPORTS");
    }
    #[test]
    fn sparse_extrema_replay_shifted_signed_nuisance_and_residuals() {
        let w=condition_shared_nuisance(&[4.,4.],1.,&[1.,0.],[1.,2.],
            &[obs(1.,-2.,-2.,[0.25,0.50])],true).unwrap().witness.unwrap();
        // d0= -2+2*eta-e, intersect pinned admissible d0 in [-3,4].
        assert_eq!(w.target_values,[cf(&Rat::from_f64(-0.50)),cf(&Rat::from_f64(1.75))]);
        assert_eq!(w.nuisance,[cf(&Rat::from_i64(1)),cf(&Rat::from_i64(2))]);
        assert_eq!(w.residuals[0],vec![cf(&Rat::from_f64(0.50))]);
        assert_eq!(w.residuals[1],vec![cf(&Rat::from_f64(0.25))]);
        assert_eq!(w.increments[1][1],cf(&Rat::from_f64(-0.75)));
    }
    #[test]
    fn no_receipts_prior_hold_and_impossible_original_endpoint_are_separate() {
        let q=condition_shared_nuisance(&[1.,1.],0.,&[1.,0.],[1.,2.],&[],true).unwrap().witness.unwrap();
        assert_eq!(q.target_values,[cf(&Rat::from_i64(-1)),cf(&Rat::from_i64(1))]);
        assert!(q.residuals.iter().all(Vec::is_empty));
        assert_eq!(condition_shared_nuisance(&[1.],5.,&[1.],[-50.,50.],&[],true).unwrap().status,"INFEASIBLE_ENDPOINTS");
        assert_eq!(condition_shared_nuisance(&[1.;15],0.,&[1.;15],[-1.,1.],&[],true).unwrap().status,"HOLD_EXACT_WORK_LIMIT");
        assert_eq!(condition_shared_nuisance(&[1.],0.,&[1.],[-1.,1.],&[],false).unwrap().status,"HOLD_UNQUALIFIED");
        assert!(condition_shared_nuisance(&[1.],0.,&[1.],[2.,1.],&[],false).is_err());
    }
}
