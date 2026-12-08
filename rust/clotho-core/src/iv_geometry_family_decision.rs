//! First sampled crossings across named geometry predictions. A consensus
//! reflects only the specified finite families, never statistical coverage.
use crate::{iv_geometry_endpoint_audit::{paired_geometry_endpoints, GeometryEndpoint},
    iv_geometry_families::{GeometryFamilyCurrents, MAX_GEOMETRY_FAMILY_KNOTS}};

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum GeometryFamilyArm { Perimeter, Power, LogAffine, PerimeterArea }

impl GeometryFamilyArm {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Perimeter => "p1", Self::Power => "power",
            Self::LogAffine => "affine", Self::PerimeterArea => "periarea",
        }
    }
    fn select(self, r: &GeometryFamilyCurrents) -> Option<f64> {
        match self {
            Self::Perimeter => r.p1_a, Self::Power => r.power_a,
            Self::LogAffine => r.affine_a, Self::PerimeterArea => r.periarea_a,
        }
    }
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum FamilyDecision {
    Agreement(GeometryEndpoint),
    Disagreement,
    Unresolved,
}

#[derive(Clone,Debug,PartialEq,Eq)]
pub struct FamilyBranchDecision {
    pub branch: String,
    pub arms: Vec<(GeometryFamilyArm,GeometryEndpoint)>,
    pub decision: FamilyDecision,
}

/// Compare all declared arms at the same threshold and signed acquisition
/// knots. A disagreement between definite arms survives a third arm's HOLD;
/// otherwise a HOLD cannot be discarded to manufacture agreement.
pub fn compare_family_crossings(
    branches: &[String],
    predictions: &[GeometryFamilyCurrents],
    arms: &[GeometryFamilyArm],
    threshold_a: f64,
) -> Result<Vec<FamilyBranchDecision>,String> {
    if !(1..=MAX_GEOMETRY_FAMILY_KNOTS).contains(&branches.len())
        || branches.len()!=predictions.len()
        || !(2..=4).contains(&arms.len())
        || arms.iter().enumerate().any(|(i, arm)| arms[..i].contains(arm))
    {
        return Err("Family crossing comparison needs a valid roster and two to four distinct arms".into());
    }
    let mut result:Vec<FamilyBranchDecision> = Vec::new();
    for &arm in arms {
        let series:Vec<_> = predictions.iter().map(|r|arm.select(r)).collect();
        let ends = paired_geometry_endpoints(branches,&series,&series,threshold_a)?;
        if result.is_empty() {
            result = ends.iter().map(|e| FamilyBranchDecision {
                branch:e.branch.clone(), arms:Vec::with_capacity(arms.len()), decision:FamilyDecision::Unresolved,
            }).collect();
        }
        for (r,e) in result.iter_mut().zip(ends) {
            r.arms.push((arm,e.predicted));
        }
    }
    for row in &mut result {
        let mut known = row.arms.iter().map(|x|x.1).filter(|&e|e!=GeometryEndpoint::Hold);
        let first=known.next();
        row.decision = match first {
            Some(e) if known.any(|x|x!=e) => FamilyDecision::Disagreement,
            Some(e) if row.arms.iter().all(|x|x.1==e) => FamilyDecision::Agreement(e),
            _=>FamilyDecision::Unresolved,
        };
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use GeometryFamilyArm::*;
    fn row(p:Option<f64>,q:Option<f64>,r:Option<f64>)->GeometryFamilyCurrents {
        GeometryFamilyCurrents{p1_a:p,power_a:q,affine_a:r,periarea_a:None}
    }

    #[test]
    fn disagreement_is_visible_even_with_a_third_unresolved_arm() {
        let b=vec!["up".into(),"up".into()];
        let p=[row(Some(1.),Some(2.),None),row(Some(3.),Some(3.),Some(4.))];
        let r=compare_family_crossings(&b,&p,&[Power,Perimeter,LogAffine],2.).unwrap();
        assert_eq!(r[0].decision,FamilyDecision::Disagreement);
        assert_eq!(r[0].arms,vec![(Power,GeometryEndpoint::Hit(0)),
            (Perimeter,GeometryEndpoint::Hit(1)),(LogAffine,GeometryEndpoint::Hold)]);
    }

    #[test]
    fn no_hit_agreement_and_unknown_are_not_confused() {
        let b=vec!["up".into()];
        let p=[row(Some(-4.),Some(0.),None)];
        assert_eq!(compare_family_crossings(&b,&p,&[Power,Perimeter],1.).unwrap()[0].decision,
            FamilyDecision::Agreement(GeometryEndpoint::NoHit));
        assert_eq!(compare_family_crossings(&b,&p,&[Power,Perimeter,LogAffine],1.).unwrap()[0].decision,
            FamilyDecision::Unresolved);
        assert!(compare_family_crossings(&b,&p,&[Power,Power],1.).is_err());
    }

    #[test]
    fn known_earliest_hit_stays_known_with_missing_later_values() {
        let b=vec!["up".into(),"up".into(),"return".into()];
        let p=[row(Some(2.),Some(2.),None),row(None,None,None),row(Some(-8.),Some(2.),None)];
        let r=compare_family_crossings(&b,&p,&[Power,Perimeter],2.).unwrap();
        assert_eq!(r[0].decision,FamilyDecision::Agreement(GeometryEndpoint::Hit(0)));
        assert_eq!(r[1].decision,FamilyDecision::Disagreement);
        assert!(compare_family_crossings(&b,&p,&[Power,Perimeter],f64::NAN).is_err());
    }
}
