//! Compare predeclared geometry families using the same two signed training
//! summaries. Agreement at the anchors does not identify the family.
use crate::{
    iv_geometry_log_affine::predict_log_affine,
    iv_geometry_periarea::{fit_perimeter_area, predict_perimeter_area},
    iv_geometry_residual::{fit_two_anchor_residual, predict_geometry_residual},
    iv_geometry_residual_model::RESIDUAL_FLOOR_A,
};
use std::collections::{BTreeSet, HashSet};

pub const MAX_GEOMETRY_FAMILY_KNOTS: usize = 4096;

#[derive(Clone, Debug, PartialEq)]
pub struct FamilyAnchorKnot {
    pub branch: String,
    pub voltage_v: f64,
    pub low_a: f64,
    pub high_a: f64,
}

/// Signed amperes, with structural non-applicability explicit for each arm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryFamilyCurrents {
    pub p1_a: Option<f64>,
    pub power_a: Option<f64>,
    pub affine_a: Option<f64>,
    pub periarea_a: Option<f64>,
}

pub fn compare_geometry_families(
    low_d: f64,
    high_d: f64,
    query_d: f64,
    knots: &[FamilyAnchorKnot],
) -> Result<Vec<GeometryFamilyCurrents>, String> {
    if ![low_d, high_d, query_d].into_iter().all(|d| d.is_finite() && d > 0.0)
        || low_d >= high_d
        || !(1..=MAX_GEOMETRY_FAMILY_KNOTS).contains(&knots.len())
    {
        return Err("Invalid geometry-family diameters or roster size".into());
    }
    let mut seen = BTreeSet::new();
    let mut branch = "";
    let mut voltage_bits = HashSet::new();
    for knot in knots {
        if knot.branch.trim().is_empty()
            || knot.branch.len() > 128
            || ![knot.voltage_v, knot.low_a, knot.high_a].into_iter().all(f64::is_finite)
        {
            return Err("Invalid geometry-family branch, voltage, or anchor current".into());
        }
        if branch != knot.branch {
            branch = &knot.branch;
            voltage_bits.clear();
            if !seen.insert(branch) {
                return Err("Each geometry-family branch must occupy one contiguous run".into());
            }
        }
        let bits = if knot.voltage_v == 0.0 { 0 } else { knot.voltage_v.to_bits() };
        if !voltage_bits.insert(bits) {
            return Err("Duplicate voltage within a geometry-family branch".into());
        }
    }
    knots.iter().map(|k| -> Result<_,String> {
        let residual = fit_two_anchor_residual(low_d, k.low_a, high_d, k.high_a, RESIDUAL_FLOOR_A)?;
        let p1_a = residual.as_ref().map(|p| predict_geometry_residual(p, query_d, 1.0)).transpose()?;
        let power_a = residual.as_ref().map(|p| predict_geometry_residual(p, query_d, p.exponent)).transpose()?;
        let affine_a = predict_log_affine(low_d,k.low_a,high_d,k.high_a,query_d)?;
        let periarea = fit_perimeter_area(low_d,k.low_a,high_d,k.high_a)?;
        let periarea_a = periarea.as_ref().map(|p| predict_perimeter_area(p,query_d)).transpose()?;
        Ok(GeometryFamilyCurrents { p1_a, power_a, affine_a, periarea_a })
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(branch:&str, voltage_v:f64, low_a:f64, high_a:f64) -> FamilyAnchorKnot {
        FamilyAnchorKnot{branch:branch.into(), voltage_v, low_a, high_a}
    }

    #[test]
    fn signed_outer_families_are_not_identified_by_the_same_anchors() {
        let knots = [k("up", 1., 1., 3.), k("back", 1., -1., -3.)];
        let c = compare_geometry_families(1.,2.,4.,&knots).unwrap();
        for (r,s) in c.iter().zip([1.0,-1.0]) {
            assert!((r.p1_a.unwrap() - s * 2.0 * 6.0_f64.sqrt()).abs() < 1e-12);
            assert!((r.power_a.unwrap() - s * 9.).abs() < 1e-12);
            assert!((r.periarea_a.unwrap() - s * 10.).abs() < 1e-12);
            assert_eq!(r.affine_a,None);
        }
    }

    #[test]
    fn a_zero_crossing_is_not_a_supported_zero_for_other_families() {
        let c=compare_geometry_families(1.,4.,2.,&[k("up",0.3,1.,-1.)]).unwrap();
        assert!(c[0].affine_a.unwrap().abs() < 1e-15);
        assert_eq!(c[0].power_a,None);
        assert_eq!(c[0].p1_a,None);
        assert_eq!(c[0].periarea_a,None);
    }

    #[test]
    fn roster_rejects_noncontiguous_branches_and_signed_zero_aliases() {
        assert!(compare_geometry_families(1.,2.,1.,&[
            k("up",0.1,1.,2.),k("back",0.1,1.,2.),k("up",0.2,1.,2.)
        ]).is_err());
        assert!(compare_geometry_families(1.,2.,1.,&[
            k("up",0.,1.,2.),k("up",-0.,1.,2.)
        ]).is_err());
        assert!(compare_geometry_families(1.,2.,1.,&[
            k("up",0.,1.,2.),k("back",-0.,1.,2.)
        ]).is_ok());
    }
}
