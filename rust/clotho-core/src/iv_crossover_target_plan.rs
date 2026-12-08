//! Plan and freeze crossover calibration from caller-declared, aligned
//! training alternatives. It does not infer a path, refit the model or check
//! the provenance of a current box. Target outcomes never enter this API.
use crate::{
    iv_inverse_offset_forward::CurrentBound,
    iv_offset_coupon_condition::{condition_offset_coupon, CouponCondition, CouponLeaf},
    iv_offset_coupon_design::{rank_coupon_designs, CouponDesignPoint, CouponDesignReport},
    iv_port_crossover::{port_crossover_contrast, PortCouponBand},
};
use std::collections::HashSet;

pub struct CrossoverTargetCell {
    pub cell: usize,
    /// Same physical alternative and same registered bias at both ports.
    pub ports: [PortCouponBand; 2],
    pub target_a: Vec<CurrentBound>,
}

pub struct CrossoverTargetPlan {
    pub leaves: Vec<CouponLeaf>,
    pub design: CouponDesignReport,
    pub prior: CouponCondition,
}

/// Compile one preregistered A/P1, B/P1, B/P2, A/P2 design. The error radius
/// describing the future contrast is distinct from the path-specific bounds
/// and the after-average, uncancelled physical residue. Each cell may have
/// different nuisance ranges if the training model supplies them. A finite
/// rank is an outer-box property, not evidence that the path is calibrated.
pub fn build_crossover_target_plan(
    cells: &[CrossoverTargetCell],
    target_knots: usize,
    criterion_ordinal: usize,
    residue_a: CurrentBound,
    error_a: f64,
) -> Result<CrossoverTargetPlan, String> {
    if !(1..=128).contains(&target_knots) || criterion_ordinal >= target_knots
        || cells.len() > 2048 || !error_a.is_finite() || error_a < 0.0
    {
        return Err("Invalid crossover target roster, design position, or contrast-error radius".into());
    }
    let unknown = PortCouponBand { active_a: [None,None], reference_a: [None,None], gain:[1.,1.] };
    port_crossover_contrast([unknown;2], residue_a)?;
    let mut seen=HashSet::new();
    let mut leaves=Vec::with_capacity(cells.len());
    for c in cells {
        if !seen.insert(c.cell)||c.target_a.len()!=target_knots {
            return Err("Duplicate training cell or misaligned crossover target knots".into());
        }
        let contrast=port_crossover_contrast(c.ports,residue_a)?;
        leaves.push(CouponLeaf {cell:c.cell,coupon_a:vec![contrast],target_a:c.target_a.clone()});
    }
    // Validate current boxes even if the design has no finite certificate.
    let prior=condition_offset_coupon(&leaves,&[None],target_knots)?;
    let ids:Vec<_>=leaves.iter().map(|l| l.cell).collect();
    let target:Vec<_>=leaves.iter().map(|l| l.target_a[criterion_ordinal]).collect();
    let design=rank_coupon_designs(&ids,&target,&[CouponDesignPoint {
        id:"crossed_ports".into(),error_a,coupon_a:leaves.iter().map(|l| l.coupon_a[0]).collect(),
    }])?;
    Ok(CrossoverTargetPlan {leaves,design,prior})
}
