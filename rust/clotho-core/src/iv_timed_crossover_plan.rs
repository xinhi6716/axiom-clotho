//! Use the preregistered time functional on the forecast too, never select it
//! from observed current outcomes. Port/target boxes refer to one common cell
//! and include effects across the complete registered delivered-voltage bands.
use crate::{
    iv_crossover_target_plan::{build_crossover_target_plan,CrossoverTargetCell,CrossoverTargetPlan},
    iv_inverse_offset_forward::CurrentBound,
    iv_offset_coupon_condition::{condition_offset_coupon,CouponLeaf},
    iv_offset_coupon_contrast::{coupon_contrast,ContrastNuisance},
    iv_offset_coupon_design::{rank_coupon_designs,CouponDesignPoint},
    iv_weighted_port_crossover::{weighted_port_contrast,WeightedSchedule},
};
use std::collections::HashSet;

pub type TimedCrossoverPlan=CrossoverTargetPlan;

pub fn build_timed_crossover_plan(
    cells:&[CrossoverTargetCell],target_knots:usize,criterion_ordinal:usize,
    residue_a:CurrentBound,error_a:f64,weights:Option<&WeightedSchedule>,
)->Result<TimedCrossoverPlan,String>{
    let Some(schedule)=weights else {
        return build_crossover_target_plan(cells,target_knots,criterion_ordinal,residue_a,error_a);
    };
    if !(1..=128).contains(&target_knots)||criterion_ordinal>=target_knots||cells.len()>2048
        ||!error_a.is_finite()||error_a<0.
    {
        return Err("Invalid weighted crossover target roster, criterion, or contrast error".into());
    }
    weighted_port_contrast(schedule,[[None,None];2],residue_a)?;
    let mut ids=HashSet::new();
    let mut leaves=Vec::with_capacity(cells.len());
    for row in cells{
        if !ids.insert(row.cell)||row.target_a.len()!=target_knots{
            return Err("Duplicate or misaligned weighted crossover cell".into());
        }
        let port=|i:usize|{
            let p=row.ports[i];
            coupon_contrast(p.active_a,p.reference_a,ContrastNuisance{gain:p.gain,residue_a:[Some(0.);2]})
        };
        // Intermediate exact port enclosures are rounded outward before the
        // weighted average. This remains outward even with directional null
        // wings; overflowing physical contrasts may widen the final result.
        let contrast=weighted_port_contrast(schedule,[port(0)?,port(1)?],residue_a)?;
        leaves.push(CouponLeaf {cell:row.cell,coupon_a:vec![contrast],target_a:row.target_a.clone()});
    }
    let prior=condition_offset_coupon(&leaves,&[None],target_knots)?;
    let roster:Vec<_>=leaves.iter().map(|r|r.cell).collect();
    let targets:Vec<_>=leaves.iter().map(|r|r.target_a[criterion_ordinal]).collect();
    let design=rank_coupon_designs(&roster,&targets,&[CouponDesignPoint{
        id:"weighted_four".into(),error_a,coupon_a:leaves.iter().map(|r|r.coupon_a[0]).collect(),
    }])?;
    Ok(CrossoverTargetPlan {leaves,design,prior})
}
