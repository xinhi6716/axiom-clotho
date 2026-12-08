//! Commit both coupon roles to one training-only partition before any reading.
//! Within a cell this uses marginal current boxes: a retained contrast does
//! not prove that both coupon currents or the target can be attained jointly.
use crate::{
    iv_inverse_offset_coupon::{coupon_leaves, OffsetCouponPlan},
    iv_inverse_offset_forward::CurrentBound,
    iv_offset_coupon_condition::CouponLeaf,
    iv_offset_coupon_contrast::{coupon_contrast, ContrastNuisance},
    iv_offset_coupon_design::{rank_coupon_designs, CouponDesignPoint, CouponDesignReport},
};
use std::collections::HashSet;

pub struct OffsetCouponPairSpec<'a> {
    pub id: &'a str,
    pub active: usize,
    pub reference: usize,
}

pub struct PairedCouponLeaf {
    pub active_a: CurrentBound,
    pub reference_a: CurrentBound,
    pub linked: CouponLeaf,
}

pub struct PairedCouponDesign {
    pub id: String,
    pub leaves: Vec<PairedCouponLeaf>,
}

pub struct OffsetCouponPairPlan {
    pub designs: CouponDesignReport,
    pub pairs: Vec<PairedCouponDesign>,
}

pub fn build_offset_coupon_pairs(
    prior: &OffsetCouponPlan,
    specs: &[OffsetCouponPairSpec<'_>],
    nuisance: ContrastNuisance,
    error_a: f64,
    criterion_ordinal: usize,
) -> Result<OffsetCouponPairPlan, String> {
    if !(1..=16).contains(&specs.len()) || criterion_ordinal >= prior.target().len()
        || !error_a.is_finite() || error_a < 0.
    {
        return Err("Invalid pair roster, target design index, or contrast error radius".into());
    }
    // Validate even when training already excluded the entire domain.
    coupon_contrast([None, None], [None, None], nuisance)?;
    let mut ids = HashSet::new();
    let mut used = HashSet::new();
    let mut pairs = Vec::new();
    for s in specs {
        let all = prior.coupons();
        if s.id.trim().is_empty() || s.id.len() > 128 || !ids.insert(s.id)
            || s.active == s.reference || !used.insert((s.active, s.reference))
            || s.active >= all.len() || s.reference >= all.len()
        {
            return Err("Invalid or duplicate paired coupon identity or role".into());
        }
        if all[s.active][0].query_v != all[s.reference][0].query_v {
            return Err("Paired coupon roles must use the same registered voltage window".into());
        }
        let left = coupon_leaves(prior, s.active)?;
        let right = coupon_leaves(prior, s.reference)?;
        if !left.iter().map(|l| l.cell).eq(right.iter().map(|l| l.cell)) {
            return Err("Mismatched training partition for a coupon pair".into());
        }
        let leaves = left.into_iter().zip(right).map(|(mut l,r)| {
            let active_a = l.coupon_a[0];
            let reference_a = r.coupon_a[0];
            l.coupon_a[0] = coupon_contrast(active_a, reference_a, nuisance)?;
            Ok(PairedCouponLeaf { active_a, reference_a, linked: l })
        }).collect::<Result<Vec<_>, String>>()?;
        pairs.push(PairedCouponDesign { id: s.id.into(), leaves });
    }
    let ids: Vec<_> = pairs[0].leaves.iter().map(|l| l.linked.cell).collect();
    let at_target: Vec<_> = pairs[0].leaves.iter().map(|l| l.linked.target_a[criterion_ordinal]).collect();
    let designs = pairs.iter().map(|p| CouponDesignPoint {
        id:p.id.clone(), error_a, coupon_a:p.leaves.iter().map(|l| l.linked.coupon_a[0]).collect(),
    }).collect::<Vec<_>>();
    Ok(OffsetCouponPairPlan { designs:rank_coupon_designs(&ids,&at_target,&designs)?,pairs })
}
