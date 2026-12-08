//! Plan an auxiliary measurement on a separate declared coupon, never the
//! held target. Project every device on one training-only offset partition.
use crate::{
    iv_effective_geometry::EffectiveGeometry,
    iv_interval_partition::PartitionStatus,
    iv_inverse_offset_forward::{
        project_forward_inverse_offset, validate_forward_inputs, CurrentBound, OffsetForwardResult,
    },
    iv_inverse_offset_search::{search_inverse_offset, InverseOffsetConfig, InverseOffsetSearch},
    iv_inverse_series_audit::InverseSeriesTrace,
    iv_offset_coupon_condition::CouponLeaf,
    iv_offset_coupon_design::{rank_coupon_designs, CouponDesignPoint, CouponDesignReport},
};
use std::collections::HashSet;

pub struct OffsetCouponDevice<'a> {
    pub id: &'a str,
    pub geometry: EffectiveGeometry,
    pub query_v: &'a [[f64; 2]],
}

pub struct OffsetCouponPlan {
    search: InverseOffsetSearch,
    target: Vec<OffsetForwardResult>,
    coupons: Vec<Vec<OffsetForwardResult>>,
    design: CouponDesignReport,
}

impl OffsetCouponPlan {
    pub fn search(&self) -> &InverseOffsetSearch { &self.search }
    pub fn target(&self) -> &[OffsetForwardResult] { &self.target }
    pub fn coupons(&self) -> &[Vec<OffsetForwardResult>] { &self.coupons }
    pub fn design(&self) -> &CouponDesignReport { &self.design }
}

/// Distinct declared source/target/coupon IDs guard accidental role mixing.
/// This does not verify the physical identity or metrology of the samples.
pub fn plan_offset_coupons(
    traces: &[InverseSeriesTrace], densities: &[f64], cfg: InverseOffsetConfig,
    target: OffsetCouponDevice<'_>, coupons: &[OffsetCouponDevice<'_>],
    calibration_error_a: f64, criterion_ordinal: usize,
) -> Result<OffsetCouponPlan, String> {
    if !(1..=16).contains(&coupons.len()) || criterion_ordinal >= target.query_v.len()
        || !calibration_error_a.is_finite() || calibration_error_a < 0.
    {
        return Err("Invalid coupon count, target design ordinal, or calibration error".into());
    }
    let mut ids: HashSet<&str> = traces.iter().map(|t| t.id.as_str()).collect();
    for d in std::iter::once(&target).chain(coupons) {
        if d.id.trim().is_empty() || d.id.len() > 128 || !ids.insert(d.id) {
            return Err("Source, target, and coupon IDs must be distinct and nonblank".into());
        }
        validate_forward_inputs(densities, cfg, d.geometry, d.query_v)?;
    }
    if coupons.iter().any(|c| c.query_v.len() != 1) {
        return Err("Each candidate coupon must register exactly one voltage window".into());
    }
    let rows = traces.iter().fold(0usize, |v, t| v.saturating_add(t.samples.len()));
    // A common search is performed once. Each target or coupon projection
    // still re-audits the training restrictions at each surviving leaf.
    let work = rows.saturating_mul(densities.len().saturating_add(1))
        .saturating_mul(cfg.max_leaves).saturating_mul(coupons.len() + 3);
    if work > 64_000_000 {
        return Err("Coupon plan exceeds the aggregate projection budget".into());
    }
    let search = search_inverse_offset(traces, densities, cfg)?;
    let cells: Vec<_> = search.cells.iter().enumerate()
        .filter_map(|(k, c)| (c.status != PartitionStatus::Excluded).then_some(k)).collect();
    let target = project_forward_inverse_offset(traces, densities, cfg, target.geometry, target.query_v, &search)?;
    let points = coupons.iter().map(|d| {
        project_forward_inverse_offset(traces, densities, cfg, d.geometry, d.query_v, &search)
    }).collect::<Result<Vec<_>, _>>()?;
    let get = |r: &OffsetForwardResult| -> Result<Vec<CurrentBound>, String> {
        if !r.alternatives.iter().map(|a| a.cell).eq(cells.iter().copied()) {
            return Err("Coupon projections do not share one training cell roster".into());
        }
        Ok(r.alternatives.iter().map(|a| a.current_a).collect())
    };
    for r in &target { get(r)?; }
    let target_a = get(&target[criterion_ordinal])?;
    let candidates = coupons.iter().zip(&points).map(|(d, p)| Ok(CouponDesignPoint {
        id: d.id.into(), error_a: calibration_error_a, coupon_a: get(&p[0])?,
    })).collect::<Result<Vec<_>, String>>()?;
    let design = rank_coupon_designs(&cells, &target_a, &candidates)?;
    Ok(OffsetCouponPlan { search, target, coupons: points, design })
}

/// Extract immutable bounds by a registered coupon ordinal. The held input
/// contributes no current labels to either this extraction or design ranking.
pub fn coupon_leaves(plan: &OffsetCouponPlan, coupon_ordinal: usize) -> Result<Vec<CouponLeaf>, String> {
    let p = plan.coupons.get(coupon_ordinal).ok_or("Unknown coupon ordinal")?;
    Ok(p[0].alternatives.iter().enumerate().map(|(i, a)| CouponLeaf {
        cell: a.cell,
        coupon_a: vec![a.current_a],
        target_a: plan.target.iter().map(|r| r.alternatives[i].current_a).collect(),
    }).collect())
}
