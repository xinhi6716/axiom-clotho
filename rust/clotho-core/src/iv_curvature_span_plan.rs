//! Label-free selection of a two-aperture sampling span for a future point.
//! The acquisition and certified *worst* receipt schedule are external inputs,
//! not inferred from data. A candidate which can miss the issue cannot win.
use crate::{
    iv_forest_rational::Rat, iv_square_joint_exact_triplet::cf, iv_two_point_curvature::width_exact,
};
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct SpanCandidate {
    pub id: String,
    pub earlier_event_s: f64,
    pub earlier_receipt_by_s: f64,
    pub earlier_error: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct SpanDesign {
    pub design_at_s: f64,
    pub issue_at_s: f64,
    pub target_at_s: f64,
    pub recent_event_s: f64,
    pub recent_receipt_by_s: f64,
    pub recent_error: [f64; 2],
    pub curvature_cap: f64,
    pub bounds_available_at_s: f64,
    pub independent_bounds_and_receipt_guarantees_qualified: bool,
    pub fixed_baseline: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanWidth {
    pub id: String,
    /// Exact full width, as unsigned binary integer CF terms.
    pub timely_width_cf: Option<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanPlan {
    pub rows: Vec<SpanWidth>,
    pub selected: Option<String>,
    /// True only when a valid fixed baseline exists and the selected width is strictly smaller.
    pub strict_gain_over_fixed: bool,
}

fn id_is_valid(id: &str) -> bool {
    !id.is_empty() && id.len() <= 256 && id.trim() == id && !id.chars().any(char::is_control)
}
fn error_span(band: [f64; 2]) -> Result<Rat, &'static str> {
    if !band.into_iter().all(f64::is_finite) || band[0] > band[1] {
        return Err("expected a finite closed signed read-error band");
    }
    Ok(Rat::from_f64(band[1]).sub(&Rat::from_f64(band[0])))
}

pub fn plan_curvature_span(
    d: &SpanDesign,
    bank: &[SpanCandidate],
) -> Result<SpanPlan, &'static str> {
    if bank.is_empty() || bank.len() > 256 {
        return Err("expected between 1 and 256 equal-budget candidate spans");
    }
    if !id_is_valid(&d.fixed_baseline)
        || ![
            d.design_at_s,
            d.issue_at_s,
            d.target_at_s,
            d.recent_event_s,
            d.recent_receipt_by_s,
            d.curvature_cap,
            d.bounds_available_at_s,
        ]
        .into_iter()
        .all(f64::is_finite)
        || d.curvature_cap < 0.
        || !(d.design_at_s < d.recent_event_s
            && d.recent_event_s <= d.recent_receipt_by_s
            && d.issue_at_s < d.target_at_s)
    {
        return Err("invalid design, recent event, receipt, issue, or future target");
    }
    let f = Rat::from_f64;
    let target_lead = f(d.target_at_s).sub(&f(d.recent_event_s));
    let cap = f(d.curvature_cap);
    let recent = error_span(d.recent_error)?;
    let base_ready = d.independent_bounds_and_receipt_guarantees_qualified
        && d.bounds_available_at_s < d.design_at_s
        && d.recent_receipt_by_s < d.issue_at_s;
    let mut rows = Vec::new();
    let mut identities = BTreeSet::new();
    let mut best: Option<(Rat, &str)> = None;
    let mut base: Option<Rat> = None;
    for c in bank {
        if !id_is_valid(&c.id) || !identities.insert(c.id.as_str()) {
            return Err("invalid or duplicate candidate identity");
        }
        if !c.earlier_event_s.is_finite()
            || !c.earlier_receipt_by_s.is_finite()
            || !(d.design_at_s < c.earlier_event_s
                && c.earlier_event_s < d.recent_event_s
                && c.earlier_event_s <= c.earlier_receipt_by_s)
        {
            return Err("candidate event must be scheduled between design and recent event");
        }
        let early = error_span(c.earlier_error)?;
        let mut encoded = None;
        if base_ready && c.earlier_receipt_by_s < d.issue_at_s {
            let h = f(d.recent_event_s).sub(&f(c.earlier_event_s));
            let w = width_exact(&h, &target_lead, &cap, [&early, &recent]);
            encoded = Some(cf(&w).1);
            if c.id == d.fixed_baseline {
                base = Some(w.clone());
            }
            if best
                .as_ref()
                .map_or(true, |(b, key)| (&w, c.id.as_str()) < (b, *key))
            {
                best = Some((w, c.id.as_str()));
            }
        }
        rows.push(SpanWidth {
            id: c.id.clone(),
            timely_width_cf: encoded,
        });
    }
    if !identities.contains(d.fixed_baseline.as_str()) {
        return Err("fixed comparison candidate must appear exactly once");
    }
    rows.sort_by(|a, b| a.id.cmp(&b.id));
    let strict_gain = matches!((&best, &base), (Some((width,_)),Some(fixed)) if width < fixed);
    Ok(SpanPlan {
        rows,
        selected: best.map(|(_, id)| id.to_string()),
        strict_gain_over_fixed: strict_gain,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (SpanDesign, Vec<SpanCandidate>) {
        let d = SpanDesign {
            design_at_s: -2.,
            issue_at_s: 0.125,
            target_at_s: 0.25,
            recent_event_s: 0.,
            recent_receipt_by_s: 0.,
            recent_error: [-0.0625, 0.0625],
            curvature_cap: 1.,
            bounds_available_at_s: -3.,
            independent_bounds_and_receipt_guarantees_qualified: true,
            fixed_baseline: "short".into(),
        };
        let bank = [("short", -0.25), ("middle", -0.50), ("long", -1.)]
            .into_iter()
            .map(|(id, t)| SpanCandidate {
                id: id.into(),
                earlier_event_s: t,
                earlier_receipt_by_s: t,
                earlier_error: d.recent_error,
            })
            .collect();
        (d, bank)
    }
    #[test]
    fn minimizes_exact_full_width_between_noise_and_curvature() {
        let (d, mut bank) = fixture();
        let a = plan_curvature_span(&d, &bank).unwrap();
        assert_eq!(a.selected.as_deref(), Some("middle"));
        assert!(a.strict_gain_over_fixed);
        assert_eq!(
            a.rows[1].timely_width_cf,
            Some(cf(&Rat::from_f64(7. / 16.)).1)
        );
        bank.reverse();
        assert_eq!(plan_curvature_span(&d, &bank).unwrap(), a);
    }
    #[test]
    fn late_or_unproved_receipt_never_wins_and_missing_baseline_is_not_gain() {
        let (mut d, mut bank) = fixture();
        bank[1].earlier_receipt_by_s = d.issue_at_s;
        let a = plan_curvature_span(&d, &bank).unwrap();
        assert_eq!(a.selected.as_deref(), Some("long"));
        assert!(!a.strict_gain_over_fixed);
        assert!(a.rows[1].timely_width_cf.is_none());
        bank[0].earlier_receipt_by_s = d.issue_at_s;
        let a = plan_curvature_span(&d, &bank).unwrap();
        assert_eq!(a.selected.as_deref(), Some("long"));
        assert!(!a.strict_gain_over_fixed);
        d.independent_bounds_and_receipt_guarantees_qualified = false;
        assert!(plan_curvature_span(&d, &bank).unwrap().selected.is_none());
    }
}
