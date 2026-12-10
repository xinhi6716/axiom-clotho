//! Choose a truly prospective acquisition window from an equal-cost finite bank.
//! The target operator is held fixed. Compare the actual signed moment bound
//! with a planner that converts each average to an uncertain point separately.
use crate::{
    iv_curvature_aperture::{design_widths, AcquisitionWindow},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct ApertureAction {
    pub id: String,
    pub window: AcquisitionWindow,
    pub receipt_by_s: f64,
    pub error: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct ApertureBank {
    pub design_at_s: f64,
    pub issue_at_s: f64,
    pub bounds_available_at_s: f64,
    pub qualified_design: bool,
    pub curvature_cap: f64,
    pub recent_window: AcquisitionWindow,
    pub recent_receipt_by_s: f64,
    pub recent_error: [f64; 2],
    pub target_window: AcquisitionWindow,
    pub fixed_baseline: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApertureWidth {
    pub id: String,
    pub sharp_width_cf: Option<Exact>,
    pub converted_width_cf: Option<Exact>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AperturePlan {
    pub status: &'static str,
    pub rows: Vec<ApertureWidth>,
    pub selected: Option<String>,
    pub converted_selected: Option<String>,
    pub sharp_gain_over_fixed: bool,
    pub sharp_gain_over_converted_choice: bool,
}

fn valid_id(x: &str) -> bool {
    !x.is_empty() && x.len() <= 256 && x.trim() == x && !x.chars().any(char::is_control)
}

pub fn plan_aperture_bank(
    d: &ApertureBank,
    bank: &[ApertureAction],
) -> Result<AperturePlan, String> {
    if bank.is_empty() || bank.len() > 64 || !valid_id(&d.fixed_baseline) {
        return Err("Require 1..=64 explicit actions and a registered fixed baseline".into());
    }
    let mut ids = BTreeSet::new();
    for c in bank {
        if !valid_id(&c.id) || !ids.insert(c.id.as_str()) {
            return Err("Duplicate or invalid aperture action".into());
        }
    }
    if !ids.contains(d.fixed_baseline.as_str()) {
        return Err("The fixed baseline must be a registered bank member".into());
    }
    if ![d.design_at_s, d.issue_at_s, d.bounds_available_at_s]
        .iter()
        .all(|x| x.is_finite())
        || d.design_at_s >= d.issue_at_s
    {
        return Err("Need finite design strictly before issue".into());
    }
    let blank = |status| {
        let rows = ids
            .iter()
            .map(|id| ApertureWidth {
                id: (*id).to_string(),
                sharp_width_cf: None,
                converted_width_cf: None,
            })
            .collect();
        AperturePlan {
            status,
            rows,
            selected: None,
            converted_selected: None,
            sharp_gain_over_fixed: false,
            sharp_gain_over_converted_choice: false,
        }
    };
    if !d.qualified_design || d.bounds_available_at_s >= d.design_at_s {
        return Ok(blank("hold_unqualified_design"));
    }
    let [t0, _] = d.target_window.support_s()?;
    let [b0, b1] = d.recent_window.support_s()?;
    if !d.recent_receipt_by_s.is_finite()
        || d.recent_receipt_by_s < b1
        || d.design_at_s >= b0
        || d.issue_at_s >= t0
    {
        return Err(
            "Need a designed recent window, possible receipt, and a truly future target".into(),
        );
    }
    let recent_on_time = d.recent_receipt_by_s < d.issue_at_s;
    let mut widths: Vec<(&str, Option<[Rat; 2]>)> = Vec::new();
    for c in bank {
        let [a0, a1] = c.window.support_s()?;
        if !c.receipt_by_s.is_finite() || c.receipt_by_s < a1 || d.design_at_s >= a0 || a1 > b0 {
            return Err(
                "Each first window must be designed ex ante and end by the recent support".into(),
            );
        }
        let w = design_widths(
            &[
                c.window.clone(),
                d.recent_window.clone(),
                d.target_window.clone(),
            ],
            d.curvature_cap,
            [c.error, d.recent_error],
        )?;
        widths.push((
            &c.id,
            (recent_on_time && c.receipt_by_s < d.issue_at_s).then_some(w),
        ));
    }
    widths.sort_by_key(|(id, _)| *id);
    let pick = |coordinate: usize| {
        widths
            .iter()
            .filter_map(|(id, w)| w.as_ref().map(|v| (*id, v)))
            .min_by(|(ka, a), (kb, b)| a[coordinate].cmp(&b[coordinate]).then_with(|| ka.cmp(kb)))
    };
    let best = pick(0);
    let converted = pick(1);
    let fixed = widths
        .iter()
        .find(|(id, _)| *id == d.fixed_baseline)
        .and_then(|(_, v)| v.as_ref());
    let sharp_gain_over_fixed = matches!((best,fixed),(Some((_,b)),Some(f)) if b[0]<f[0]);
    let sharp_gain_over_converted_choice =
        matches!((best,converted),(Some((_,b)),Some((_,c))) if b[0]<c[0]);
    Ok(AperturePlan {
        status: if best.is_some() {
            "planned"
        } else {
            "hold_no_guaranteed_receipts"
        },
        rows: widths
            .iter()
            .map(|(id, w)| ApertureWidth {
                id: (*id).to_string(),
                sharp_width_cf: w.as_ref().map(|v| cf(&v[0])),
                converted_width_cf: w.as_ref().map(|v| cf(&v[1])),
            })
            .collect(),
        selected: best.map(|(id, _)| id.to_string()),
        converted_selected: converted.map(|(id, _)| id.to_string()),
        sharp_gain_over_fixed,
        sharp_gain_over_converted_choice,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q() -> (ApertureBank, Vec<ApertureAction>) {
        let error = [-0.03125, 0.03125];
        (
            ApertureBank {
                design_at_s: -1.,
                issue_at_s: 0.375,
                bounds_available_at_s: -2.,
                qualified_design: true,
                curvature_cap: 1.,
                recent_window: AcquisitionWindow::Boxcar {
                    start_s: -0.25,
                    end_s: 0.25,
                },
                recent_receipt_by_s: 0.3125,
                recent_error: error,
                target_window: AcquisitionWindow::Point(0.5),
                fixed_baseline: "middle".into(),
            },
            vec![
                ApertureAction {
                    id: "middle".into(),
                    window: AcquisitionWindow::Point(-0.5),
                    receipt_by_s: -0.5,
                    error,
                },
                ApertureAction {
                    id: "short".into(),
                    window: AcquisitionWindow::Point(-0.25),
                    receipt_by_s: -0.25,
                    error,
                },
            ],
        )
    }

    #[test]
    fn control_picks_the_wrong_window_on_the_same_original_inputs() {
        let (d, mut b) = q();
        let p = plan_aperture_bank(&d, &b).unwrap();
        assert_eq!(
            (p.selected.as_deref(), p.converted_selected.as_deref()),
            (Some("short"), Some("middle"))
        );
        assert!(p.sharp_gain_over_fixed && p.sharp_gain_over_converted_choice);
        assert_eq!(p.rows[1].sharp_width_cf, Some(cf(&Rat::from_f64(5. / 8.))));
        assert_eq!(
            p.rows[0].sharp_width_cf,
            Some(cf(&Rat::from_i64(31).div(&Rat::from_i64(48))))
        );
        b.reverse();
        assert_eq!(p, plan_aperture_bank(&d, &b).unwrap());
    }
    #[test]
    fn guaranteed_receipt_at_deadline_is_not_strictly_before_it() {
        let (mut d, mut b) = q();
        b[1].receipt_by_s = d.issue_at_s;
        let p = plan_aperture_bank(&d, &b).unwrap();
        assert_eq!(p.selected.as_deref(), Some("middle"));
        assert!(!p.sharp_gain_over_fixed);
        assert!(p.rows[1].sharp_width_cf.is_none());
        d.recent_receipt_by_s = d.issue_at_s;
        assert_eq!(
            plan_aperture_bank(&d, &b).unwrap().status,
            "hold_no_guaranteed_receipts"
        );
        d.qualified_design = false;
        assert_eq!(
            plan_aperture_bank(&d, &b).unwrap().status,
            "hold_unqualified_design"
        );
    }
}
