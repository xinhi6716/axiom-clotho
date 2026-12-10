//! Label-free comparison of equal-cost second operators, including overlaps.
//! The baseline conservatively converts each actual window into its own
//! uncertain centroid point; it may choose a different physical action.
use crate::{
    iv_curvature_aperture::AcquisitionWindow, iv_curvature_aperture_bank::ApertureAction,
    iv_discrete_peano::geometry, iv_forest_rational::Rat, iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct DiscreteBank {
    pub design_at_s: f64,
    pub issue_at_s: f64,
    pub bounds_known_at_s: f64,
    pub same_cost_qualified: bool,
    pub curvature_cap: f64,
    pub first: ApertureAction,
    pub target: AcquisitionWindow,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BankRow {
    pub id: String,
    pub status: &'static str,
    pub exact_width_cf: Option<Exact>,
    pub conservative_conversion_width_cf: Option<Exact>,
    pub endpoint_included: Option<bool>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscreteSelection {
    pub status: &'static str,
    pub rows: Vec<BankRow>,
    pub exact_selected: Option<String>,
    pub conversion_selected: Option<String>,
    pub actual_width_gain_cf: Option<Exact>,
}

fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn r(x: f64) -> Rat {
    Rat::from_f64(x)
}
fn blank(id: &str, status: &'static str) -> BankRow {
    BankRow {
        id: id.to_owned(),
        status,
        exact_width_cf: None,
        conservative_conversion_width_cf: None,
        endpoint_included: None,
    }
}
fn id_ok(x: &str) -> bool {
    !x.is_empty() && x.len() <= 256 && x.trim() == x && !x.chars().any(char::is_control)
}
fn error_ok(e: [f64; 2]) -> bool {
    e[0].is_finite() && e[1].is_finite() && e[0] <= e[1]
}
fn support(w: &AcquisitionWindow) -> Result<[f64; 2], String> {
    if matches!(w, AcquisitionWindow::Boxcar { .. }) {
        return Err("finite points or positive atoms are required for every design member".into());
    }
    w.support_s()
}

pub fn plan_discrete_bank(
    d: &DiscreteBank,
    choices: &[ApertureAction],
) -> Result<DiscreteSelection, String> {
    if choices.is_empty() || choices.len() > 32 || !id_ok(&d.first.id) {
        return Err(
            "a fixed first window and 1..=32 alternative second windows are required".into(),
        );
    }
    let mut ids = BTreeSet::new();
    for q in choices {
        if !id_ok(&q.id) || !ids.insert(q.id.as_str()) || q.id == d.first.id {
            return Err("choices must have valid, unique IDs distinct from the first read".into());
        }
    }
    let fail = |status| DiscreteSelection {
        status,
        rows: ids.iter().map(|id| blank(id, status)).collect(),
        exact_selected: None,
        conversion_selected: None,
        actual_width_gain_cf: None,
    };
    if ![d.design_at_s, d.issue_at_s, d.bounds_known_at_s]
        .iter()
        .all(|v| v.is_finite())
        || d.design_at_s >= d.issue_at_s
    {
        return Err("the design must strictly precede issue on a finite common clock".into());
    }
    if !d.same_cost_qualified || d.bounds_known_at_s >= d.design_at_s {
        return Ok(fail("hold_unqualified_design"));
    }
    if !error_ok(d.first.error) || !d.curvature_cap.is_finite() || d.curvature_cap < 0. {
        return Err("invalid fixed hard error or curvature cap".into());
    }
    let [f0, f1] = support(&d.first.window)?;
    let [t0, _] = support(&d.target)?;
    if f0 <= d.design_at_s
        || t0 <= d.issue_at_s
        || !d.first.receipt_by_s.is_finite()
        || d.first.receipt_by_s < f1
    {
        return Err("fixed read must be scheduled, first receipt physically possible, target wholly after issue".into());
    }
    let (m, v0) = (r(d.curvature_cap), d.first.window.moments().1);
    let vt = d.target.moments().1;
    let first_err = r(d.first.error[1]).sub(&r(d.first.error[0]));
    let mut sorted: Vec<_> = choices.iter().collect();
    sorted.sort_by(|a, b| a.id.cmp(&b.id));
    let mut rows = Vec::with_capacity(sorted.len());
    let mut ranked = Vec::new();
    for q in sorted {
        let [s0, s1] = support(&q.window)?;
        if !error_ok(q.error)
            || s0 <= d.design_at_s
            || !q.receipt_by_s.is_finite()
            || q.receipt_by_s < s1
        {
            return Err("each choice must be scheduled before acquisition with possible receipt and valid bounds".into());
        }
        if q.receipt_by_s >= d.issue_at_s || d.first.receipt_by_s >= d.issue_at_s {
            rows.push(blank(&q.id, "not_guaranteed_at_issue"));
            continue;
        }
        let Ok(g)=geometry(&[d.first.window.clone(),q.window.clone(),d.target.clone()]) else {
            rows.push(blank(&q.id,"strictly_ordered_centroids_required"));
            continue;
        };
        let tau = g.centers[2].sub(&g.centers[1]);
        let span = g.centers[2].sub(&g.centers[0]);
        let v = q.window.moments().1;
        let recent_err = r(q.error[1]).sub(&r(q.error[0]));
        let noise = g.a.mul(&first_err).add(&g.b.mul(&recent_err));
        let actual = noise.add(&n(2).mul(&m).mul(&g.absolute_area));
        let conservative =
            noise.add(&m.mul(&tau.mul(&span).add(&vt).add(&g.a.mul(&v0)).add(&g.b.mul(&v))));
        debug_assert!(conservative >= actual);
        rows.push(BankRow {
            id: q.id.clone(),
            status: "eligible",
            exact_width_cf: Some(cf(&actual)),
            conservative_conversion_width_cf: Some(cf(&conservative)),
            endpoint_included: Some(g.attainable || d.curvature_cap == 0.),
        });
        ranked.push((&q.id, [actual, conservative]));
    }
    let choice = |j: usize| {
        ranked
            .iter()
            .min_by(|(a, u), (b, v)| u[j].cmp(&v[j]).then_with(|| a.cmp(b)))
    };
    let (exact, other) = (choice(0), choice(1));
    let gain = exact
        .zip(other)
        .map(|((_, u), (_, v))| cf(&v[0].sub(&u[0])));
    Ok(DiscreteSelection {
        status: if exact.is_some() {
            "planned"
        } else {
            "hold_no_eligible_guaranteed_receipt"
        },
        rows,
        exact_selected: exact.map(|(k, _)| (*k).clone()),
        conversion_selected: other.map(|(k, _)| (*k).clone()),
        actual_width_gain_cf: gain,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn point(t: f64) -> AcquisitionWindow {
        AcquisitionWindow::Point(t)
    }
    fn action(id: &str, ts: &[(f64, f64)], rc: f64) -> ApertureAction {
        ApertureAction {
            id: id.into(),
            window: AcquisitionWindow::Discrete {
                samples: ts.to_vec(),
            },
            receipt_by_s: rc,
            error: [0.; 2],
        }
    }
    fn q(a: i64, b: i64) -> Exact {
        cf(&n(a).div(&n(b)))
    }
    #[test]
    fn overlap_makes_independent_conversion_choose_strictly_worse_receipt() {
        let mut d = DiscreteBank {
            design_at_s: -3.,
            issue_at_s: 2.5,
            bounds_known_at_s: -4.,
            same_cost_qualified: true,
            curvature_cap: 1.,
            first: action("fixed", &[(-0.5, 1.), (0.5, 1.)], 0.625),
            target: point(3.),
        };
        let a = action("wide", &[(-0.25, 1.), (2.25, 1.)], 2.375);
        let b = action("skew", &[(-1., 1.), (1.5, 4.)], 1.625);
        let z = plan_discrete_bank(&d, &[a.clone(), b.clone()]).unwrap();
        assert_eq!(z.exact_selected.as_deref(), Some("wide"));
        assert_eq!(z.conversion_selected.as_deref(), Some("skew"));
        assert_eq!(z.actual_width_gain_cf, Some(q(37, 16)));
        assert_eq!(z.rows[0].exact_width_cf, Some(q(17, 4)));
        assert_eq!(z.rows[0].conservative_conversion_width_cf, Some(q(19, 2)));
        assert_eq!(z.rows[1].exact_width_cf, Some(q(31, 16)));
        assert_eq!(z.rows[1].conservative_conversion_width_cf, Some(q(179, 16)));
        d.issue_at_s = 2.375;
        let z = plan_discrete_bank(&d, &[b.clone(), a.clone()]).unwrap();
        assert_eq!(z.rows[1].status, "not_guaranteed_at_issue");
        assert_eq!(z.exact_selected.as_deref(), Some("skew"));
        d.same_cost_qualified = false;
        assert_eq!(
            plan_discrete_bank(&d, &[a, b]).unwrap().status,
            "hold_unqualified_design"
        );
    }
}
