//! Exact signed contrast of two future finite acquisition means on one trace.
//! Independently subtracting the marginal supports is a valid but possibly
//! loose comparator, even when both original marginals are individually sharp.
use crate::{
    iv_curvature_aperture::{AcquisitionWindow, ApertureClock},
    iv_discrete_peano::{area, atoms, geometry},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeMap;

fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn r(x: f64) -> Rat {
    Rat::from_f64(x)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscreteContrast {
    pub status: &'static str,
    pub support_cf: Option<[Exact; 2]>,
    pub endpoints_included: Option<[bool; 2]>,
    pub independent_difference_cf: Option<[Exact; 2]>,
    pub independent_endpoints_included: Option<[bool; 2]>,
    pub kernel_area_cf: Option<[Exact; 2]>,
    pub strict_width_gain: Option<bool>,
}
fn hold(status: &'static str) -> DiscreteContrast {
    DiscreteContrast {
        status,
        support_cf: None,
        endpoints_included: None,
        independent_difference_cf: None,
        independent_endpoints_included: None,
        kernel_area_cf: None,
        strict_width_gain: None,
    }
}

pub fn contrast_hold(
    clock: &ApertureClock,
    ws: &[AcquisitionWindow; 4],
) -> Result<Option<&'static str>, String> {
    if let Some(s) = clock.metadata_hold()? {
        return Ok(Some(s));
    }
    let bounds = [
        ws[0].support_s()?,
        ws[1].support_s()?,
        ws[2].support_s()?,
        ws[3].support_s()?,
    ];
    if ws
        .iter()
        .any(|w| matches!(w, AcquisitionWindow::Boxcar { .. }))
    {
        return Ok(Some("requires_finite_positive_atom_operators"));
    }
    for (b, t) in bounds[..2].iter().zip(clock.received_at_s) {
        let Some(t)=t else { return Ok(Some("missing_or_late_receipt")); };
        if b[1] > t || (b[1] == t && !clock.ordered_ties) {
            return Ok(Some("window_not_complete_at_receipt"));
        }
    }
    if bounds[2..].iter().any(|b| clock.issue_at_s >= b[0]) {
        return Ok(Some("target_windows_not_strictly_future"));
    }
    let centroid = |w| atoms(w).map(|v| v.into_iter().fold(n(0), |a, (t, m)| a.add(&t.mul(&m))));
    let c = [&ws[0], &ws[1], &ws[2], &ws[3]].map(centroid);
    if c.windows(2).any(|p| p[0] >= p[1]) {
        return Ok(Some("strictly_ordered_centroids_required"));
    }
    Ok(None)
}

fn exact_interval(x: &[Rat; 2]) -> [Exact; 2] {
    [cf(&x[0]), cf(&x[1])]
}

/// Conditional exact support of m4−m3, with no observed target accepted.
pub fn issue_discrete_contrast(
    clock: &ApertureClock,
    ws: Option<&[AcquisitionWindow; 4]>,
    curvature_cap: Option<f64>,
    readings: Option<[f64; 2]>,
    errors: Option<[[f64; 2]; 2]>,
) -> Result<DiscreteContrast, String> {
    if let Some(s) = clock.metadata_hold()? {
        return Ok(hold(s));
    }
    let Some(ws)=ws else { return Ok(hold("missing_operators")); };
    if let Some(s) = contrast_hold(clock, ws)? {
        return Ok(hold(s));
    }
    let (Some(m),Some(e))=(curvature_cap,errors) else { return Ok(hold("missing_hard_bounds")); };
    if !m.is_finite()
        || m < 0.
        || e.iter()
            .any(|x| !x[0].is_finite() || !x[1].is_finite() || x[0] > x[1])
    {
        return Err(
            "finite nonnegative curvature and ordered finite signed errors required".into(),
        );
    }
    let Some(y)=readings else { return Ok(hold("missing_readings")); };
    if y.iter().any(|x| !x.is_finite()) {
        return Err("finite past reports required".into());
    }
    let [near, far] = [
        geometry(&[ws[0].clone(), ws[1].clone(), ws[2].clone()])?,
        geometry(&[ws[0].clone(), ws[1].clone(), ws[3].clone()])?,
    ];
    let g = far.a.sub(&near.a);
    let mut weights: BTreeMap<Rat, Rat> = BTreeMap::new();
    for (window, c) in ws.iter().zip([g.clone(), n(0).sub(&g), n(-1), n(1)]) {
        for (t, w) in atoms(window).ok_or("finite atom operators required")? {
            let entry = weights.entry(t).or_insert_with(|| n(0));
            *entry = entry.add(&c.mul(&w));
        }
    }
    weights.retain(|_, v| v != &n(0));
    let signed = weights
        .iter()
        .fold(n(0), |v, (t, w)| v.add(&w.mul(&t.mul(t))))
        .div(&n(2));
    let (absolute, closed) = area(weights);
    let cap = r(m);
    let rh = cap.mul(&absolute);
    let y = y.map(r);
    let e = e.map(|x| x.map(r));
    // Sign of both past coefficients is fixed by increasing moments.
    // The same early/recent extrema apply to both individual marginals.
    let l0 = y[0].sub(&e[0][0]);
    let l1 = y[1].sub(&e[1][1]);
    let h0 = y[0].sub(&e[0][1]);
    let h1 = y[1].sub(&e[1][0]);
    let joint = [g.mul(&l1.sub(&l0)).sub(&rh), g.mul(&h1.sub(&h0)).add(&rh)];
    let margins = |a: &Rat, b: &Rat, k: &Rat| {
        let rad = cap.mul(k);
        [
            b.mul(&l1).sub(&a.mul(&l0)).sub(&rad),
            b.mul(&h1).sub(&a.mul(&h0)).add(&rad),
        ]
    };
    let near_band = margins(&near.a, &near.b, &near.absolute_area);
    let far_band = margins(&far.a, &far.b, &far.absolute_area);
    let separate = [
        far_band[0].sub(&near_band[1]),
        far_band[1].sub(&near_band[0]),
    ];
    debug_assert!(separate[0] <= joint[0] && joint[1] <= separate[1]);
    let narrow = joint[1].sub(&joint[0]) < separate[1].sub(&separate[0]);
    Ok(DiscreteContrast {
        status: "issued",
        support_cf: Some(exact_interval(&joint)),
        endpoints_included: Some([closed || m == 0.; 2]),
        independent_difference_cf: Some(exact_interval(&separate)),
        independent_endpoints_included: Some([(near.attainable && far.attainable) || m == 0.; 2]),
        kernel_area_cf: Some([cf(&signed), cf(&absolute)]),
        strict_width_gain: Some(narrow),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn point(t: f64) -> AcquisitionWindow {
        AcquisitionWindow::Point(t)
    }
    fn q(a: i64, b: i64) -> Exact {
        cf(&n(a).div(&n(b)))
    }
    fn clock() -> ApertureClock {
        ApertureClock {
            issue_at_s: 0.5,
            operators_available_at_s: Some(-2.),
            bounds_available_at_s: Some(-2.),
            received_at_s: [Some(-0.75), Some(0.25)],
            qualified_clock: true,
            ordered_ties: true,
            operators_qualified: true,
            independent_bounds_qualified: true,
        }
    }
    #[test]
    fn shared_path_and_shared_read_errors_narrow_two_marginals() {
        let w = [point(-1.), point(0.), point(1.), point(2.)];
        let v = issue_discrete_contrast(
            &clock(),
            Some(&w),
            Some(1.),
            Some([0.; 2]),
            Some([[0.; 2]; 2]),
        )
        .unwrap();
        assert_eq!(v.support_cf, Some([q(-2, 1), q(2, 1)]));
        assert_eq!(v.independent_difference_cf, Some([q(-4, 1), q(4, 1)]));
        assert_eq!(v.kernel_area_cf, Some([q(2, 1), q(2, 1)]));
        assert_eq!(v.endpoints_included, Some([true; 2]));
        let u = issue_discrete_contrast(
            &clock(),
            Some(&w),
            Some(0.),
            Some([4., 5.]),
            Some([[-0.5, 0.25], [0.25, 0.5]]),
        )
        .unwrap();
        assert_eq!(u.support_cf, Some([q(0, 1), q(1, 1)]));
        assert_eq!(u.independent_difference_cf, Some([q(-5, 4), q(9, 4)]));
        assert_eq!(u.strict_width_gain, Some(true));
    }
    #[test]
    fn crossed_target_apertures_can_force_open_endpoints() {
        let w = [
            point(-1.),
            point(0.),
            AcquisitionWindow::Discrete {
                samples: vec![(1., 1.), (5., 1.)],
            },
            point(3.5),
        ];
        let v = issue_discrete_contrast(
            &clock(),
            Some(&w),
            Some(1.),
            Some([0.; 2]),
            Some([[0.; 2]; 2]),
        )
        .unwrap();
        assert_eq!(v.kernel_area_cf, Some([q(-1, 8), q(17, 8)]));
        assert_eq!(v.support_cf, Some([q(-17, 8), q(17, 8)]));
        assert_eq!(v.endpoints_included, Some([false; 2]));
        assert_eq!(v.independent_endpoints_included, Some([true; 2]));
    }
    #[test]
    fn both_future_operators_must_be_wholly_future_even_if_the_means_are() {
        let w = [
            point(-1.),
            point(0.),
            point(1.),
            AcquisitionWindow::Discrete {
                samples: vec![(0.5, 1.), (2., 3.)],
            },
        ];
        let a = issue_discrete_contrast(&clock(), Some(&w), Some(f64::NAN), None, None).unwrap();
        assert_eq!(a.status, "target_windows_not_strictly_future");
        assert!(a.support_cf.is_none() && a.independent_difference_cf.is_none());
    }
}
