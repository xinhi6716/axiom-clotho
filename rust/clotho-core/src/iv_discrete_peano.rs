//! Exact C² forecast with intersecting finite acquisition apertures.
//! Each positive, normalized operator is used as observed, not reduced
//! to its moments for uncertainty. Only discrete atoms have a piecewise
//! linear Peano kernel; continuous boxcars deliberately do not enter.
use crate::{
    iv_curvature_aperture::{AcquisitionWindow, ApertureClock},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::{cmp::Ordering, collections::BTreeMap};

fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn r(x: f64) -> Rat {
    Rat::from_f64(x)
}
fn magnitude(x: &Rat) -> Rat {
    if x < &n(0) {
        n(0).sub(x)
    } else {
        x.clone()
    }
}

pub(crate) fn atoms(w: &AcquisitionWindow) -> Option<Vec<(Rat, Rat)>> {
    match w {
        AcquisitionWindow::Point(x) => Some(vec![(r(*x), n(1))]),
        AcquisitionWindow::Discrete { samples } => {
            let mass = samples.iter().fold(n(0), |a, s| a.add(&r(s.1)));
            Some(
                samples
                    .iter()
                    .map(|(t, m)| (r(*t), r(*m).div(&mass)))
                    .collect(),
            )
        }
        AcquisitionWindow::Boxcar { .. } => None,
    }
}

pub(crate) struct Geometry {
    pub(crate) centers: [Rat; 3],
    pub(crate) a: Rat,
    pub(crate) b: Rat,
    pub(crate) absolute_area: Rat,
    pub(crate) signed_area: Rat,
    pub(crate) attainable: bool,
}

// For one affine kernel segment integrate |linear| exactly. A direct
// sign change forces an open endpoint in C². Sign changes separated
// by an open interval of zero kernel can be joined continuously.
pub(crate) fn area(weights: BTreeMap<Rat, Rat>) -> (Rat, bool) {
    let mut it = weights.into_iter().rev().peekable();
    let (mut d, mut y, mut mass) = (n(0), n(0), n(0));
    let mut prior = Ordering::Equal;
    let mut attained = true;
    while let Some((hi, w)) = it.next() {
        d = d.sub(&w);
        let Some((lo,_)) = it.peek() else { break; };
        let dt = hi.sub(lo);
        let yl = y.sub(&d.mul(&dt));
        let sl = yl.cmp(&n(0));
        let sr = y.cmp(&n(0));
        let ar = magnitude(&y);
        let al = magnitude(&yl);
        if sl == Ordering::Equal && sr == Ordering::Equal {
            prior = Ordering::Equal;
        } else {
            let entering = if sr == Ordering::Equal { sl } else { sr };
            let leaving = if sl == Ordering::Equal { sr } else { sl };
            let opposite = entering != leaving;
            if opposite || (prior != Ordering::Equal && prior != entering) {
                attained = false;
            }
            prior = leaving;
            let segment = if opposite {
                let legs = al.add(&ar);
                al.mul(&al).add(&ar.mul(&ar)).div(&legs)
            } else {
                al.add(&ar)
            };
            mass = mass.add(&segment.mul(&dt).div(&n(2)));
        }
        y = yl;
    }
    debug_assert!(d == n(0) && y == n(0));
    (mass, attained)
}

pub(crate) fn geometry(ws: &[AcquisitionWindow; 3]) -> Result<Geometry, &'static str> {
    // Validating support first is the caller's responsibility so no invalid
    // or ill-timed operator is converted to rational arithmetic.
    let (Some(x),Some(y),Some(z)) = (atoms(&ws[0]),atoms(&ws[1]),atoms(&ws[2])) else {
        return Err("requires_finite_positive_atom_operators");
    };
    let centers = [&x, &y, &z].map(|v| v.iter().fold(n(0), |v, (t, w)| v.add(&t.mul(w))));
    if centers[0] >= centers[1] || centers[1] >= centers[2] {
        return Err("strictly_ordered_centroids_required");
    }
    let a = centers[2]
        .sub(&centers[1])
        .div(&centers[1].sub(&centers[0]));
    let b = n(1).add(&a);
    let mut weighted = BTreeMap::new();
    for (arr, coeff) in [(x, a.clone()), (y, n(0).sub(&b)), (z, n(1))] {
        for (t, w) in arr {
            let v = coeff.mul(&w);
            let e = weighted.entry(t).or_insert_with(|| n(0));
            *e = e.add(&v);
        }
    }
    weighted.retain(|_, w| w != &n(0));
    let signed = weighted
        .iter()
        .fold(n(0), |s, (t, w)| s.add(&w.mul(&t.mul(t))))
        .div(&n(2));
    let (absolute_area, attainable) = area(weighted);
    Ok(Geometry {
        centers,
        a,
        b,
        absolute_area,
        signed_area: signed,
        attainable,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscreteForecast {
    pub status: &'static str,
    pub kernel_area_cf: Option<[Exact; 2]>,
    pub centroids_cf: Option<[Exact; 3]>,
    pub support_cf: Option<[Exact; 2]>,
    pub endpoints_included: Option<[bool; 2]>,
}

impl DiscreteForecast {
    fn hold(status: &'static str) -> Self {
        Self {
            status,
            kernel_area_cf: None,
            centroids_cf: None,
            support_cf: None,
            endpoints_included: None,
        }
    }
}

pub fn discrete_hold(
    clock: &ApertureClock,
    ws: &[AcquisitionWindow; 3],
) -> Result<Option<&'static str>, String> {
    if let Some(s) = clock.metadata_hold()? {
        return Ok(Some(s));
    }
    let b = [ws[0].support_s()?, ws[1].support_s()?, ws[2].support_s()?];
    if ws
        .iter()
        .any(|w| matches!(w, AcquisitionWindow::Boxcar { .. }))
    {
        return Ok(Some("requires_finite_positive_atom_operators"));
    }
    for (j, bounds) in b[..2].iter().enumerate() {
        let Some(t) = clock.received_at_s[j] else { return Ok(Some("missing_or_late_receipt")); };
        if bounds[1] > t || (bounds[1] == t && !clock.ordered_ties) {
            return Ok(Some("window_not_complete_at_receipt"));
        }
    }
    if clock.issue_at_s >= b[2][0] {
        return Ok(Some("target_window_not_strictly_future"));
    }
    // In ordinary inputs this test needs just the three centroids, and
    // ensures an inadmissible payload is not decoded by the CLI.
    let centroid = |w| atoms(w).map(|v| v.into_iter().fold(n(0), |q, (t, w)| q.add(&t.mul(&w))));
    let [c0, c1, c2] = [&ws[0], &ws[1], &ws[2]].map(centroid);
    if c0 >= c1 || c1 >= c2 {
        return Ok(Some("strictly_ordered_centroids_required"));
    }
    Ok(None)
}

pub fn issue_discrete_peano(
    clk: &ApertureClock,
    ws: Option<&[AcquisitionWindow; 3]>,
    cap: Option<f64>,
    reports: Option<[f64; 2]>,
    errors: Option<[[f64; 2]; 2]>,
) -> Result<DiscreteForecast, String> {
    if let Some(s) = clk.metadata_hold()? {
        return Ok(DiscreteForecast::hold(s));
    }
    let Some(ws)=ws else { return Ok(DiscreteForecast::hold("missing_operators")); };
    if let Some(s) = discrete_hold(clk, ws)? {
        return Ok(DiscreteForecast::hold(s));
    }
    let (Some(m),Some(e))=(cap,errors) else { return Ok(DiscreteForecast::hold("missing_hard_bounds")); };
    if !m.is_finite()
        || m < 0.
        || e.iter()
            .any(|x| !x[0].is_finite() || !x[1].is_finite() || x[0] > x[1])
    {
        return Err(
            "finite nonnegative curvature and finite ordered signed errors required".into(),
        );
    }
    let Some(y)=reports else { return Ok(DiscreteForecast::hold("missing_readings")); };
    if y.iter().any(|x| !x.is_finite()) {
        return Err("finite visible reports required".into());
    }
    let g = geometry(ws)?;
    let radius = r(m).mul(&g.absolute_area);
    let e = e.map(|x| x.map(r));
    let y = y.map(r);
    let exp = |j, k| g.b.mul(&y[1].sub(k)).sub(&g.a.mul(&y[0].sub(j)));
    let lo = exp(&e[0][0], &e[1][1]).sub(&radius);
    let hi = exp(&e[0][1], &e[1][0]).add(&radius);
    let incl = g.attainable || m == 0.;
    Ok(DiscreteForecast {
        status: "issued",
        kernel_area_cf: Some([cf(&g.signed_area), cf(&g.absolute_area)]),
        centroids_cf: Some([&g.centers[0], &g.centers[1], &g.centers[2]].map(cf)),
        support_cf: Some([cf(&lo), cf(&hi)]),
        endpoints_included: Some([incl; 2]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn p(t: f64) -> AcquisitionWindow {
        AcquisitionWindow::Point(t)
    }
    fn d(a: &[(f64, f64)]) -> AcquisitionWindow {
        AcquisitionWindow::Discrete {
            samples: a.to_vec(),
        }
    }
    fn q(a: i64, b: i64) -> Exact {
        cf(&n(a).div(&n(b)))
    }
    fn clock() -> ApertureClock {
        ApertureClock {
            issue_at_s: 2.5,
            operators_available_at_s: Some(-8.),
            bounds_available_at_s: Some(-8.),
            received_at_s: [Some(2.125), Some(2.125)],
            qualified_clock: true,
            ordered_ties: true,
            operators_qualified: true,
            independent_bounds_qualified: true,
        }
    }
    #[test]
    fn identical_moments_do_not_determine_radius_or_ties() {
        let u = d(&[(-0.5, 1.), (0.5, 1.)]);
        let a = [u.clone(), d(&[(0., 1.), (2., 1.)]), p(3.)];
        let b = [u, d(&[(-1., 1.), (1.5, 4.)]), p(3.)];
        let go = |w| {
            issue_discrete_peano(
                &clock(),
                Some(w),
                Some(1.),
                Some([0.; 2]),
                Some([[0.; 2]; 2]),
            )
            .unwrap()
        };
        let f = go(&a);
        let g = go(&b);
        assert_eq!(f.centroids_cf, g.centroids_cf);
        assert_eq!(f.kernel_area_cf, Some([q(7, 4), q(7, 4)]));
        assert_eq!(f.endpoints_included, Some([true; 2]));
        assert_eq!(g.kernel_area_cf, Some([q(7, 4), q(17, 8)]));
        assert_eq!(g.support_cf, Some([q(-17, 8), q(17, 8)]));
        assert_eq!(g.endpoints_included, Some([false; 2]));
        let z = issue_discrete_peano(
            &clock(),
            Some(&b),
            Some(0.),
            Some([0.; 2]),
            Some([[0.; 2]; 2]),
        )
        .unwrap();
        assert_eq!(z.endpoints_included, Some([true; 2]));
    }
    #[test]
    fn positive_zero_plateau_allows_both_curvature_signs_with_continuous_derivative() {
        let w = [
            d(&[(-2., 1.), (0., 1.)]),
            d(&[(-3., 1.), (-1., 1.), (1., 4.)]),
            p(2.),
        ];
        let mut c = clock();
        c.issue_at_s = 1.5;
        c.received_at_s = [Some(0.125), Some(1.125)];
        let f = issue_discrete_peano(&c, Some(&w), Some(1.), Some([0.; 2]), Some([[0.; 2]; 2]))
            .unwrap();
        assert_eq!(f.support_cf, Some([q(-3, 2), q(3, 2)]));
        assert_eq!(f.endpoints_included, Some([true; 2]));
    }
    #[test]
    fn signed_residuals_condition_reports_and_validity_does_not_echo_payloads() {
        let w = [p(-2.), p(0.), p(3.)];
        let c = clock();
        let f = issue_discrete_peano(
            &c,
            Some(&w),
            Some(0.),
            Some([1., 2.]),
            Some([[-0.25, 0.5], [0.125, 0.25]]),
        )
        .unwrap();
        assert_eq!(f.support_cf, Some([q(5, 2), q(63, 16)]));
        let b = [
            w[0].clone(),
            AcquisitionWindow::Boxcar {
                start_s: -1.,
                end_s: 1.,
            },
            w[2].clone(),
        ];
        let h = issue_discrete_peano(&c, Some(&b), Some(f64::NAN), None, None).unwrap();
        assert_eq!(h.status, "requires_finite_positive_atom_operators");
        assert!(h.kernel_area_cf.is_none());
    }
}
