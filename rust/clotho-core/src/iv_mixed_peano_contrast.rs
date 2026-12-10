//! Sharp signed B−A of two future mixed observations, on one C² trace
//! and the SAME two received reports. Compare with their independently
//! sharp marginals, rather than pretending the future pair is a rectangle.
use crate::{
    iv_curvature_aperture::ApertureClock,
    iv_forest_rational::Rat,
    iv_mixed_peano::{integrate, Areas, MixedWindow},
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::{cmp::Ordering, collections::BTreeMap};

fn n(v: i64) -> Rat {
    Rat::from_i64(v)
}
fn r(v: f64) -> Rat {
    Rat::from_f64(v)
}
fn pair(lo: &Rat, hi: &Rat) -> [Exact; 2] {
    [cf(lo), cf(hi)]
}
/// Signed exact constant, followed by [coefficient, radicand] pairs.
pub type ContrastRadical = (Exact, Vec<[Exact; 2]>);

pub fn mixed_contrast_hold(
    clock: &ApertureClock,
    ws: &[MixedWindow; 4],
) -> Result<Option<&'static str>, String> {
    if let Some(s) = clock.metadata_hold()? {
        return Ok(Some(s));
    }
    let bounds = [
        ws[0].extent()?,
        ws[1].extent()?,
        ws[2].extent()?,
        ws[3].extent()?,
    ];
    for (b, t) in bounds[..2].iter().zip(clock.received_at_s) {
        let Some(t)=t else{return Ok(Some("missing_or_late_receipt"));};
        if b[1] > t || (b[1] == t && !clock.ordered_ties) {
            return Ok(Some("window_not_complete_at_receipt"));
        }
    }
    if bounds[2..].iter().any(|b| b[0] <= clock.issue_at_s) {
        return Ok(Some("target_windows_not_strictly_future"));
    }
    if ws[0].mass_center().1 >= ws[1].mass_center().1 {
        return Ok(Some("strictly_ordered_past_centroids_required"));
    }
    Ok(None)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContrastBand {
    pub affine_bounds_cf: [Exact; 2],
    /// [constant, [[coefficient, radicand],...]] of exact curvature radius.
    pub radius_radical_cf: ContrastRadical,
    pub lower_endpoint_bounds_cf: [Exact; 2],
    pub upper_endpoint_bounds_cf: [Exact; 2],
    pub sharp_endpoints_attained: [bool; 2],
}
impl ContrastBand {
    fn new(lo: Rat, hi: Rat, m: &Rat, areas: &[&Areas]) -> Self {
        let (mut low, mut high, mut k) = (n(0), n(0), n(0));
        let mut terms: BTreeMap<Rat, Rat> = BTreeMap::new();
        for a in areas {
            low = low.add(&a.lower);
            high = high.add(&a.upper);
            k = k.add(&a.constant);
            for (d, c) in &a.terms {
                let e = terms.entry(d.clone()).or_insert_with(|| n(0));
                *e = e.add(c);
            }
        }
        let (low, high) = (m.mul(&low), m.mul(&high));
        let irr_terms = if m.sign() == Ordering::Equal {
            vec![]
        } else {
            terms.iter().map(|(d, c)| [cf(&m.mul(c)), cf(d)]).collect()
        };
        Self {
            affine_bounds_cf: pair(&lo, &hi),
            radius_radical_cf: (cf(&m.mul(&k)), irr_terms),
            lower_endpoint_bounds_cf: pair(&lo.sub(&high), &lo.sub(&low)),
            upper_endpoint_bounds_cf: pair(&hi.add(&low), &hi.add(&high)),
            sharp_endpoints_attained: [m.sign() == Ordering::Equal
                || areas.iter().all(|a| a.attainable); 2],
        }
    }
}

// Absolute areas have positive radicals individually. Subtraction can
// introduce signed coefficients in the exact width gain.
fn total_width_gain(affine: &Rat, m: &Rat, areas: [&Areas; 3]) -> ContrastRadical {
    let mut constant = affine.clone();
    let mut terms: BTreeMap<Rat, Rat> = BTreeMap::new();
    for (k, a) in areas.into_iter().enumerate() {
        let scale = if k < 2 { n(2).mul(m) } else { n(-2).mul(m) };
        constant = constant.add(&scale.mul(&a.constant));
        for (d, c) in &a.terms {
            let val = terms.entry(d.clone()).or_insert_with(|| n(0));
            *val = val.add(&scale.mul(c));
        }
    }
    (
        cf(&constant),
        terms
            .iter()
            .filter(|(_, c)| c.sign() != Ordering::Equal)
            .map(|(d, c)| [cf(c), cf(d)])
            .collect(),
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MixedContrast {
    pub status: &'static str,
    pub centroids_cf: Option<[Exact; 4]>,
    pub contrast_scale_cf: Option<Exact>,
    pub signed_contrast_area_cf: Option<Exact>,
    pub contrast: Option<ContrastBand>,
    pub independent_difference: Option<ContrastBand>,
    pub strict_width_gain: Option<bool>,
    pub shared_error_width_gain_cf: Option<Exact>,
    pub common_future_gap_cf: Option<[Exact; 2]>,
    pub gap_curvature_width_gain_floor_cf: Option<Exact>,
    pub total_width_gain_radical_cf: Option<ContrastRadical>,
    pub total_width_gain_bounds_cf: Option<[Exact; 2]>,
}
impl MixedContrast {
    fn hold(status: &'static str) -> Self {
        Self {
            status,
            centroids_cf: None,
            contrast_scale_cf: None,
            signed_contrast_area_cf: None,
            contrast: None,
            independent_difference: None,
            strict_width_gain: None,
            shared_error_width_gain_cf: None,
            common_future_gap_cf: None,
            gap_curvature_width_gain_floor_cf: None,
            total_width_gain_radical_cf: None,
            total_width_gain_bounds_cf: None,
        }
    }
}

pub fn issue_mixed_contrast(
    clock: &ApertureClock,
    ws: Option<&[MixedWindow; 4]>,
    cap: Option<f64>,
    y: Option<[f64; 2]>,
    e: Option<[[f64; 2]; 2]>,
    steps: u8,
) -> Result<MixedContrast, String> {
    if let Some(s) = clock.metadata_hold()? {
        return Ok(MixedContrast::hold(s));
    }
    let Some(ws)=ws else {return Ok(MixedContrast::hold("missing_operators"));};
    if let Some(s) = mixed_contrast_hold(clock, ws)? {
        return Ok(MixedContrast::hold(s));
    }
    if steps > 32 {
        return Err("refinement_steps must be in 0..32".into());
    }
    let (Some(m),Some(e))=(cap,e) else{return Ok(MixedContrast::hold("missing_hard_bounds"));};
    if !m.is_finite()
        || m < 0.
        || e.iter()
            .any(|row| !row[0].is_finite() || !row[1].is_finite() || row[0] > row[1])
    {
        return Err(
            "finite nonnegative curvature and ordered finite signed errors required".into(),
        );
    }
    let Some(y)=y else{return Ok(MixedContrast::hold("missing_readings"));};
    if y.iter().any(|v| !v.is_finite()) {
        return Err("finite past reports required".into());
    }
    let (m, y, e) = (r(m), y.map(r), e.map(|p| p.map(r)));
    let [(m0, c0), (m1, c1), (m2, c2), (m3, c3)] =
        [&ws[0], &ws[1], &ws[2], &ws[3]].map(MixedWindow::mass_center);
    let gap = c1.sub(&c0);
    let [a, b] = [c2.sub(&c1).div(&gap), c3.sub(&c1).div(&gap)];
    let g = b.sub(&a);
    let windows = [&ws[0], &ws[1], &ws[2], &ws[3]];
    let masses = [m0, m1, m2, m3];
    let a0 = integrate(
        &[windows[0], windows[1], windows[2]],
        &[&masses[0], &masses[1], &masses[2]],
        [a.clone(), n(-1).sub(&a), n(1)],
        steps,
    );
    let a1 = integrate(
        &[windows[0], windows[1], windows[3]],
        &[&masses[0], &masses[1], &masses[3]],
        [b.clone(), n(-1).sub(&b), n(1)],
        steps,
    );
    let joint = integrate(
        &windows,
        &[&masses[0], &masses[1], &masses[2], &masses[3]],
        [g.clone(), n(0).sub(&g), n(-1), n(1)],
        steps,
    );
    let l = [y[0].sub(&e[0][1]), y[1].sub(&e[1][1])];
    let h = [y[0].sub(&e[0][0]), y[1].sub(&e[1][0])];
    let x = g.mul(&l[1].sub(&h[0]));
    let z = g.mul(&h[1].sub(&l[0]));
    let (lo, hi) = if x <= z { (x, z) } else { (z, x) };
    let affine = |v: &Rat| {
        [
            n(1).add(v).mul(&l[1]).sub(&v.mul(&h[0])),
            n(1).add(v).mul(&h[1]).sub(&v.mul(&l[0])),
        ]
    };
    let [p, q] = affine(&a);
    let [s, t] = affine(&b);
    let (indlo, indhi) = (s.sub(&q), t.sub(&p));
    let e_gain = indhi.sub(&indlo).sub(&hi.sub(&lo));
    debug_assert!(e_gain.sign() != Ordering::Less);
    // On the measurement-free gap both marginal kernels are positive:
    // K_A(s)=c2-s, K_B(s)=c3-s. This certifies strict gain, independent
    // of overlapping future supports or exact cancellation of radicals.
    let stop = r(ws[0].extent()?[1].max(ws[1].extent()?[1]));
    let start = r(ws[2].extent()?[0].min(ws[3].extent()?[0]));
    let min_center = c2.clone().min(c3.clone());
    let width_floor = n(4)
        .mul(&m)
        .mul(&start.sub(&stop))
        .mul(&min_center.sub(&stop.add(&start).div(&n(2))));
    let scale = n(2).mul(&m);
    let width_lo = e_gain
        .add(&scale.mul(&a0.lower.add(&a1.lower).sub(&joint.upper)))
        .max(e_gain.add(&width_floor));
    let width_hi = e_gain.add(&scale.mul(&a0.upper.add(&a1.upper).sub(&joint.lower)));
    debug_assert!(width_lo <= width_hi);
    let gain = e_gain.sign() == Ordering::Greater || m.sign() == Ordering::Greater;
    let total_width_gain_radical_cf = Some(total_width_gain(&e_gain, &m, [&a0, &a1, &joint]));
    let contrast = ContrastBand::new(lo, hi, &m, &[&joint]);
    let independent = ContrastBand::new(indlo, indhi, &m, &[&a0, &a1]);
    let status =
        if contrast.radius_radical_cf.1.is_empty() && independent.radius_radical_cf.1.is_empty() {
            "issued_exact"
        } else {
            "issued_certified_outer"
        };
    Ok(MixedContrast {
        status,
        centroids_cf: Some([&c0, &c1, &c2, &c3].map(cf)),
        contrast_scale_cf: Some(cf(&g)),
        signed_contrast_area_cf: Some(cf(&joint.signed)),
        contrast: Some(contrast),
        independent_difference: Some(independent),
        strict_width_gain: Some(gain),
        shared_error_width_gain_cf: Some(cf(&e_gain)),
        common_future_gap_cf: Some(pair(&stop, &start)),
        gap_curvature_width_gain_floor_cf: Some(cf(&width_floor)),
        total_width_gain_radical_cf,
        total_width_gain_bounds_cf: Some(pair(&width_lo, &width_hi)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_mixed_peano::MixedPart;
    fn point(at_s: f64, weight: f64) -> MixedPart {
        MixedPart::Point { at_s, weight }
    }
    fn boxcar(start_s: f64, end_s: f64, weight: f64) -> MixedPart {
        MixedPart::Boxcar {
            start_s,
            end_s,
            weight,
        }
    }
    fn w(parts: Vec<MixedPart>) -> MixedWindow {
        MixedWindow { parts }
    }
    fn rat(a: i64, b: i64) -> Rat {
        n(a).div(&n(b))
    }
    fn q(a: i64, b: i64) -> Exact {
        cf(&rat(a, b))
    }
    fn clock() -> ApertureClock {
        ApertureClock {
            issue_at_s: 0.25,
            operators_available_at_s: Some(-2.),
            bounds_available_at_s: Some(-2.),
            received_at_s: [Some(-0.75), Some(0.125)],
            qualified_clock: true,
            ordered_ties: true,
            operators_qualified: true,
            independent_bounds_qualified: true,
        }
    }
    fn geometry() -> [MixedWindow; 4] {
        [
            w(vec![point(-1., 1.)]),
            w(vec![point(0., 1.)]),
            w(vec![point(1., 1.), point(2., 10.), point(3., 1.)]),
            w(vec![boxcar(1., 3., 1.), point(2., 1.)]),
        ]
    }
    fn go(ws: &[MixedWindow; 4], steps: u8) -> MixedContrast {
        issue_mixed_contrast(
            &clock(),
            Some(ws),
            Some(1.),
            Some([0.; 2]),
            Some([[0.; 2]; 2]),
            steps,
        )
        .unwrap()
    }
    fn exact_bounds(b: &ContrastBand, a: Exact, z: Exact) {
        assert_eq!(b.lower_endpoint_bounds_cf, [a.clone(), a]);
        assert_eq!(b.upper_endpoint_bounds_cf, [z.clone(), z]);
    }
    fn power(x: &Rat, k: usize) -> Rat {
        (0..k).fold(n(1), |v, _| v.mul(x))
    }
    // Direct original-operator observation of a C² trace with bounded
    // curvature, via truncated cubic and its quartic antiderivative.
    fn trace(x: Rat, primitive: bool, ramps: &[(Rat, i64)]) -> Rat {
        let (p, den) = if primitive { (3, 6) } else { (2, 2) };
        ramps.iter().filter(|(t, _)| &x > t).fold(
            n(0).sub(&power(&x, p).div(&n(den))),
            |sum, (t, ds)| {
                sum.add(
                    &n(*ds)
                        .mul(&power(&x.sub(t), p + 1))
                        .div(&n(den * (p as i64 + 1))),
                )
            },
        )
    }
    #[test]
    fn same_centroid_same_variance_different_shape_and_a_real_c2_witness() {
        let f = go(&geometry(), 0);
        assert_eq!(f.status, "issued_exact");
        assert_eq!(f.contrast_scale_cf, Some(q(0, 1)));
        assert_eq!(f.signed_contrast_area_cf, Some(q(0, 1)));
        assert_eq!(f.strict_width_gain, Some(true));
        assert_eq!(f.gap_curvature_width_gain_floor_cf, Some(q(6, 1)));
        assert_eq!(f.total_width_gain_bounds_cf, Some([q(995, 81), q(995, 81)]));
        let c = f.contrast.unwrap();
        exact_bounds(&c, q(-2, 81), q(2, 81));
        assert_eq!(c.sharp_endpoints_attained, [false; 2]);
        let b = f.independent_difference.unwrap();
        exact_bounds(&b, q(-37, 6), q(37, 6));
        assert_eq!(b.sharp_endpoints_attained, [true; 2]);
        let ramps = [
            (rat(3, 2), 8),
            (rat(7, 4), -8),
            (rat(9, 4), -8),
            (rat(5, 2), 8),
        ];
        let v = |j| trace(n(j), false, &ramps);
        let p = |j| trace(n(j), true, &ramps);
        let mean_a = v(1).add(&n(10).mul(&v(2))).add(&v(3)).div(&n(12));
        let mean_b = p(3).sub(&p(1)).div(&n(4)).add(&v(2).div(&n(2)));
        assert_eq!(mean_b.sub(&mean_a), rat(109, 4608));
        assert!(mean_b.sub(&mean_a) < rat(2, 81));
    }
    #[test]
    fn irrational_radius_signed_width_gain_and_nongrid_witness_are_exact() {
        let mut w = geometry();
        w[2].parts = vec![point(0.5, 1.), point(2., 14.), point(3.5, 1.)];
        let sharp = go(&w, 12);
        let coarse = go(&w, 0);
        assert_eq!(sharp.status, "issued_certified_outer");
        assert_eq!(sharp.signed_contrast_area_cf, Some(q(-11, 192)));
        assert_eq!(sharp.gap_curvature_width_gain_floor_cf, Some(q(7, 2)));
        assert_eq!(
            sharp.total_width_gain_radical_cf,
            Some((q(1193, 96), vec![[q(-5, 6), q(5, 256)]]))
        );
        assert_eq!(
            sharp.total_width_gain_radical_cf,
            coarse.total_width_gain_radical_cf
        );
        assert_ne!(
            sharp.total_width_gain_bounds_cf,
            coarse.total_width_gain_bounds_cf
        );
        let c = sharp.contrast.unwrap();
        assert_eq!(c.radius_radical_cf, (q(1, 96), vec![[q(5, 12), q(5, 256)]]));
        assert_eq!(c.sharp_endpoints_attained, [false; 2]);
        exact_bounds(
            &sharp.independent_difference.unwrap(),
            q(-1195, 192),
            q(1195, 192),
        );
        let ramps = [
            (rat(7, 4), 16),
            (rat(15, 8), -16),
            (rat(17, 8), -16),
            (rat(9, 4), 16),
        ];
        let v = |a, b| trace(rat(a, b), false, &ramps);
        let p = |j| trace(n(j), true, &ramps);
        let a = v(1, 2).add(&n(14).mul(&v(2, 1))).add(&v(7, 2)).div(&n(16));
        let b = p(3).sub(&p(1)).div(&n(4)).add(&v(2, 1).div(&n(2)));
        assert_eq!(b.sub(&a), rat(839, 12288));
        assert!(b.sub(&a) > rat(11, 192));
        let delta = b.sub(&a).sub(&rat(1, 96));
        assert!(delta.mul(&delta) < rat(125, 36864)); // direct exact-square check against the radical
    }
    #[test]
    fn reversed_targets_reverse_the_signed_support_with_shared_error_optimized_once() {
        let mut w = geometry();
        w[2].parts = vec![point(1., 1.)];
        w[3].parts = vec![boxcar(2., 4., 1.)];
        let f = |w: &[MixedWindow; 4]| {
            issue_mixed_contrast(
                &clock(),
                Some(w),
                Some(0.),
                Some([4., 5.]),
                Some([[-0.5, 0.25], [0.25, 0.5]]),
                0,
            )
            .unwrap()
        };
        let a = f(&w);
        exact_bounds(&a.contrast.unwrap(), q(0, 1), q(2, 1));
        exact_bounds(&a.independent_difference.unwrap(), q(-5, 4), q(13, 4));
        w.swap(2, 3);
        let b = f(&w);
        exact_bounds(&b.contrast.unwrap(), q(-2, 1), q(0, 1));
        exact_bounds(&b.independent_difference.unwrap(), q(-13, 4), q(5, 4));
        assert_eq!(b.contrast_scale_cf, Some(q(-2, 1)));
        assert_eq!(b.shared_error_width_gain_cf, Some(q(5, 2)));
        assert_eq!(b.total_width_gain_bounds_cf, Some([q(5, 2), q(5, 2)]));
        assert_eq!(b.strict_width_gain, Some(true));
    }
    #[test]
    fn equivalent_future_operators_cancel_and_exact_affine_has_no_width_gain() {
        let mut w = geometry();
        w[2].parts = vec![boxcar(1., 2., 1.), boxcar(2., 3., 1.), point(2., 2.)];
        let a = go(&w, 12);
        exact_bounds(a.contrast.as_ref().unwrap(), q(0, 1), q(0, 1));
        assert_eq!(a.contrast.unwrap().sharp_endpoints_attained, [true; 2]);
        assert_eq!(a.strict_width_gain, Some(true));
        let z = issue_mixed_contrast(
            &clock(),
            Some(&w),
            Some(0.),
            Some([3., 8.]),
            Some([[0.; 2]; 2]),
            0,
        )
        .unwrap();
        assert_eq!(z.strict_width_gain, Some(false));
        assert_eq!(z.total_width_gain_bounds_cf, Some([q(0, 1), q(0, 1)]));
    }
}
