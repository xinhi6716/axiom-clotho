//! One shared affine report calibration plus two independent bounded signed
//! residuals. The future value is latent; all three errors are past-only.
use super::{
    encode, fixed, half, neg, optimizer_band, relaxed, witness_g, zero, Band, Linear, Model,
};
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
    iv_two_point_curvature::TwoPointClock, iv_two_point_rate_curvature::upper_displacement,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedResidualIssued {
    pub support_cf: [Exact; 2],
    pub endpoints_attained: [bool; 2],
    pub width_cf: Exact,
    pub feasible_calibration_cf: [Exact; 2],
    pub optimizing_calibration_bands_cf: [[Exact; 2]; 2],
    pub calibration_witnesses_cf: [Exact; 2],
    /// [early, recent] true past point values at each selected lower/upper g.
    pub optimizing_prefixes_cf: [[Exact; 2]; 2],
    pub common_calibration_relaxed_hull_cf: [Exact; 2],
    pub vertex_only_hull_cf: Option<[Exact; 2]>,
    pub vertex_undercoverage: Option<bool>,
    /// Same joint derivative model after losing the calibration link.
    pub cartesian_hull_cf: Option<[Exact; 2]>,
    pub cartesian_endpoints_attained: Option<[bool; 2]>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinkedResidualForecast {
    Hold(&'static str),
    Issued(Box<LinkedResidualIssued>),
}

fn constant(a: Rat) -> Linear {
    Linear { a, b: zero() }
}
fn shift(x: &Linear, t: &Rat) -> Linear {
    Linear {
        a: x.a.add(t),
        b: x.b.clone(),
    }
}
fn intersect(a: &Band, b: &Band) -> Option<Band> {
    let lo = a[0].clone().max(b[0].clone());
    let hi = a[1].clone().min(b[1].clone());
    (lo <= hi).then_some([lo, hi])
}
/// Clip a closed calibration band by f(g) <= bound, exactly.
fn clip(f: &Linear, bound: &Rat, mut b: Band) -> Option<Band> {
    if f.b > zero() {
        b[1] = b[1].clone().min(f.inverse(bound));
    } else if f.b < zero() {
        b[0] = b[0].clone().max(f.inverse(bound));
    } else if f.a > *bound {
        return None;
    }
    (b[0] <= b[1]).then_some(b)
}

struct BoxLines {
    early: [Linear; 2],
    recent: [Linear; 2],
}
impl BoxLines {
    fn reflect(&self) -> Self {
        let flip = |p: &[Linear; 2]| [p[1].neg(), p[0].neg()];
        Self {
            early: flip(&self.early),
            recent: flip(&self.recent),
        }
    }
    fn feasible(&self, cap: &Rat, b: Band) -> Option<Band> {
        // Intersection with |z1 - z0| <= Lh. Every retained g admits an affine trace.
        let b = clip(&self.recent[0].sub(&self.early[1]), cap, b)?;
        clip(&self.early[0].sub(&self.recent[1]), cap, b)
    }
    fn faces(&self, cap: &Rat, b: &Band) -> Vec<Face> {
        // At fixed g choose largest feasible recent level y and largest simultaneous
        // contrast d. y=min(B1,B0+C), d=min(C,y-A0)=min(C,B1-A0), as B0>=A0.
        let ys = [self.recent[1].clone(), shift(&self.early[1], cap)];
        let ds = [self.recent[1].sub(&self.early[0]), constant(cap.clone())];
        let mut cuts = vec![b[0].clone(), b[1].clone()];
        for pair in [&ys, &ds] {
            let diff = pair[0].sub(&pair[1]);
            if diff.b != zero() {
                let g = diff.inverse(&zero());
                if b[0] < g && g < b[1] {
                    cuts.push(g);
                }
            }
        }
        cuts.sort();
        cuts.dedup();
        let make = |lo: &Rat, hi: &Rat| {
            let mid = half(lo.add(hi));
            let active = |p: &[Linear; 2]| {
                if p[0].at(&mid) <= p[1].at(&mid) {
                    p[0].clone()
                } else {
                    p[1].clone()
                }
            };
            Face {
                span: [lo.clone(), hi.clone()],
                y: active(&ys),
                d: active(&ds),
            }
        };
        if cuts.len() == 1 {
            return vec![make(&cuts[0], &cuts[0])];
        }
        cuts.windows(2).map(|w| make(&w[0], &w[1])).collect()
    }
    fn cartesian_upper(&self, model: &Model, b: &Band) -> Option<(Rat, bool)> {
        let a0 = self.early[0].mapped_band(b)[0].clone();
        let b0 = self.early[1].mapped_band(b)[1].clone();
        let b1 = self.recent[1].mapped_band(b)[1].clone();
        let cap = model.past_limit();
        let y = b1.min(b0.add(&cap));
        let d = cap.min(y.sub(&a0));
        let (u, attained) = upper_displacement(&model.h, &model.tau, &d, &model.l, &model.m)?;
        Some((y.add(&u), attained))
    }
}
struct Face {
    span: Band,
    y: Linear,
    d: Linear,
}
struct Side {
    x: Rat,
    g: Rat,
    gb: Band,
    prefix: Band,
    attained: bool,
    control: Rat,
    vertices: Option<Rat>,
}

fn side(model: &Model, box_lines: &BoxLines, feas: &Band) -> Option<Side> {
    let faces = box_lines.faces(&model.past_limit(), feas);
    // F(g)=y(g)+U(d(g)) is concave: y,d are minima of affine lines and
    // U is nondecreasing and concave (mix admissible corrected histories).
    // An optimizer outside a given face must lie beyond an optimizing end of
    // that face. Conversely these constraints on every covering face suffice.
    // Thus obtain the exact global band using rational abscissas only, even
    // if losing faces have irrational endpoint values.
    let mut best = feas.clone();
    for f in &faces {
        let a = optimizer_band(model, &f.y, &f.d, &f.span);
        if a[0] > f.span[0] {
            best[0] = best[0].clone().max(a[0].clone());
        }
        if a[1] < f.span[1] {
            best[1] = best[1].clone().min(a[1].clone());
        }
    }
    debug_assert!(best[0] <= best[1]);
    let mut witness = None;
    for f in &faces {
        if let Some(b) = intersect(&best, &f.span) {
            let g = witness_g(model, &f.d, &b);
            let (y, d) = (f.y.at(&g), f.d.at(&g));
            let (u, attained) = upper_displacement(&model.h, &model.tau, &d, &model.l, &model.m)?;
            if witness.is_none() || attained {
                witness = Some((y.add(&u), g, [y.sub(&d), y], attained));
            }
            if attained {
                break;
            }
        }
    }
    let (x, g, prefix, attained) = witness.expect("a global optimizer belongs to a covering face");
    let control = faces
        .iter()
        .map(|f| relaxed(model, &f.y, &f.d, &f.span))
        .max()
        .expect("nonempty feasible band");
    let (first, last) = (&faces[0], &faces[faces.len() - 1]);
    let vertices = fixed(model, &first.y, &first.d, &feas[0])
        .zip(fixed(model, &last.y, &last.d, &feas[1]))
        .map(|(l, r)| l.max(r));
    Some(Side {
        x,
        g,
        gb: best,
        prefix,
        attained,
        control,
        vertices,
    })
}

/// A common g lies in calibration; residual i independently lies in its
/// declared closed signed range. Report i minus its true level is ai+bi*g+ui.
pub fn forecast_two_point_rate_linked_residual(
    clock: &TwoPointClock,
    rate_cap: Option<f64>,
    curvature_cap: Option<f64>,
    readings: [Option<f64>; 2],
    error_affine: [Option<[f64; 2]>; 2],
    residuals: [Option<[f64; 2]>; 2],
    calibration: Option<[f64; 2]>,
) -> Result<LinkedResidualForecast, String> {
    use LinkedResidualForecast::{Hold, Issued};
    if let Some(reason) = clock.hold_reason()? {
        return Ok(Hold(reason));
    }
    let (Some(l),Some(m)) = (rate_cap,curvature_cap) else {return Ok(Hold("missing_hard_bounds"));};
    if !l.is_finite() || !m.is_finite() || l < 0. || m < 0. {
        return Err("Require finite nonnegative rate and curvature caps".into());
    }
    let Some(band)=calibration else {return Ok(Hold("missing_calibration_band"));};
    let proper = |b: &[f64; 2]| b[0].is_finite() && b[1].is_finite() && b[0] <= b[1];
    if !proper(&band) {
        return Err("Require a finite ordered shared calibration band".into());
    }
    let [Some(e0),Some(e1)]=error_affine else {return Ok(Hold("missing_point_error_relation"));};
    if !e0.iter().chain(&e1).all(|x| x.is_finite()) {
        return Err("Require finite signed affine error coefficients".into());
    }
    let [Some(u0),Some(u1)]=residuals else {return Ok(Hold("missing_point_residual"));};
    if !proper(&u0) || !proper(&u1) {
        return Err("Require finite ordered signed residual bands".into());
    }
    let [Some(r0),Some(r1)]=readings else {return Ok(Hold("missing_point_reading"));};
    if !r0.is_finite() || !r1.is_finite() {
        return Err("Visible point reports must be finite".into());
    }
    let r = Rat::from_f64;
    let [t0, t1] = clock.event_at_s.map(r);
    let model = Model {
        h: t1.sub(&t0),
        tau: r(clock.target_at_s).sub(&t1),
        l: r(l),
        m: r(m),
    };
    let latent = |reading: f64, e: [f64; 2], u: [f64; 2]| {
        let center = Linear {
            a: r(reading).sub(&r(e[0])),
            b: neg(&r(e[1])),
        };
        [
            shift(&center, &neg(&r(u[1]))),
            shift(&center, &neg(&r(u[0]))),
        ]
    };
    let bx = BoxLines {
        early: latent(r0, e0, u0),
        recent: latent(r1, e1, u1),
    };
    let Some(feas)=bx.feasible(&model.past_limit(),band.map(r)) else{return Ok(Hold("incompatible_calibration_band"));};
    let mirror = bx.reflect();
    let (Some(lo),Some(hi))=(side(&model,&mirror,&feas),side(&model,&bx,&feas)) else{return Ok(Hold("nonrational_exact_endpoint"));};
    let support = [neg(&lo.x), hi.x];
    let relax = [neg(&lo.control), hi.control];
    let verts = lo.vertices.zip(hi.vertices).map(|(a, b)| [neg(&a), b]);
    let cart = mirror
        .cartesian_upper(&model, &feas)
        .zip(bx.cartesian_upper(&model, &feas))
        .map(|((a, x), (b, y))| ([neg(&a), b], [x, y]));
    debug_assert!(relax[0] <= support[0] && support[0] <= support[1] && support[1] <= relax[1]);
    debug_assert!(cart
        .as_ref()
        .map_or(true, |(c, _)| c[0] <= support[0] && support[1] <= c[1]));
    Ok(Issued(Box::new(LinkedResidualIssued {
        support_cf: encode(&support),
        endpoints_attained: [lo.attained, hi.attained],
        width_cf: cf(&support[1].sub(&support[0])),
        feasible_calibration_cf: encode(&feas),
        optimizing_calibration_bands_cf: [encode(&lo.gb), encode(&hi.gb)],
        calibration_witnesses_cf: [cf(&lo.g), cf(&hi.g)],
        optimizing_prefixes_cf: [encode(&lo.prefix.map(|v| neg(&v))), encode(&hi.prefix)],
        common_calibration_relaxed_hull_cf: encode(&relax),
        vertex_undercoverage: verts
            .as_ref()
            .map(|v| v[0] > support[0] || v[1] < support[1]),
        vertex_only_hull_cf: verts.as_ref().map(encode),
        cartesian_hull_cf: cart.as_ref().map(|(c, _)| encode(c)),
        cartesian_endpoints_attained: cart.map(|(_, f)| f),
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_two_point_rate_box::forecast_two_point_rate_box;
    use crate::iv_two_point_rate_linked::{forecast_two_point_rate_linked, RateLinkedForecast};
    fn clk(h: f64, t: f64) -> TwoPointClock {
        TwoPointClock {
            event_at_s: [-h, 0.],
            available_at_s: [Some(-h), Some(0.)],
            issue_at_s: 0.,
            target_at_s: t,
            bounds_available_at_s: Some(-8.),
            qualified_clock: true,
            ordered_ties: true,
            independent_bounds_qualified: true,
        }
    }
    fn q(n: i64, d: i64) -> Exact {
        cf(&Rat::from_i64(n).div(&Rat::from_i64(d)))
    }
    fn b(x: (i64, i64), y: (i64, i64)) -> [Exact; 2] {
        [q(x.0, x.1), q(y.0, y.1)]
    }
    fn run(
        clock: &TwoPointClock,
        l: f64,
        m: f64,
        es: [[f64; 2]; 2],
        u: [[f64; 2]; 2],
        g: [f64; 2],
    ) -> LinkedResidualForecast {
        forecast_two_point_rate_linked_residual(
            clock,
            Some(l),
            Some(m),
            [Some(0.); 2],
            es.map(Some),
            u.map(Some),
            Some(g),
        )
        .unwrap()
    }
    fn issued(f: LinkedResidualForecast) -> Box<LinkedResidualIssued> {
        let LinkedResidualForecast::Issued(x)=f else{panic!("expected issued: {f:?}");};
        x
    }
    #[test]
    fn residual_bridge_interior_optima_sharper_than_both_matched_controls() {
        let x = issued(run(
            &clk(1., 1.),
            1.,
            1.,
            [[0., 3.], [0., 1.]],
            [[-0.0625, 0.0625]; 2],
            [-0.125, 0.125],
        ));
        assert_eq!(x.support_cf, b((-1, 1), (1, 1)));
        assert_eq!(x.width_cf, q(2, 1));
        assert_eq!(x.endpoints_attained, [false; 2]);
        assert_eq!(x.calibration_witnesses_cf, b((1, 16), (-1, 16)));
        assert_eq!(
            x.optimizing_calibration_bands_cf,
            [b((1, 16), (1, 16)), b((-1, 16), (-1, 16))]
        );
        assert_eq!(
            x.optimizing_prefixes_cf,
            [b((-1, 8), (-1, 8)), b((1, 8), (1, 8))]
        );
        assert_eq!(x.vertex_only_hull_cf, Some(b((-127, 128), (127, 128))));
        assert_eq!(x.vertex_undercoverage, Some(true));
        assert_eq!(x.common_calibration_relaxed_hull_cf, b((-9, 8), (9, 8)));
        assert_eq!(x.cartesian_hull_cf, Some(b((-19, 16), (19, 16))));
        assert_eq!(x.cartesian_endpoints_attained, Some([true; 2]));
    }
    #[test]
    fn exact_speed_clips_both_feasible_band_and_the_winning_interior_seam() {
        let x = issued(run(
            &clk(1., 1.),
            1.,
            0.,
            [[0., -1.], [0., 1.]],
            [[-1., 1.]; 2],
            [-2., 2.],
        ));
        assert_eq!(x.feasible_calibration_cf, b((-3, 2), (3, 2)));
        assert_eq!(x.support_cf, b((-5, 2), (5, 2)));
        assert_eq!(x.endpoints_attained, [true; 2]);
        assert_eq!(x.calibration_witnesses_cf, b((1, 2), (-1, 2)));
        assert_eq!(
            x.optimizing_prefixes_cf,
            [b((-1, 2), (-3, 2)), b((1, 2), (3, 2))]
        );
        assert_eq!(x.vertex_only_hull_cf, Some(b((-3, 2), (3, 2))));
        assert_eq!(x.cartesian_hull_cf, Some(b((-7, 2), (7, 2))));
        assert_eq!(x.common_calibration_relaxed_hull_cf, x.support_cf);
        assert_eq!(
            run(
                &clk(1., 1.),
                1.,
                0.,
                [[0., -1.], [0., 1.]],
                [[-1., 1.]; 2],
                [2., 3.]
            ),
            LinkedResidualForecast::Hold("incompatible_calibration_band")
        );
    }
    #[test]
    fn flat_global_band_includes_its_unattained_boundary_not_just_attaining_g() {
        let x = issued(run(
            &clk(1., 1.),
            1.,
            1.,
            [[0., 2.], [0., 0.]],
            [[-0.25, 0.25], [0.; 2]],
            [-0.125, 0.5],
        ));
        assert_eq!(x.support_cf, b((-1, 1), (1, 1)));
        assert_eq!(x.endpoints_attained, [false, true]);
        assert_eq!(
            x.optimizing_calibration_bands_cf,
            [b((-1, 8), (-1, 8)), b((1, 8), (1, 2))]
        );
        assert_ne!(x.calibration_witnesses_cf[1], q(1, 8));
    }
    #[test]
    fn irrational_losing_faces_do_not_block_but_irrational_global_support_holds() {
        let es = [[0., 2.], [0., 0.]];
        let u = [[-0.25, 0.25], [0.; 2]];
        let c = clk(3., 0.5);
        let x = issued(run(&c, 1., 1., es, u, [-1.5, 1.5]));
        assert_eq!(x.support_cf, b((-1, 2), (1, 2)));
        assert_eq!(x.endpoints_attained, [true; 2]);
        assert_eq!(x.vertex_only_hull_cf, None);
        assert_eq!(x.vertex_undercoverage, None);
        assert_eq!(
            run(&c, 1., 1., es, u, [-1.5, -1.5]),
            LinkedResidualForecast::Hold("nonrational_exact_endpoint")
        );
    }
    #[test]
    fn zero_residuals_reduce_to_linked_even_at_flat_and_irrational_faces() {
        for es in [
            [[0., 3.], [0., 1.]],
            [[0., 5.], [0., 2.]],
            [[1., -1.], [0., 2.]],
            [[0., 2.], [0., 0.]],
        ] {
            for g in [[-0.125, 0.125], [-1., 1.], [-1., -1.], [0.; 2]] {
                for (h, t, l, m) in [
                    (1., 1., 1., 1.),
                    (1., 1., 2., 1.),
                    (3., 0.5, 1., 1.),
                    (1., 1., 1., 0.),
                    (1., 1., 0., 1.),
                ] {
                    let c = clk(h, t);
                    let old = forecast_two_point_rate_linked(
                        &c,
                        Some(l),
                        Some(m),
                        [Some(0.); 2],
                        es.map(Some),
                        Some(g),
                    )
                    .unwrap();
                    let new = run(&c, l, m, es, [[0.; 2]; 2], g);
                    match (old, new) {
                        (RateLinkedForecast::Hold(a), LinkedResidualForecast::Hold(b)) => {
                            assert_eq!(a, b)
                        }
                        (RateLinkedForecast::Issued(a), LinkedResidualForecast::Issued(b)) => {
                            assert_eq!(
                                (
                                    a.support_cf,
                                    a.endpoints_attained,
                                    a.feasible_calibration_cf,
                                    a.optimizing_calibration_bands_cf,
                                    a.common_calibration_relaxed_hull_cf,
                                    a.vertex_only_hull_cf
                                ),
                                (
                                    b.support_cf,
                                    b.endpoints_attained,
                                    b.feasible_calibration_cf,
                                    b.optimizing_calibration_bands_cf,
                                    b.common_calibration_relaxed_hull_cf,
                                    b.vertex_only_hull_cf
                                )
                            );
                        }
                        (a, b) => panic!("mismatch: {a:?} {b:?}"),
                    }
                }
            }
        }
    }
    #[test]
    fn fixed_calibration_reduces_to_cartesian_solver_with_signed_offsets_and_one_sided_residuals() {
        let es = [[0.5, 2.], [-0.25, 3.]];
        for g in [-1., 0., 0.125, 0.5] {
            for (h, t, l, m) in [
                (1., 1., 1., 1.),
                (2., 0.5, 1., 1.),
                (1., 1., 0., 1.),
                (1., 0.5, 1., 0.),
            ] {
                for u in [
                    [[-0.5, 0.], [0., 0.25]],
                    [[0.; 2], [-2., 1.]],
                    [[-2., 0.25], [-1., -0.5]],
                ] {
                    let c = clk(h, t);
                    let corrected = [(-es[0][0] - es[0][1] * g), (-es[1][0] - es[1][1] * g)];
                    let old = forecast_two_point_rate_box(
                        &c,
                        Some(l),
                        Some(m),
                        corrected.map(Some),
                        u.map(Some),
                    )
                    .unwrap();
                    match run(&c, l, m, es, u, [g, g]) {
                        LinkedResidualForecast::Hold(r) => assert_eq!(
                            r,
                            if old.status == "incompatible_point_boxes" {
                                "incompatible_calibration_band"
                            } else {
                                old.status
                            }
                        ),
                        LinkedResidualForecast::Issued(x) => {
                            assert_eq!(old.support_cf.as_ref(), Some(&x.support_cf));
                            assert_eq!(old.endpoints_attained, Some(x.endpoints_attained));
                            assert_eq!(old.optimizing_prefixes_cf, Some(x.optimizing_prefixes_cf));
                            assert_eq!(
                                old.common_prefix_intersection_hull_cf,
                                Some(x.common_calibration_relaxed_hull_cf)
                            );
                            assert_eq!(old.support_cf, x.cartesian_hull_cf);
                            assert_eq!(old.endpoints_attained, x.cartesian_endpoints_attained);
                        }
                    }
                }
            }
        }
    }
}
