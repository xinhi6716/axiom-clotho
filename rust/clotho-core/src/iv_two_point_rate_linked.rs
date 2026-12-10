//! Two received point reports, one closed-band affine calibration parameter,
//! and one C² latent trace with simultaneous hard rate/curvature. Optimize
//! in latent contrast, not by enumerating the calibration band endpoints.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
    iv_two_point_curvature::TwoPointClock, iv_two_point_rate_curvature::upper_displacement,
};

#[path = "iv_two_point_rate_linked_residual.rs"]
pub mod residual;

type Band = [Rat; 2];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RateLinkedIssued {
    pub support_cf: [Exact; 2],
    pub endpoints_attained: [bool; 2],
    pub width_cf: Exact,
    pub feasible_calibration_cf: [Exact; 2],
    /// Closed optimizing sets of g for the two *limit values*, not generally
    /// sets of g permitting genuine C² endpoint attainment.
    pub optimizing_calibration_bands_cf: [[Exact; 2]; 2],
    /// Use an attaining optimizer when there is one; otherwise limit only.
    pub calibration_witnesses_cf: [Exact; 2],
    pub common_calibration_relaxed_hull_cf: [Exact; 2],
    /// Deliberately naive feasible-calibration-vertex-only diagnostic. Null
    /// if any needed vertex requires an irrational rational-transport value.
    pub vertex_only_hull_cf: Option<[Exact; 2]>,
    pub vertex_undercoverage: Option<bool>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RateLinkedForecast {
    Hold(&'static str),
    Issued(Box<RateLinkedIssued>),
}

fn zero() -> Rat {
    Rat::from_i64(0)
}
fn neg(x: &Rat) -> Rat {
    zero().sub(x)
}
fn half(x: Rat) -> Rat {
    x.div(&Rat::from_i64(2))
}
fn ordered(a: Rat, b: Rat) -> Band {
    if a <= b {
        [a, b]
    } else {
        [b, a]
    }
}
fn clamp(x: &Rat, b: &Band) -> Rat {
    x.clone().max(b[0].clone()).min(b[1].clone())
}
fn encode(b: &Band) -> [Exact; 2] {
    [cf(&b[0]), cf(&b[1])]
}

struct Model {
    h: Rat,
    tau: Rat,
    l: Rat,
    m: Rat,
}
impl Model {
    fn past_limit(&self) -> Rat {
        self.l.mul(&self.h)
    }
    /// Integral of max(-L,p-M*s) on [0,h].
    fn past(&self, p: &Rat) -> Rat {
        let w = p.add(&self.l);
        let mh = self.m.mul(&self.h);
        if w <= mh {
            half(w.mul(&w).div(&self.m)).sub(&self.past_limit())
        } else {
            p.mul(&self.h).sub(&half(mh.mul(&self.h)))
        }
    }
    /// Full-domain optimal contrast range for b*D + U(D), with both caps
    /// positive and D in [-Lh,Lh].
    fn global_arg(&self, b: &Rat) -> Band {
        if *b > zero() {
            return [self.past_limit(), self.past_limit()];
        }
        if *b == zero() {
            return [self.past(&self.l), self.past_limit()];
        }
        // For D=G(p) and p<L, the derivative with respect to p is
        // min(tau,(L-p)/M) + b*min(h,(p+L)/M). With b<0 it is
        // nonincreasing, starts >0 and ends <0. Beyond G(L) the
        // objective strictly falls (saturated future displacement).
        let low = neg(&self.l);
        let high = self.l.clone();
        let mut ps = vec![low.clone(), high.clone()];
        for p in [
            self.m.mul(&self.h).sub(&self.l),
            self.l.sub(&self.m.mul(&self.tau)),
        ] {
            if low < p && p < high {
                ps.push(p);
            }
        }
        ps.sort();
        ps.dedup();
        let deriv = |p: &Rat| {
            let df = self.l.sub(p).div(&self.m).min(self.tau.clone());
            let dp = p.add(&self.l).div(&self.m).min(self.h.clone());
            df.add(&b.mul(&dp))
        };
        let mut roots = Vec::with_capacity(4);
        for win in ps.windows(2) {
            let [u, v] = [&win[0], &win[1]];
            let (d, e) = (deriv(u), deriv(v));
            if d == zero() {
                roots.push(u.clone());
            }
            if d > zero() && e < zero() {
                roots.push(u.add(&v.sub(u).mul(&d).div(&d.sub(&e))));
            }
            if e == zero() {
                roots.push(v.clone());
            }
        }
        // Exact endpoint derivative signs stated above imply a root.
        [
            self.past(
                roots
                    .first()
                    .expect("positive-to-negative continuous derivative"),
            ),
            self.past(
                roots
                    .last()
                    .expect("positive-to-negative continuous derivative"),
            ),
        ]
    }
    /// Choose a contrast attaining an optimal C² value if any exist on the
    /// entire best face; otherwise return a limit contrast.
    fn witness_contrast(&self, b: &Band) -> Rat {
        if b[1] > self.past(&self.l) {
            return b[1].clone();
        }
        // For p<L, only a single constant acceleration +M through both
        // spans avoids a plateau kink; contacts at either exterior endpoint
        // are allowed. Both inequalities in p are inclusive.
        let p0 = self.m.mul(&self.h).sub(&self.l);
        let p1 = self.l.sub(&self.m.mul(&self.tau));
        if p0 <= p1 {
            let d = self.past(&p0).max(b[0].clone());
            if d <= self.past(&p1).min(b[1].clone()) {
                return d;
            }
        }
        b[0].clone()
    }
}
#[derive(Clone)]
struct Linear {
    a: Rat,
    b: Rat,
}
impl Linear {
    fn at(&self, x: &Rat) -> Rat {
        self.a.add(&self.b.mul(x))
    }
    fn argmax(&self, band: &Band) -> Band {
        if self.b > zero() {
            [band[1].clone(), band[1].clone()]
        } else if self.b < zero() {
            [band[0].clone(), band[0].clone()]
        } else {
            band.clone()
        }
    }
    fn neg(&self) -> Self {
        Self {
            a: neg(&self.a),
            b: neg(&self.b),
        }
    }
    fn sub(&self, other: &Self) -> Self {
        Self {
            a: self.a.sub(&other.a),
            b: self.b.sub(&other.b),
        }
    }
    fn add_scaled(&self, other: &Self, s: &Rat) -> Self {
        Self {
            a: self.a.add(&s.mul(&other.a)),
            b: self.b.add(&s.mul(&other.b)),
        }
    }
    fn inverse(&self, y: &Rat) -> Rat {
        y.sub(&self.a).div(&self.b)
    }
    fn mapped_band(&self, band: &Band) -> Band {
        ordered(self.at(&band[0]), self.at(&band[1]))
    }
    fn inverse_band(&self, band: &Band) -> Band {
        ordered(self.inverse(&band[0]), self.inverse(&band[1]))
    }
}
struct Opt {
    x: Rat,
    g: Rat,
    g_band: Band,
    attained: bool,
}
/// No square root or numerical endpoint evaluation here. The extended
/// residual model uses this geometry even on nonwinning irrational faces.
fn optimizer_band(model: &Model, y: &Linear, d: &Linear, feas: &Band) -> Band {
    if model.l == zero() || model.m == zero() {
        y.add_scaled(d, &model.tau.div(&model.h)).argmax(feas)
    } else if d.b == zero() {
        y.argmax(feas)
    } else {
        let arg = model.global_arg(&y.b.div(&d.b));
        let db = d.mapped_band(feas);
        d.inverse_band(&[clamp(&arg[0], &db), clamp(&arg[1], &db)])
    }
}
fn witness_g(model: &Model, d: &Linear, band: &Band) -> Rat {
    if model.l == zero() || model.m == zero() || d.b == zero() {
        band[0].clone()
    } else {
        d.inverse(&model.witness_contrast(&d.mapped_band(band)))
    }
}
fn optimize(model: &Model, y: &Linear, d: &Linear, feas: &Band) -> Option<Opt> {
    let g_band = optimizer_band(model, y, d, feas);
    let g = witness_g(model, d, &g_band);
    let (disp, attained) = upper_displacement(&model.h, &model.tau, &d.at(&g), &model.l, &model.m)?;
    Some(Opt {
        x: y.at(&g).add(&disp),
        g,
        g_band,
        attained,
    })
}
fn feasible(d: &Linear, band: &Band, limit: &Rat) -> Option<Band> {
    if d.b == zero() {
        return (d.a >= neg(limit) && d.a <= *limit).then(|| band.clone());
    }
    let clip = d.inverse_band(&[neg(limit), limit.clone()]);
    let lo = band[0].clone().max(clip[0].clone());
    let hi = band[1].clone().min(clip[1].clone());
    (lo <= hi).then_some([lo, hi])
}
fn fixed(model: &Model, y: &Linear, d: &Linear, g: &Rat) -> Option<Rat> {
    Some(
        y.at(g)
            .add(&upper_displacement(&model.h, &model.tau, &d.at(g), &model.l, &model.m)?.0),
    )
}
fn vertex_upper(model: &Model, y: &Linear, d: &Linear, band: &Band) -> Option<Rat> {
    Some(fixed(model, y, d, &band[0])?.max(fixed(model, y, d, &band[1])?))
}
fn relaxed(model: &Model, y: &Linear, d: &Linear, band: &Band) -> Rat {
    // Same g in both closed derivative relaxations. The minimum of two
    // affine upper lines can maximize only at a band endpoint or their seam.
    let ltime = model.l.mul(&model.tau);
    let s = model.tau.div(&model.h);
    let r = half(model.m.mul(&model.tau).mul(&model.h.add(&model.tau)));
    let at = |g: &Rat| y.at(g).add(&ltime.clone().min(s.mul(&d.at(g)).add(&r)));
    let mut hi = at(&band[0]).max(at(&band[1]));
    if d.b != zero() {
        let c = d.inverse(&ltime.sub(&r).div(&s));
        if c >= band[0] && c <= band[1] {
            hi = hi.max(at(&c));
        }
    }
    hi
}

/// The error relation is report minus latent: e_i=a_i+b_i*g, for a single
/// g shared across both points. All finite binary64 payloads are interpreted
/// exactly, including rational optimizing g which need not be binary64.
pub fn forecast_two_point_rate_linked(
    clock: &TwoPointClock,
    rate_cap: Option<f64>,
    curvature_cap: Option<f64>,
    readings: [Option<f64>; 2],
    error_affine: [Option<[f64; 2]>; 2],
    calibration: Option<[f64; 2]>,
) -> Result<RateLinkedForecast, String> {
    use RateLinkedForecast::{Hold, Issued};
    if let Some(why) = clock.hold_reason()? {
        return Ok(Hold(why));
    }
    let (Some(l),Some(m))=(rate_cap,curvature_cap) else {return Ok(Hold("missing_hard_bounds"));};
    if !l.is_finite() || l < 0. || !m.is_finite() || m < 0. {
        return Err("Require finite nonnegative rate and curvature caps".into());
    }
    let Some(band)=calibration else {return Ok(Hold("missing_calibration_band"));};
    if !band.iter().all(|x| x.is_finite()) || band[0] > band[1] {
        return Err("Require a finite ordered shared calibration band".into());
    }
    let [Some(e0),Some(e1)]=error_affine else {return Ok(Hold("missing_point_error_relation"));};
    if !e0.iter().chain(e1.iter()).all(|x| x.is_finite()) {
        return Err("Require finite signed affine error coefficients".into());
    }
    let [Some(y0),Some(y1)]=readings else {return Ok(Hold("missing_point_reading"));};
    if !y0.is_finite() || !y1.is_finite() {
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
    let latent = |report: f64, e: [f64; 2]| Linear {
        a: r(report).sub(&r(e[0])),
        b: neg(&r(e[1])),
    };
    let a = latent(y0, e0);
    let y = latent(y1, e1);
    let d = y.sub(&a);
    let Some(feas)=feasible(&d,&band.map(r),&model.past_limit()) else {
        return Ok(Hold("incompatible_calibration_band"));
    };
    let ny = y.neg();
    let nd = d.neg();
    let (Some(a),Some(b))=(optimize(&model,&ny,&nd,&feas),optimize(&model,&y,&d,&feas)) else {
        return Ok(Hold("nonrational_exact_endpoint"));
    };
    let support = [neg(&a.x), b.x];
    let relaxed = [
        neg(&relaxed(&model, &ny, &nd, &feas)),
        relaxed(&model, &y, &d, &feas),
    ];
    let verts = vertex_upper(&model, &ny, &nd, &feas)
        .zip(vertex_upper(&model, &y, &d, &feas))
        .map(|(l, u)| [neg(&l), u]);
    debug_assert!(relaxed[0] <= support[0] && support[0] <= support[1] && support[1] <= relaxed[1]);
    Ok(Issued(Box::new(RateLinkedIssued {
        support_cf: encode(&support),
        endpoints_attained: [a.attained, b.attained],
        width_cf: cf(&support[1].sub(&support[0])),
        feasible_calibration_cf: encode(&feas),
        optimizing_calibration_bands_cf: [encode(&a.g_band), encode(&b.g_band)],
        calibration_witnesses_cf: [cf(&a.g), cf(&b.g)],
        common_calibration_relaxed_hull_cf: encode(&relaxed),
        vertex_undercoverage: verts
            .as_ref()
            .map(|v| v[0] > support[0] || v[1] < support[1]),
        vertex_only_hull_cf: verts.as_ref().map(encode),
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn clock(h: f64, t: f64) -> TwoPointClock {
        TwoPointClock {
            event_at_s: [-h, 0.],
            available_at_s: [Some(-h), Some(0.)],
            issue_at_s: 0.,
            target_at_s: t,
            bounds_available_at_s: Some(-4.),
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
        clk: TwoPointClock,
        l: f64,
        m: f64,
        es: [[f64; 2]; 2],
        g: [f64; 2],
    ) -> RateLinkedForecast {
        forecast_two_point_rate_linked(&clk, Some(l), Some(m), [Some(0.); 2], es.map(Some), Some(g))
            .unwrap()
    }
    fn issued(x: RateLinkedForecast) -> Box<RateLinkedIssued> {
        let RateLinkedForecast::Issued(x)=x else {panic!("expected issued: {x:?}")};
        x
    }
    #[test]
    fn shared_calibration_vertices_undercover_both_open_interior_optima() {
        let p = issued(run(
            clock(1., 1.),
            1.,
            1.,
            [[0., 3.], [0., 1.]],
            [-0.125, 0.125],
        ));
        assert_eq!(p.support_cf, b((-7, 8), (7, 8)));
        assert_eq!(p.endpoints_attained, [false; 2]);
        assert_eq!(
            p.optimizing_calibration_bands_cf,
            [b((0, 1), (0, 1)), b((0, 1), (0, 1))]
        );
        assert_eq!(p.calibration_witnesses_cf, b((0, 1), (0, 1)));
        assert_eq!(p.vertex_only_hull_cf, Some(b((-27, 32), (27, 32))));
        assert_eq!(p.vertex_undercoverage, Some(true));
        assert_eq!(p.common_calibration_relaxed_hull_cf, b((-1, 1), (1, 1)));
    }
    #[test]
    fn exact_interior_optimizer_is_not_rounded_to_a_binary64_calibration() {
        let p = issued(run(
            clock(1., 1.),
            1.,
            1.,
            [[0., 5.], [0., 2.]],
            [-0.125, 0.125],
        ));
        assert_eq!(p.support_cf, b((-8, 9), (8, 9)));
        assert_eq!(p.calibration_witnesses_cf, b((1, 18), (-1, 18)));
        assert_eq!(
            p.optimizing_calibration_bands_cf,
            [b((1, 18), (1, 18)), b((-1, 18), (-1, 18))]
        );
        assert_eq!(p.endpoints_attained, [false; 2]);
    }
    #[test]
    fn flat_optima_return_whole_calibration_faces_and_attaining_witnesses() {
        let p = issued(run(clock(1., 1.), 2., 1., [[0., 2.], [0., 1.]], [-2., 2.]));
        assert_eq!(p.support_cf, b((-1, 1), (1, 1)));
        assert_eq!(p.endpoints_attained, [true; 2]);
        assert_eq!(
            p.optimizing_calibration_bands_cf,
            [b((-1, 2), (3, 2)), b((-3, 2), (1, 2))]
        );
        assert_eq!(p.vertex_only_hull_cf, Some(b((-1, 2), (1, 2))));
        let plateau = issued(run(clock(1., 1.), 1., 1., [[0., 2.], [0., 0.]], [-2., 2.]));
        assert_eq!(plateau.feasible_calibration_cf, b((-1, 2), (1, 2)));
        assert_eq!(
            plateau.optimizing_calibration_bands_cf,
            [b((-1, 2), (-1, 4)), b((1, 4), (1, 2))]
        );
        assert_eq!(plateau.endpoints_attained, [true; 2]);
        assert_eq!(plateau.calibration_witnesses_cf, b((-1, 2), (1, 2)));
        assert_eq!(plateau.vertex_undercoverage, Some(false));
        let seam = issued(run(
            clock(1., 1.),
            1.,
            1.,
            [[0., 2.], [0., 0.]],
            [-0.25, 0.25],
        ));
        assert_eq!(seam.endpoints_attained, [false; 2]);
    }
    #[test]
    fn irrelevant_irrational_vertices_do_not_block_sharp_rational_support() {
        let p = issued(run(clock(3., 0.5), 1., 1., [[0., 2.], [0., 0.]], [-1., 1.]));
        assert_eq!(p.support_cf, b((-1, 2), (1, 2)));
        assert_eq!(p.endpoints_attained, [true; 2]);
        assert_eq!(p.vertex_only_hull_cf, None);
        assert_eq!(p.vertex_undercoverage, None);
        assert_eq!(
            run(clock(3., 0.5), 1., 1., [[0., 2.], [0., 0.]], [-1., -1.]),
            RateLinkedForecast::Hold("nonrational_exact_endpoint")
        );
    }
    #[test]
    fn affine_caps_and_empty_or_singleton_rate_clip_are_exact() {
        let p = issued(run(
            clock(1., 1.),
            1.,
            0.,
            [[1., 3.], [-1., -1.]],
            [-1., 1.],
        ));
        // z0=-1-3g, z1=1+g, D=2+4g. Accepted g in [-3/4,-1/4].
        assert_eq!(p.feasible_calibration_cf, b((-3, 4), (-1, 4)));
        assert_eq!(p.support_cf, b((-3, 4), (7, 4)));
        assert_eq!(p.endpoints_attained, [true; 2]);
        assert_eq!(p.common_calibration_relaxed_hull_cf, p.support_cf);
        let c = issued(run(clock(1., 1.), 0., 4., [[0., 2.], [0., 2.]], [-1., 1.]));
        assert_eq!(c.support_cf, b((-2, 1), (2, 1)));
        assert_eq!(c.endpoints_attained, [true; 2]);
        let p = issued(run(
            clock(1., 1.),
            1.,
            1.,
            [[0., 2.], [0., 0.]],
            [-1., -0.5],
        ));
        assert_eq!(p.feasible_calibration_cf, b((-1, 2), (-1, 2)));
        assert_eq!(p.support_cf, b((-1, 1), (-1, 2)));
        assert_eq!(p.endpoints_attained, [true, false]);
        assert_eq!(
            run(clock(1., 1.), 1., 1., [[0., 2.], [0., 0.]], [-1., -0.75]),
            RateLinkedForecast::Hold("incompatible_calibration_band")
        );
    }
    #[test]
    fn shared_equal_sensitivity_changes_level_not_past_rate() {
        let p = issued(run(
            clock(1., 0.5),
            1.,
            1.,
            [[0., 2.], [0., 2.]],
            [-0.125, 0.25],
        ));
        // Exact D=0 yields [-3/8,3/8] plus true recent level [-1/2,1/4].
        assert_eq!(p.support_cf, b((-7, 8), (5, 8)));
        assert_eq!(p.endpoints_attained, [true; 2]);
        assert_eq!(p.calibration_witnesses_cf, b((1, 4), (-1, 8)));
    }
}
