//! Sharp support for a future latent acquisition of a C² trace with bounded
//! curvature, using the original positive point/boxcar mixture operators.
//! The exact radius is a rational plus positive square-root terms. Separate
//! rational bounds enclose it even when no rational equality is possible.
use crate::{
    iv_curvature_aperture::ApertureClock, iv_forest_rational::Rat, iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::{cmp::Ordering, collections::BTreeMap};

fn n(v: i64) -> Rat {
    Rat::from_i64(v)
}
fn r(v: f64) -> Rat {
    Rat::from_f64(v)
}
fn abs(v: &Rat) -> Rat {
    if v.sign() == Ordering::Less {
        n(0).sub(v)
    } else {
        v.clone()
    }
}
fn orient(v: &Rat, sign: Ordering) -> Rat {
    if sign == Ordering::Less {
        n(0).sub(v)
    } else {
        v.clone()
    }
}

/// Each component's mass is normalized by the sum in its own window.
#[derive(Clone, Debug)]
pub enum MixedPart {
    Point {
        at_s: f64,
        weight: f64,
    },
    Boxcar {
        start_s: f64,
        end_s: f64,
        weight: f64,
    },
}
#[derive(Clone, Debug)]
pub struct MixedWindow {
    pub parts: Vec<MixedPart>,
}

impl MixedPart {
    fn params(&self) -> (f64, f64, f64) {
        match *self {
            Self::Point { at_s, weight } => (at_s, at_s, weight),
            Self::Boxcar {
                start_s,
                end_s,
                weight,
            } => (start_s, end_s, weight),
        }
    }
}
impl MixedWindow {
    pub(crate) fn extent(&self) -> Result<[f64; 2], String> {
        if self.parts.is_empty() || self.parts.len() > 32 {
            return Err("expected 1..32 point or boxcar components per window".into());
        }
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for p in &self.parts {
            let (l, h, m) = p.params();
            if !l.is_finite()
                || !h.is_finite()
                || !m.is_finite()
                || m <= 0.
                || (matches!(p, MixedPart::Boxcar { .. }) && l >= h)
            {
                return Err(
                    "require finite positive masses, finite times, and positive boxcar lengths"
                        .into(),
                );
            }
            lo = lo.min(l);
            hi = hi.max(h);
        }
        Ok([lo, hi])
    }
    pub(crate) fn mass_center(&self) -> (Rat, Rat) {
        let (mut mass, mut integral) = (n(0), n(0));
        for p in &self.parts {
            let (l, h, w) = p.params();
            let w = r(w);
            mass = mass.add(&w);
            integral = integral.add(&r(l).add(&r(h)).mul(&w));
        }
        let c = integral.div(&mass.mul(&n(2)));
        (mass, c)
    }
}
/// The gate does not require the two already-observed windows to be disjoint.
pub fn mixed_hold(
    clock: &ApertureClock,
    ws: &[MixedWindow; 3],
) -> Result<Option<&'static str>, String> {
    if let Some(s) = clock.metadata_hold()? {
        return Ok(Some(s));
    }
    let b = [ws[0].extent()?, ws[1].extent()?, ws[2].extent()?];
    for (i, extent) in b[..2].iter().enumerate() {
        let Some(t) = clock.received_at_s[i] else {return Ok(Some("missing_or_late_receipt"));};
        if extent[1] > t || (extent[1] == t && !clock.ordered_ties) {
            return Ok(Some("window_not_complete_at_receipt"));
        }
    }
    if b[2][0] <= clock.issue_at_s {
        return Ok(Some("target_window_not_strictly_future"));
    }
    let [x, y, z] = [&ws[0], &ws[1], &ws[2]].map(|w| w.mass_center().1);
    if !(x < y && y < z) {
        return Ok(Some("strictly_ordered_centroids_required"));
    }
    Ok(None)
}

struct Poly {
    a: Rat,
    b: Rat,
    c: Rat,
}
impl Poly {
    fn eval(&self, x: &Rat) -> Rat {
        self.a.mul(x).add(&self.b).mul(x).add(&self.c)
    }
    fn prim(&self, x: &Rat) -> Rat {
        self.a
            .div(&n(3))
            .mul(x)
            .add(&self.b.div(&n(2)))
            .mul(x)
            .add(&self.c)
            .mul(x)
    }
}
pub(crate) struct Areas {
    pub(crate) signed: Rat,
    pub(crate) lower: Rat,
    pub(crate) upper: Rat,
    pub(crate) constant: Rat,
    pub(crate) terms: BTreeMap<Rat, Rat>, // radicand -> summed coefficient
    pub(crate) attainable: bool,
    previous: Ordering,
    irrational_crossings: usize,
}
impl Areas {
    fn new() -> Self {
        Self {
            signed: n(0),
            lower: n(0),
            upper: n(0),
            constant: n(0),
            terms: BTreeMap::new(),
            attainable: true,
            previous: Ordering::Equal,
            irrational_crossings: 0,
        }
    }
    fn sign_run(&mut self, s: Ordering) {
        if s != Ordering::Equal && self.previous != Ordering::Equal && s != self.previous {
            self.attainable = false;
        }
        self.previous = s;
    }
    fn rational(&mut self, v: &Rat) {
        self.lower = self.lower.add(v);
        self.upper = self.upper.add(v);
        self.constant = self.constant.add(v);
    }
    // On a monotone interval opposite endpoint signs locate exactly one simple
    // zero. Equal signs never mask a second zero, as the vertex was split first.
    fn monotone(&mut self, p: &Poly, l: &Rat, h: &Rat, width: &Rat, steps: u8) {
        let fl = p.eval(l);
        let fh = p.eval(h);
        let sl = fl.sign();
        let sh = fh.sign();
        let pl = p.prim(l);
        let ph = p.prim(h);
        if sl == Ordering::Equal || sh == Ordering::Equal || sl == sh {
            self.sign_run(if sl == Ordering::Equal { sh } else { sl });
            self.rational(&abs(&ph.sub(&pl)).mul(width));
            return;
        }
        self.sign_run(sl);
        self.sign_run(sh);
        let d = p.b.mul(&p.b).sub(&n(4).mul(&p.a.mul(&p.c)));
        let root = if p.a == n(0) {
            Some(n(0).sub(&p.c).div(&p.b))
        } else {
            // 2*A*root+B has the sign of the right-hand side of the crossing.
            d.sqrt_exact()
                .map(|sq| orient(&sq, sh).sub(&p.b).div(&n(2).mul(&p.a)))
        };
        if let Some(z) = root {
            debug_assert!(l < &z && &z < h);
            let pz = p.prim(&z);
            self.rational(&abs(&pz.sub(&pl)).add(&abs(&ph.sub(&pz))).mul(width));
            return;
        }
        // P(z)=(-D*z-B*C)/(6*A) at either root z. In the absolute area
        // sl*(2P(z)-P(l)-P(h)), the radical coefficient is positive at BOTH
        // the up- and down-crossing: D/(6*A^2) (normalized-time units).
        self.irrational_crossings += 1;
        let two_a = n(2).mul(&p.a);
        let pr = n(0)
            .sub(&d.mul(&n(0).sub(&p.b).div(&two_a)).add(&p.b.mul(&p.c)))
            .div(&n(6).mul(&p.a));
        let off = orient(&n(2).mul(&pr).sub(&pl).sub(&ph), sl).mul(width);
        self.constant = self.constant.add(&off);
        let coeff = width.mul(&d).div(&n(6).mul(&p.a.mul(&p.a)));
        let e = self.terms.entry(d).or_insert_with(|| n(0));
        *e = e.add(&coeff);
        // Bisection here affects only the companion rational enclosure, NOT
        // the exact radical. The monotone unresolved strip is bounded above
        // by its endpoint maximum times its length, below by |signed area|.
        let (mut left, mut right) = (l.clone(), h.clone());
        let (mut vl, mut vr) = (fl, fh);
        for _ in 0..steps {
            let mid = left.add(&right).div(&n(2));
            let v = p.eval(&mid);
            debug_assert!(v.sign() != Ordering::Equal);
            if v.sign() == sl {
                left = mid;
                vl = v;
            } else {
                right = mid;
                vr = v;
            }
        }
        let (p0, p1) = (p.prim(&left), p.prim(&right));
        let known = abs(&p0.sub(&pl)).add(&abs(&ph.sub(&p1)));
        self.lower = self.lower.add(&known.add(&abs(&p1.sub(&p0))).mul(width));
        self.upper = self.upper.add(
            &known
                .add(&right.sub(&left).mul(&abs(&vl).max(abs(&vr))))
                .mul(width),
        );
    }
    fn piece(&mut self, p: &Poly, w: &Rat, steps: u8) {
        self.signed = self.signed.add(&p.prim(&n(1)).mul(w));
        if p.a == n(0) && p.b == n(0) && p.c == n(0) {
            // A positive-length zero interval lets continuous curvature change sign.
            self.sign_run(Ordering::Equal);
            return;
        }
        if p.a != n(0) {
            let v = n(0).sub(&p.b).div(&n(2).mul(&p.a));
            if v > n(0) && v < n(1) {
                self.monotone(p, &n(0), &v, w, steps);
                self.monotone(p, &v, &n(1), w, steps);
                return;
            }
        }
        self.monotone(p, &n(0), &n(1), w, steps);
    }
}
/// E[(T-s)+] has a derivative jump at an atom and a constant second
/// derivative on a boxcar. Both K and K' start at zero by affine annihilation.
pub(crate) fn integrate<const N: usize>(
    ws: &[&MixedWindow; N],
    masses: &[&Rat; N],
    mult: [Rat; N],
    steps: u8,
) -> Areas {
    let mut ev: BTreeMap<Rat, (Rat, Rat)> = BTreeMap::new(); // atom, density jump
    for (i, w) in ws.iter().enumerate() {
        let scale = mult[i].div(&masses[i]);
        for part in &w.parts {
            let (l, h, m) = part.params();
            let (l, h, sm) = (r(l), r(h), scale.mul(&r(m)));
            if l == h {
                let e = ev.entry(l).or_insert_with(|| (n(0), n(0)));
                e.0 = e.0.add(&sm);
            } else {
                let density = sm.div(&h.sub(&l));
                let e = ev.entry(l).or_insert_with(|| (n(0), n(0)));
                e.1 = e.1.add(&density);
                let e = ev.entry(h).or_insert_with(|| (n(0), n(0)));
                e.1 = e.1.sub(&density);
            }
        }
    }
    ev.retain(|_, e| e.0 != n(0) || e.1 != n(0)); // two descriptions of the same flat density
    let mut it = ev.into_iter().peekable();
    let (mut k, mut derivative, mut density) = (n(0), n(0), n(0));
    let mut out = Areas::new();
    while let Some((x, (at, change))) = it.next() {
        derivative = derivative.add(&at);
        density = density.add(&change);
        let Some((end,_))=it.peek() else {break;};
        let width = end.sub(&x);
        let p = Poly {
            a: density.mul(&width.mul(&width)).div(&n(2)),
            b: derivative.mul(&width),
            c: k,
        };
        out.piece(&p, &width, steps);
        k = p.eval(&n(1));
        derivative = derivative.add(&density.mul(&width));
    }
    debug_assert!(k == n(0) && derivative == n(0) && density == n(0));
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MixedForecast {
    pub status: &'static str,
    pub centroids_cf: Option<[Exact; 3]>,
    pub signed_area_cf: Option<Exact>,
    pub abs_area_bounds_cf: Option<[Exact; 2]>,
    pub area_constant_cf: Option<Exact>,
    /// [coefficient, radicand]. Exact area = constant + sum(coefficient*sqrt(radicand)).
    pub area_terms_cf: Option<Vec<[Exact; 2]>>,
    pub irrational_crossings: Option<usize>,
    pub curvature_cap_cf: Option<Exact>,
    pub affine_bounds_cf: Option<[Exact; 2]>,
    pub lower_endpoint_bounds_cf: Option<[Exact; 2]>,
    pub upper_endpoint_bounds_cf: Option<[Exact; 2]>,
    pub sharp_endpoints_attained: Option<[bool; 2]>,
}
impl MixedForecast {
    fn hold(status: &'static str) -> Self {
        Self {
            status,
            centroids_cf: None,
            signed_area_cf: None,
            abs_area_bounds_cf: None,
            area_constant_cf: None,
            area_terms_cf: None,
            irrational_crossings: None,
            curvature_cap_cf: None,
            affine_bounds_cf: None,
            lower_endpoint_bounds_cf: None,
            upper_endpoint_bounds_cf: None,
            sharp_endpoints_attained: None,
        }
    }
}
/// Errors are independent-coordinate closed bounds for report minus latent
/// acquisition; support is for the latent THIRD operator on the same trace.
pub fn issue_mixed_peano(
    clk: &ApertureClock,
    ws: Option<&[MixedWindow; 3]>,
    cap: Option<f64>,
    reports: Option<[f64; 2]>,
    errors: Option<[[f64; 2]; 2]>,
    steps: u8,
) -> Result<MixedForecast, String> {
    if let Some(s) = clk.metadata_hold()? {
        return Ok(MixedForecast::hold(s));
    }
    let Some(ws)=ws else {return Ok(MixedForecast::hold("missing_operators"));};
    if let Some(s) = mixed_hold(clk, ws)? {
        return Ok(MixedForecast::hold(s));
    }
    if steps > 32 {
        return Err("refinement_steps must be in 0..32".into());
    }
    let (Some(cap),Some(err))=(cap,errors) else {return Ok(MixedForecast::hold("missing_hard_bounds"));};
    if !cap.is_finite()
        || cap < 0.
        || err
            .iter()
            .any(|e| !e[0].is_finite() || !e[1].is_finite() || e[0] > e[1])
    {
        return Err(
            "finite nonnegative curvature cap and finite ordered signed errors required".into(),
        );
    }
    let Some(y)=reports else {return Ok(MixedForecast::hold("missing_readings"));};
    if y.iter().any(|v| !v.is_finite()) {
        return Err("finite visible reports required".into());
    }
    let [(m0, c0), (m1, c1), (m2, c2)] = [&ws[0], &ws[1], &ws[2]].map(MixedWindow::mass_center);
    let a = c2.sub(&c1).div(&c1.sub(&c0));
    let b = n(1).add(&a);
    let area = integrate(
        &[&ws[0], &ws[1], &ws[2]],
        &[&m0, &m1, &m2],
        [a.clone(), n(0).sub(&b), n(1)],
        steps,
    );
    let (e, y, m) = (err.map(|p| p.map(r)), y.map(r), r(cap));
    let base = |p, q| b.mul(&y[1].sub(p)).sub(&a.mul(&y[0].sub(q)));
    let lo = base(&e[1][1], &e[0][0]);
    let hi = base(&e[1][0], &e[0][1]);
    let (rl, rh) = (m.mul(&area.lower), m.mul(&area.upper));
    let status = if rl == rh {
        "issued_exact"
    } else {
        "issued_certified_outer"
    };
    Ok(MixedForecast {
        status,
        centroids_cf: Some([&c0, &c1, &c2].map(cf)),
        signed_area_cf: Some(cf(&area.signed)),
        abs_area_bounds_cf: Some([&area.lower, &area.upper].map(cf)),
        area_constant_cf: Some(cf(&area.constant)),
        area_terms_cf: Some(
            area.terms
                .iter()
                .map(|(rad, coef)| [cf(coef), cf(rad)])
                .collect(),
        ),
        irrational_crossings: Some(area.irrational_crossings),
        curvature_cap_cf: Some(cf(&m)),
        affine_bounds_cf: Some([&lo, &hi].map(cf)),
        lower_endpoint_bounds_cf: Some([cf(&lo.sub(&rh)), cf(&lo.sub(&rl))]),
        upper_endpoint_bounds_cf: Some([cf(&hi.add(&rl)), cf(&hi.add(&rh))]),
        sharp_endpoints_attained: Some([cap == 0. || area.attainable; 2]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn frac(a: i64, b: i64) -> Rat {
        n(a).div(&n(b))
    }
    fn exact(a: i64, b: i64) -> Exact {
        cf(&frac(a, b))
    }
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
    fn mixed() -> [MixedWindow; 3] {
        [
            w(vec![point(-1., 1.), boxcar(0., 1., 16.)]),
            w(vec![point(0., 9.), point(2., 16.)]),
            w(vec![point(25. / 8., 1.)]),
        ]
    }
    fn clock() -> ApertureClock {
        ApertureClock {
            issue_at_s: 2.5,
            operators_available_at_s: Some(-10.),
            bounds_available_at_s: Some(-10.),
            received_at_s: [Some(2.25); 2],
            qualified_clock: true,
            ordered_ties: true,
            operators_qualified: true,
            independent_bounds_qualified: true,
        }
    }
    fn run(ws: &[MixedWindow; 3], steps: u8) -> Areas {
        let [(m0, c0), (m1, c1), (m2, c2)] = [&ws[0], &ws[1], &ws[2]].map(MixedWindow::mass_center);
        let a = c2.sub(&c1).div(&c1.sub(&c0));
        integrate(
            &[&ws[0], &ws[1], &ws[2]],
            &[&m0, &m1, &m2],
            [a.clone(), n(-1).sub(&a), n(1)],
            steps,
        )
    }
    #[test]
    fn hidden_pair_of_irrational_roots_exact_and_certified() {
        let ws = mixed();
        // On [0,1], both endpoint values = 1/8, interior minimum = -1/8.
        // The total is 491/384 + sqrt(2)/12 = 491/384 + (1/6)*sqrt(1/2).
        let mut prior = None;
        for steps in [0, 1, 4, 8, 12, 24] {
            let g = run(&ws, steps);
            assert_eq!(g.signed, frac(491, 384));
            assert_eq!(g.constant, frac(491, 384));
            assert_eq!(g.terms.len(), 1);
            assert_eq!(g.terms.get(&frac(1, 2)), Some(&frac(1, 6)));
            assert_eq!(g.irrational_crossings, 2);
            assert!(!g.attainable);
            let l = g.lower.sub(&g.constant);
            let h = g.upper.sub(&g.constant);
            assert!(h > n(0));
            assert!(l.sign() != Ordering::Greater || l.mul(&l) < frac(1, 72));
            assert!(h.mul(&h) > frac(1, 72));
            assert!(g.lower < g.upper);
            if let Some((lo, hi)) = prior {
                assert!(lo <= g.lower && g.upper <= hi);
                assert!(g.upper.sub(&g.lower) < hi.sub(&lo));
            }
            prior = Some((g.lower, g.upper));
        }
        let f = issue_mixed_peano(
            &clock(),
            Some(&ws),
            Some(1.),
            Some([0.; 2]),
            Some([[0.; 2]; 2]),
            12,
        )
        .unwrap();
        assert_eq!(f.status, "issued_certified_outer");
        assert_eq!(f.sharp_endpoints_attained, Some([false; 2]));
        let z = issue_mixed_peano(
            &clock(),
            Some(&ws),
            Some(0.),
            Some([0.; 2]),
            Some([[0.; 2]; 2]),
            12,
        )
        .unwrap();
        assert_eq!(z.status, "issued_exact");
        assert_eq!(z.sharp_endpoints_attained, Some([true; 2]));
        assert_eq!(z.lower_endpoint_bounds_cf, Some([exact(0, 1), exact(0, 1)]));
    }
    #[test]
    fn a_continuous_curvature_witness_beats_signed_area_on_original_mixtures() {
        // f'' increases/decreases linearly between +/-1. Evaluate f and its
        // antiderivative at the physical points and box limits, without K.
        fn power(x: &Rat, k: usize) -> Rat {
            (0..k).fold(n(1), |v, _| v.mul(x))
        }
        fn trace(t: Rat, primitive: bool) -> Rat {
            let (base_power, k, d) = if primitive { (3, 4, 24) } else { (2, 3, 6) };
            let mut y = power(&t, base_power).div(&n(if primitive { 6 } else { 2 }));
            for (knot, slope) in [(n(0), -8), (frac(1, 4), 8), (frac(3, 4), 8), (n(1), -8)] {
                if t > knot {
                    y = y.add(&n(slope).mul(&power(&t.sub(&knot), k)).div(&n(d)));
                }
            }
            y
        }
        let f0 = trace(n(-1), false)
            .add(&n(16).mul(&trace(n(1), true).sub(&trace(n(0), true))))
            .div(&n(17));
        let f1 = n(9)
            .mul(&trace(n(0), false))
            .add(&n(16).mul(&trace(n(2), false)))
            .div(&n(25));
        let f2 = trace(frac(25, 8), false);
        let target = f2.sub(&frac(25, 8).mul(&f1)).add(&frac(17, 8).mul(&f0));
        let g = run(&mixed(), 12);
        assert_eq!(target, frac(533, 384));
        assert!(g.signed < target && target < g.lower);
    }
    #[test]
    fn rational_quadratic_roots_touch_plateau_and_negative_curvature_orientation() {
        let mut g = Areas::new();
        g.piece(
            &Poly {
                a: n(1),
                b: n(-1),
                c: frac(3, 16),
            },
            &n(1),
            0,
        );
        assert_eq!(g.signed, frac(1, 48));
        assert_eq!(g.lower, frac(1, 16));
        assert_eq!(g.lower, g.upper);
        assert!(!g.attainable);
        assert!(g.terms.is_empty());
        let mut touching = Areas::new();
        touching.piece(
            &Poly {
                a: n(1),
                b: n(-1),
                c: frac(1, 4),
            },
            &n(1),
            0,
        );
        assert_eq!(touching.lower, frac(1, 12));
        assert!(touching.attainable);
        let mut negative = Areas::new();
        negative.piece(
            &Poly {
                a: n(-1),
                b: n(1),
                c: frac(-1, 8),
            },
            &n(1),
            10,
        );
        assert_eq!(negative.terms.get(&frac(1, 2)), Some(&frac(1, 6)));
        assert_eq!(negative.signed, frac(1, 24));
        assert_eq!(negative.constant, frac(-1, 24));
        let ws = [
            w(vec![point(-2., 1.), point(0., 1.)]),
            w(vec![point(-3., 1.), point(-1., 1.), point(1., 4.)]),
            w(vec![point(2., 1.)]),
        ];
        let z = run(&ws, 12);
        assert_eq!(z.lower, frac(3, 2));
        assert_eq!(z.signed, frac(1, 2));
        assert!(z.attainable);
    }
    #[test]
    fn equal_mixture_under_reweight_split_and_time_origin_translation() {
        let base = mixed();
        let mut equivalent = mixed();
        equivalent[0] = w(vec![
            boxcar(0.5, 1., 16.),
            point(-1., 1.),
            boxcar(0., 0.5, 16.),
            point(-1., 1.),
        ]);
        equivalent[1] = w(vec![point(2., 8.), point(0., 4.5)]);
        let a = run(&base, 10);
        let b = run(&equivalent, 10);
        assert_eq!(a.signed, b.signed);
        assert_eq!(a.constant, b.constant);
        assert_eq!(a.terms, b.terms);
        assert_eq!((a.lower, a.upper), (b.lower, b.upper));
        let moved = equivalent.map(|w| MixedWindow {
            parts: w
                .parts
                .into_iter()
                .map(|p| match p {
                    MixedPart::Point { at_s, weight } => point(at_s + 1_000_000., weight),
                    MixedPart::Boxcar {
                        start_s,
                        end_s,
                        weight,
                    } => boxcar(start_s + 1_000_000., end_s + 1_000_000., weight),
                })
                .collect(),
        });
        let t = run(&moved, 10);
        assert_eq!(b.constant, t.constant);
        assert_eq!(b.terms, t.terms);
    }
    #[test]
    fn overlapping_point_kernel_parity_and_signed_errors_on_future_mixture() {
        let ws = [
            w(vec![point(-0.5, 1.), point(0.5, 1.)]),
            w(vec![point(-1., 1.), point(1.5, 4.)]),
            w(vec![point(3., 1.)]),
        ];
        let a = run(&ws, 0);
        assert_eq!(a.lower, frac(17, 8));
        assert_eq!(a.upper, frac(17, 8));
        assert_eq!(a.signed, frac(7, 4));
        assert!(!a.attainable);
        let ws = [
            w(vec![point(0., 1.)]),
            w(vec![boxcar(1., 3., 1.)]),
            w(vec![point(5., 1.), boxcar(5., 7., 1.)]),
        ];
        let mut c = clock();
        c.issue_at_s = 4.;
        c.received_at_s = [Some(3.5); 2];
        let f = issue_mixed_peano(
            &c,
            Some(&ws),
            Some(1.),
            Some([-2., 2.]),
            Some([[-1., 1.], [0.25, 0.5]]),
            0,
        )
        .unwrap();
        assert_eq!(f.status, "issued_exact");
        assert_eq!(f.abs_area_bounds_cf, Some([exact(75, 8), exact(75, 8)]));
        assert_eq!(f.affine_bounds_cf, Some([exact(47, 8), exact(161, 16)]));
        assert_eq!(
            f.lower_endpoint_bounds_cf,
            Some([exact(-7, 2), exact(-7, 2)])
        );
        assert_eq!(
            f.upper_endpoint_bounds_cf,
            Some([exact(311, 16), exact(311, 16)])
        );
        assert_eq!(f.sharp_endpoints_attained, Some([true; 2]));
    }
    #[test]
    fn errors_are_rejected_and_time_gate_precedes_numeric_payloads() {
        let mut ws = mixed();
        let mut c = clock();
        c.received_at_s[0] = Some(0.75);
        assert_eq!(
            issue_mixed_peano(&c, Some(&ws), Some(-1.), None, None, 99)
                .unwrap()
                .status,
            "window_not_complete_at_receipt"
        );
        c = clock();
        c.received_at_s[1] = Some(2.);
        c.ordered_ties = false;
        assert_eq!(
            mixed_hold(&c, &ws).unwrap(),
            Some("window_not_complete_at_receipt")
        );
        c.ordered_ties = true;
        assert_eq!(mixed_hold(&c, &ws).unwrap(), None);
        let v = |w: &[MixedWindow; 3]| mixed_hold(&clock(), w);
        ws[2].parts.push(boxcar(2.5, 8., 1.));
        assert_eq!(v(&ws).unwrap(), Some("target_window_not_strictly_future"));
        ws = mixed();
        ws.swap(0, 1);
        assert_eq!(v(&ws).unwrap(), Some("strictly_ordered_centroids_required"));
        for bad in [
            w(vec![]),
            w(vec![point(0., 0.)]),
            w(vec![boxcar(0., 0., 1.)]),
            w(vec![point(f64::NAN, 1.)]),
            w(vec![point(0., 1.); 33]),
        ] {
            ws[0] = bad;
            assert!(v(&ws).is_err());
        }
        ws = mixed();
        let y = Some([0.; 2]);
        let e = Some([[0.; 2]; 2]);
        assert!(issue_mixed_peano(&clock(), Some(&ws), Some(1.), y, e, 33).is_err());
        assert!(issue_mixed_peano(&clock(), Some(&ws), Some(-1.), y, e, 12).is_err());
        assert!(
            issue_mixed_peano(&clock(), Some(&ws), Some(0.), y, Some([[1., -1.]; 2]), 12).is_err()
        );
        assert!(issue_mixed_peano(
            &clock(),
            Some(&ws),
            Some(1.),
            Some([f64::INFINITY; 2]),
            e,
            12
        )
        .is_err());
    }
}
