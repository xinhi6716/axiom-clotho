//! A strictly future interior reference under one level response and one drifting zero.
//! There is no fitted global bound on the first time derivative. The certified (possibly
//! zero) bound on the second derivative is handled by the exact piecewise-linear Peano kernel.
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

type Pair = [Rat; 2];
fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn abs(x: &Rat) -> Rat {
    if *x < n(0) {
        n(0).sub(x)
    } else {
        x.clone()
    }
}
fn det(x: &Rat, y: &Rat, u: &Rat, v: &Rat) -> Rat {
    x.mul(v).sub(&y.mul(u))
}
fn enc(bounds: &Pair) -> [Exact; 2] {
    [cf(&bounds[0]), cf(&bounds[1])]
}

#[derive(Debug)]
pub struct Witness {
    pub at_anchor0: Exact,
    pub gain: Exact,
    pub initial_velocity: Exact,
    pub anchor_errors: [Exact; 3],
    pub target_error: Exact,
    /// Absolute tick bounds and constant second derivative, in chronological order.
    pub accelerations: Vec<[Exact; 3]>,
}
#[derive(Debug)]
pub struct Forecast {
    pub weights: [Exact; 3],
    pub kernel_l1: Exact,
    pub acceleration_radius: Exact,
    pub latent: [Exact; 2],
    pub raw: [Exact; 2],
    pub witnesses: [Witness; 2],
}

struct Segment {
    l: Rat,
    r: Rat,
    sign: i64,
}
/// K(s)=(T-s)+ minus the weighted historical (t_i-s)+.
fn kernel(ts: &[Rat; 4], w: &[Rat; 3], s: &Rat) -> Rat {
    let mut y = ts[3].sub(s).max(n(0));
    for i in 0..3 {
        y = y.sub(&w[i].mul(&ts[i].sub(s).max(n(0))));
    }
    y
}
fn pieces(ts: &[Rat; 4], w: &[Rat; 3]) -> (Vec<Segment>, Rat) {
    let mut out = Vec::new();
    let mut area = n(0);
    let mut push = |l: &Rat, r: &Rat, a: &Rat, b: &Rat| {
        let s = if *a > n(0) || *b > n(0) {
            1
        } else if *a < n(0) || *b < n(0) {
            -1
        } else {
            0
        };
        area = area.add(&r.sub(l).mul(&abs(a).add(&abs(b))).div(&n(2)));
        out.push(Segment {
            l: l.clone(),
            r: r.clone(),
            sign: s,
        });
    };
    for v in ts.windows(2) {
        let (l, r) = (&v[0], &v[1]);
        let a = kernel(ts, w, l);
        let b = kernel(ts, w, r);
        if (*l < *r) && ((a < n(0) && b > n(0)) || (a > n(0) && b < n(0))) {
            let mid = l.add(&r.sub(l).mul(&abs(&a)).div(&abs(&a).add(&abs(&b))));
            push(l, &mid, &a, &n(0));
            push(&mid, r, &n(0), &b);
        } else {
            push(l, r, &a, &b);
        }
    }
    (out, area)
}
/// Relative coordinates and determinant used by the forecast's endpoint witness.
struct Transfer {
    u: Rat,
    v: Rat,
    h: Rat,
    j: Rat,
    a: Rat,
    b: Rat,
    den: Rat,
    w: [Rat; 3],
}
fn transfer(x: &[Rat; 4], ts: &[Rat; 4]) -> Option<Transfer> {
    let u = x[1].sub(&x[0]);
    let v = ts[1].sub(&ts[0]);
    let h = x[2].sub(&x[0]);
    let j = ts[2].sub(&ts[0]);
    let den = det(&u, &v, &h, &j);
    if den == n(0) {
        return None;
    }
    let a = x[3].sub(&x[0]);
    let b = ts[3].sub(&ts[0]);
    let w1 = det(&a, &b, &h, &j).div(&den);
    let w2 = det(&u, &v, &a, &b).div(&den);
    Some(Transfer {
        u,
        v,
        h,
        j,
        a,
        b,
        den,
        w: [n(1).sub(&w1).sub(&w2), w1, w2],
    })
}

/// Weights against free intercept, linear gain and affine clock drift. The
/// pre-acquisition planner and post-anchor forecast use the same exact basis.
pub(crate) fn transfer_weights(x: &[Rat; 4], ts: &[Rat; 4]) -> Option<[Rat; 3]> {
    transfer(x, ts).map(|z| z.w)
}

/// Integral of |P| (sharp), signed integral of P (constant curvature only),
/// and the interval signs for the positive Peano endpoint. No time-grid approximation.
pub(crate) fn design_kernel(ts: &[Rat; 4], w: &[Rat; 3]) -> (Rat, Rat, Vec<(Rat, Rat, i64)>) {
    let (segments, l1) = pieces(ts, w);
    // Integrating each hinge from t0 gives (t_i-t0)^2 / 2.
    let sq = |i: usize| {
        let d = ts[i].sub(&ts[0]);
        d.mul(&d)
    };
    let signed = (0..3)
        .fold(sq(3), |acc, i| acc.sub(&w[i].mul(&sq(i))))
        .div(&n(2));
    (
        l1,
        signed,
        segments.into_iter().map(|s| (s.l, s.r, s.sign)).collect(),
    )
}

/// Double primitive of the specified piecewise acceleration, starting with
/// value and velocity zero at the earliest anchor.
fn displacement(segs: &[Segment], amplitude: &Rat, t: &Rat) -> Rat {
    let mut y = n(0);
    for s in segs {
        if *t <= s.l {
            break;
        }
        let r = s.r.clone().min(t.clone());
        let k = amplitude.mul(&n(s.sign));
        y = y.add(&k.mul(&r.sub(&s.l)).mul(&t.sub(&s.l.add(&r).div(&n(2)))));
    }
    y
}

/// Input units: x and reported readings in the declared signal unit, acceleration
/// in report units/tick²; ticks are exact integers. All finite report errors are
/// independent boxes. `None` means a singular three-anchor design; we never divide
/// by a nearly-zero floating point determinant or assert all singular targets are unbounded.
pub fn forecast(
    levels: [Fraction; 4],
    ticks: [i64; 4],
    reports: [Fraction; 3],
    errors: [Band; 4],
    acceleration: Fraction,
) -> Result<Option<Forecast>, &'static str> {
    let x = [f(levels[0])?, f(levels[1])?, f(levels[2])?, f(levels[3])?];
    let r = [f(reports[0])?, f(reports[1])?, f(reports[2])?];
    let e = [
        band(errors[0])?,
        band(errors[1])?,
        band(errors[2])?,
        band(errors[3])?,
    ];
    let ts = ticks.map(n);
    let k = f(acceleration)?;
    let lo = x[..3].iter().min().unwrap();
    let hi = x[..3].iter().max().unwrap();
    if k < n(0) || ticks.windows(2).any(|t| t[0] >= t[1]) {
        return Err(
            "require ordered anchor events, later target and nonnegative acceleration bound",
        );
    }
    let Transfer {
        u,
        v,
        h,
        j,
        a,
        b,
        den,
        w,
    } = match transfer(&x, &ts) {
        Some(z) => z,
        None => return Ok(None),
    };
    if *lo >= n(0) || *hi <= n(0) || x[3] <= *lo || x[3] >= *hi {
        return Err("require a signed achieved span and strictly interior target amplitude");
    }
    let (segments, l1) = pieces(&ts, &w);
    let radius = k.mul(&l1);
    let endpoint = |high: bool| {
        let side = if high { 1 } else { -1 };
        let amp = k.mul(&n(side));
        let chosen: [Rat; 3] = std::array::from_fn(|i| {
            let upper = if high { w[i] < n(0) } else { w[i] > n(0) };
            e[i][usize::from(upper)].clone()
        });
        let mut weighted = n(0);
        let ordinates: [Rat; 3] = std::array::from_fn(|i| {
            let val = r[i].sub(&chosen[i]);
            weighted = weighted.add(&w[i].mul(&val));
            val.sub(&displacement(&segments, &amp, &ts[i]))
        });
        let d1 = ordinates[1].sub(&ordinates[0]);
        let d2 = ordinates[2].sub(&ordinates[0]);
        let gain = det(&d1, &v, &d2, &j).div(&den);
        let velocity = det(&u, &d1, &h, &d2).div(&den);
        let latent = weighted.add(&n(side).mul(&radius));
        let replay = ordinates[0]
            .add(&gain.mul(&a))
            .add(&velocity.mul(&b))
            .add(&displacement(&segments, &amp, &ts[3]));
        if replay != latent {
            return Err("internal: endpoint drift witness does not attain forecast");
        }
        let target_error = &e[3][usize::from(high)];
        let raw = latent.add(target_error);
        let witness = Witness {
            at_anchor0: cf(&ordinates[0]),
            gain: cf(&gain),
            initial_velocity: cf(&velocity),
            anchor_errors: std::array::from_fn(|i| cf(&chosen[i])),
            target_error: cf(target_error),
            accelerations: segments
                .iter()
                .map(|s| [cf(&s.l), cf(&s.r), cf(&amp.mul(&n(s.sign)))])
                .collect(),
        };
        Ok((latent, raw, witness))
    };
    let (l, rl, wl) = endpoint(false)?;
    let (h, rh, wh) = endpoint(true)?;
    Ok(Some(Forecast {
        weights: std::array::from_fn(|i| cf(&w[i])),
        kernel_l1: cf(&l1),
        acceleration_radius: cf(&radius),
        latent: enc(&[l, h]),
        raw: enc(&[rl, rh]),
        witnesses: [wl, wh],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn one(x: i64) -> Fraction {
        [x, 1]
    }
    fn expect(x: i64, y: i64) -> Exact {
        cf(&f([x, y]).unwrap())
    }
    fn run(x: [i64; 4], t: [i64; 4], e: [Band; 4], k: Fraction) -> Forecast {
        forecast(x.map(one), t, [one(-1), one(1), one(-1)], e, k)
            .unwrap()
            .unwrap()
    }
    const ZERO: Band = [[0, 1], [0, 1]];
    #[test]
    fn actual_aba_future_is_not_static_interpolation() {
        let a = run(
            [-1, 1, -1, 0],
            [0, 2, 4, 6],
            [[[-1, 32], [1, 32]]; 4],
            one(0),
        );
        assert_eq!(a.weights, [expect(-3, 4), expect(1, 2), expect(5, 4)]);
        assert_eq!(a.latent, [expect(-5, 64), expect(5, 64)]);
        assert_eq!(a.raw, [expect(-7, 64), expect(7, 64)]);
        assert_eq!(a.kernel_l1, expect(7, 1));
    }
    #[test]
    fn sign_change_is_split_at_fractional_clock_tick() {
        let a = run([1, -1, -1, 0], [0, 1, 2, 3], [ZERO; 4], [3, 7]);
        assert_eq!(a.weights, [expect(1, 2), expect(-2, 1), expect(5, 2)]);
        assert_eq!(a.kernel_l1, expect(7, 6));
        assert_eq!(a.acceleration_radius, expect(1, 2));
        assert_eq!(
            a.witnesses[1].accelerations[1],
            [expect(1, 1), expect(4, 3), expect(-3, 7)]
        );
        assert_eq!(
            a.witnesses[1].accelerations[2],
            [expect(4, 3), expect(2, 1), expect(3, 7)]
        );
    }
    #[test]
    fn signed_one_sided_reports_are_subtracted_before_predicting_raw() {
        let e = [
            [[2, 1], [3, 1]],
            [[-3, 1], [-2, 1]],
            [[1, 1], [4, 1]],
            [[-1, 1], [2, 1]],
        ];
        let a = run([-1, 1, -1, 0], [0, 1, 2, 3], e, one(0));
        assert_eq!(a.latent, [expect(-5, 2), expect(5, 2)]);
        assert_eq!(a.raw, [expect(-7, 2), expect(9, 2)]);
        assert_eq!(
            a.witnesses[0].anchor_errors,
            [expect(2, 1), expect(-2, 1), expect(4, 1)]
        );
        assert_eq!(
            a.witnesses[1].anchor_errors,
            [expect(3, 1), expect(-3, 1), expect(1, 1)]
        );
    }
    #[test]
    fn irregular_achieved_times_and_levels_reproduce_law() {
        // Law 7*x - 3 + 4*t, with asymmetric input and a large last gap.
        let x = [[-3, 2], [5, 4], [-2, 3], [1, 5]];
        let r = [[-19, 2], [87, 4], [97, 3]]; // times 1,4,10: -9.5,21.75,32 1/3
        let a = forecast(x, [1, 4, 10, 21], r, [ZERO; 4], one(0))
            .unwrap()
            .unwrap();
        assert_eq!(a.latent, [expect(412, 5), expect(412, 5)]);
        assert_eq!(a.witnesses[0].initial_velocity, expect(4, 1));
        assert_eq!(a.witnesses[0].gain, expect(7, 1));
    }
    #[test]
    fn no_wrap_at_i64_clock_origin() {
        let e = [ZERO; 4];
        let x = [-1, 1, -1, 0];
        let a = run(
            x,
            [i64::MIN, i64::MIN + 2, i64::MIN + 4, i64::MIN + 6],
            e,
            one(1),
        );
        assert_eq!(a.kernel_l1, expect(7, 1));
        let a = run(x, [i64::MIN, -1, 1, i64::MAX], e, one(0));
        assert_eq!(a.acceleration_radius, expect(0, 1));
    }
    #[test]
    fn no_data_dependent_recovery_of_a_singular_design() {
        let x = [-1, 0, 1, 0].map(one);
        assert!(forecast(x, [0, 1, 2, 3], [one(0); 3], [ZERO; 4], one(0))
            .unwrap()
            .is_none());
        assert!(
            forecast([one(0); 4], [0, 1, 2, 3], [one(0); 3], [ZERO; 4], one(0))
                .unwrap()
                .is_none()
        );
        assert!(forecast(x, [0, 1, 1, 3], [one(0); 3], [ZERO; 4], one(0)).is_err());
        assert!(forecast(x, [0, 1, 2, 3], [one(0); 3], [ZERO; 4], one(-1)).is_err());
    }
}
