//! Four exact point reports, arbitrary registered integer gaps, one *known*
//! decaying fixture pole and one shared C² remainder. This is a retrospective
//! compatibility audit, not a rate estimate or a held-device prediction.
use crate::{
    iv_discrete_peano::area, iv_forest_rational::Rat, iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

/// Reduced form is unnecessary; the denominator must be strictly positive.
pub type Fraction = [i64; 2];
#[derive(Clone, Debug)]
pub struct Design {
    pub sample_ticks: [u32; 4],
    pub step_s: Fraction,
    /// Ratio across ONE registered base step, fixed outside these reports.
    pub pole_ratio: Fraction,
    pub curvature_cap: Fraction,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Audit {
    pub compatible: bool,
    pub independent_compatible: bool,
    pub weights_cf: [Exact; 4],
    /// Seconds after the first achieved point.
    pub hinge_root_s_cf: Exact,
    pub curvature_radius_cf: Exact,
    pub independent_radius_cf: Exact,
    pub observed_contrast_cf: Exact,
    /// Projection of the ADDITIVE signed Cartesian report-minus-signal errors.
    pub error_band_cf: [Exact; 2],
    /// Observed contrast less the allowed signed errors, closed interval.
    pub corrected_contrast_cf: [Exact; 2],
    /// Support for raw normalized contrast, including signed report errors.
    pub support_cf: [Exact; 2],
    /// Fourth raw report range computed using only the three earlier reports.
    pub fourth_given_first_three_cf: [Exact; 2],
    pub endpoints_attained: bool,
}

fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn q([a, b]: Fraction) -> Result<Rat, &'static str> {
    if b <= 0 {
        return Err("positive rational denominator required");
    }
    Ok(n(a).div(&n(b)))
}
fn pow(r: &Rat, mut k: u32) -> Rat {
    let mut p = n(1);
    let mut base = r.clone();
    while k > 0 {
        if k & 1 == 1 {
            p = p.mul(&base);
        }
        k >>= 1;
        if k != 0 {
            base = base.mul(&base);
        }
    }
    p
}

/// Conditional on one undisturbed trace, attained point times, a previously
/// fixed pole ratio, a hard curvature bound, and simultaneous Cartesian signed
/// error limits. The nuisance level, slope and exponential amplitude are free.
/// Equal spacing is allowed as a control; missing ticks are never imputed.
pub fn audit(
    d: &Design,
    reports: [Fraction; 4],
    signed_errors: [[Fraction; 2]; 4],
) -> Result<Audit, &'static str> {
    let z = n(0);
    let h = q(d.step_s)?;
    let r = q(d.pole_ratio)?;
    let m = q(d.curvature_cap)?;
    if h <= z || r <= z || r >= n(1) || m < z {
        return Err("require step > 0, 0 < pole ratio < 1 and curvature cap >= 0");
    }
    if d.sample_ticks.windows(2).any(|w| w[1] <= w[0]) {
        return Err("four distinct strictly increasing achieved sample ticks required");
    }
    let k = d.sample_ticks.map(|v| v - d.sample_ticks[0]);
    // An explicit exponent budget prevents unbounded exact-power/CF work.
    // Apply to reduced ratio (so input representation cannot change support).
    if k[3] > 64 {
        return Err("supported tick span is at most 64");
    }
    let [mut a, mut b] = d.pole_ratio.map(|v| v as u64);
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    let den = d.pole_ratio[1] as u64 / a;
    if k[3] * (64 - den.leading_zeros()) > 256 {
        return Err("supported reduced denominator bit length times tick span is at most 256");
    }
    let p = k.map(|v| pow(&r, v));
    let t = k.map(|v| h.mul(&n(i64::from(v))));
    let det = |a: usize, b: usize, c: usize| {
        n(i64::from(k[b] - k[a]))
            .mul(&p[c].sub(&p[a]))
            .sub(&n(i64::from(k[c] - k[a])).mul(&p[b].sub(&p[a])))
    };
    let scale = det(0, 1, 2);
    // Every three-point determinant is positive by strict convexity of r^k.
    let w = [
        z.sub(&det(1, 2, 3)).div(&scale),
        det(0, 2, 3).div(&scale),
        z.sub(&det(0, 1, 3)).div(&scale),
        n(1),
    ];
    // All four weights take effect simultaneously, including near-cancellation.
    let (mut prefix, mut el, mut eu) = (n(0), n(0), n(0));
    for i in 0..4 {
        let [lo, hi] = [q(signed_errors[i][0])?, q(signed_errors[i][1])?];
        if lo > hi {
            return Err("reversed additive report-error interval");
        }
        if i < 3 {
            prefix = prefix.add(&w[i].mul(&q(reports[i])?));
        }
        let (l, u) = if w[i] < z { (hi, lo) } else { (lo, hi) };
        el = el.add(&w[i].mul(&l));
        eu = eu.add(&w[i].mul(&u));
    }
    let dt01 = t[1].sub(&t[0]);
    let dt23 = t[3].sub(&t[2]);
    // K(t1)=-u, K(t2)=v. The strictly interior change of sign prevents a
    // continuous second derivative from attaining the nonzero extreme.
    let u = z.sub(&w[0]).mul(&dt01);
    let v = dt23.clone();
    let root = t[1].add(&u.mul(&t[2].sub(&t[1])).div(&u.add(&v)));
    let (abs_area, attainable) = area(t.iter().cloned().zip(w.iter().cloned()).collect());
    debug_assert!(!attainable);
    let radius = m.mul(&abs_area);
    // Same reads, errors and nuisance coefficients; relax only the C² path.
    // w = dt23 D123 - u D012, D = successive secant-slope difference.
    let independent = m
        .mul(&dt23.mul(&t[3].sub(&t[1])).add(&u.mul(&t[2].sub(&t[0]))))
        .div(&n(2));
    let lower = el.sub(&radius);
    let upper = eu.add(&radius);
    let fourth = [cf(&lower.sub(&prefix)), cf(&upper.sub(&prefix))];
    let s = prefix.add(&q(reports[3])?); // Only the retrospective comparison consumes the fourth value.
    let closed = m == z || attainable;
    let compatible = if closed {
        lower <= s && s <= upper
    } else {
        lower < s && s < upper
    };
    let independent_compatible = el.sub(&independent) <= s && s <= eu.add(&independent);
    Ok(Audit {
        compatible,
        independent_compatible,
        weights_cf: w.map(|v| cf(&v)),
        hinge_root_s_cf: cf(&root),
        curvature_radius_cf: cf(&radius),
        independent_radius_cf: cf(&independent),
        observed_contrast_cf: cf(&s),
        error_band_cf: [cf(&el), cf(&eu)],
        corrected_contrast_cf: [cf(&s.sub(&eu)), cf(&s.sub(&el))],
        support_cf: [cf(&lower), cf(&upper)],
        fourth_given_first_three_cf: fourth,
        endpoints_attained: closed,
    })
}
