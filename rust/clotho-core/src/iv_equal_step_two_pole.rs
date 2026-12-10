//! Exact five-point compatibility with two independently fixed fixture poles.
use crate::{
    iv_discrete_peano::area, iv_forest_rational::Rat, iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

pub type Fraction = [i64; 2];

#[derive(Clone, Debug)]
pub struct Design {
    pub sample_ticks: [u32; 5],
    pub step_s: Fraction,
    /// Ratios per achieved inter-read step, not per base tick.
    pub pole_ratios: [Fraction; 2],
    pub curvature_cap: Fraction,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Audit {
    pub compatible: bool,
    pub independent_compatible: bool,
    pub weights_cf: [Exact; 5],
    pub curvature_radius_cf: Exact,
    pub independent_radius_cf: Exact,
    pub observed_contrast_cf: Exact,
    pub error_band_cf: [Exact; 2],
    pub support_cf: [Exact; 2],
    /// Algebraic conditional support only; not a recorded prospective issue.
    pub fifth_given_first_four_cf: [Exact; 2],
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

/// Simultaneous exact test of an affine nuisance, two free amplitudes at
/// independently fixed distinct rates, one C² path, and Cartesian additive
/// signed errors. Exclusion does not identify a device mechanism.
pub fn audit(
    design: &Design,
    reports: [Fraction; 5],
    signed_errors: [[Fraction; 2]; 5],
) -> Result<Audit, &'static str> {
    let zero = n(0);
    let one = n(1);
    let [r, s] = [q(design.pole_ratios[0])?, q(design.pole_ratios[1])?];
    let tick_s = q(design.step_s)?;
    let m = q(design.curvature_cap)?;
    if r <= zero || s <= zero || r >= one || s >= one || r == s {
        return Err("require two distinct fixed pole ratios in (0, 1)");
    }
    if tick_s <= zero || m < zero {
        return Err("require step > 0 and curvature cap >= 0");
    }
    let ticks = design.sample_ticks;
    let stride = ticks[1]
        .checked_sub(ticks[0])
        .filter(|s| *s > 0)
        .ok_or("require five equally spaced increasing achieved point ticks")?;
    if ticks
        .windows(2)
        .any(|w| w[1].checked_sub(w[0]) != Some(stride))
    {
        return Err("require five equally spaced increasing achieved point ticks");
    }
    let h = tick_s.mul(&n(i64::from(stride)));
    let sum = r.add(&s);
    let product = r.mul(&s);
    // Stencil polynomial (z-1)^2 (z-r)(z-s), last coefficient +1.
    let w = [
        product.clone(),
        zero.sub(&sum.add(&n(2).mul(&product))),
        one.add(&n(2).mul(&sum)).add(&product),
        zero.sub(&n(2).add(&sum)),
        one.clone(),
    ];
    let (norm, attainable) = area(
        w.iter()
            .cloned()
            .enumerate()
            .map(|(k, coefficient)| (h.mul(&n(k as i64)), coefficient))
            .collect(),
    );
    debug_assert!(!attainable);
    let radius = m.mul(&norm);
    let independent = m.mul(&h.mul(&h)).mul(&one.add(&sum).add(&product));
    let (mut prefix, mut l, mut u) = (n(0), n(0), n(0));
    for (i, coefficient) in w.iter().enumerate() {
        let (lo, hi) = (q(signed_errors[i][0])?, q(signed_errors[i][1])?);
        if lo > hi {
            return Err("reversed additive report-error interval");
        }
        let (a, b) = if coefficient < &zero {
            (hi, lo)
        } else {
            (lo, hi)
        };
        l = l.add(&coefficient.mul(&a));
        u = u.add(&coefficient.mul(&b));
        if i < 4 {
            prefix = prefix.add(&coefficient.mul(&q(reports[i])?));
        }
    }
    let observed = prefix.add(&q(reports[4])?);
    let lower = l.sub(&radius);
    let upper = u.add(&radius);
    let endpoints_attained = m == zero || attainable;
    let compatible = if endpoints_attained {
        lower <= observed && observed <= upper
    } else {
        lower < observed && observed < upper
    };
    Ok(Audit {
        compatible,
        independent_compatible: l.sub(&independent) <= observed && observed <= u.add(&independent),
        weights_cf: w.map(|v| cf(&v)),
        curvature_radius_cf: cf(&radius),
        independent_radius_cf: cf(&independent),
        observed_contrast_cf: cf(&observed),
        error_band_cf: [cf(&l), cf(&u)],
        support_cf: [cf(&lower), cf(&upper)],
        fifth_given_first_four_cf: [cf(&lower.sub(&prefix)), cf(&upper.sub(&prefix))],
        endpoints_attained,
    })
}
