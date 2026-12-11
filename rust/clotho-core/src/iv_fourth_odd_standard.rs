//! Prospective four-standard design for the cubic departure from a quadratic
//! interpolant. No reference or device response is used to choose the read.
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn absolute(x: &Rat) -> Rat {
    if *x < n(0) {
        n(0).sub(x)
    } else {
        x.clone()
    }
}
fn nonnegative(x: Fraction) -> Result<Rat, &'static str> {
    let r = f(x)?;
    if r < n(0) {
        Err("negative absolute radius or magnitude")
    } else {
        Ok(r)
    }
}

pub struct OddDesign {
    /// Order for weights, reads and witness values: -1, 0, +1, candidate.
    pub weights: [Exact; 4],
    pub radius: Exact,
    pub blind_coefficient: Exact,
    pub blind_operating_effect: Exact,
    /// All four reports common to a flat quadratic and the witness cubic.
    pub common_reports: [Exact; 4],
    /// Witness cubic coefficients in ascending degree. The other world is zero.
    pub cubic: [Exact; 4],
    pub guaranteed_separation: bool,
    /// Used only to rank exact radii; the CF encoding is not order-preserving.
    radius_key: Rat,
}

pub fn optima(rows: &[OddDesign]) -> Vec<usize> {
    let best = rows.iter().map(|r| &r.radius_key).min();
    rows.iter()
        .enumerate()
        .filter(|(_, r)| Some(&r.radius_key) == best)
        .map(|(i, _)| i)
        .collect()
}

/// Degree at most three in a dimensionless, frozen x. Read errors are an
/// externally certified Cartesian product [-e_i,e_i]. Each weight is the
/// leading coefficient of the corresponding Lagrange basis polynomial.
/// If true response has leading coefficient d, its odd residual relative to
/// the quadratic passing through *its own noiseless* endpoint/center values
/// is d (x^3-x). This is not a bound on the total raw response difference.
pub fn design(
    t: Fraction,
    radii: [Fraction; 4],
    operating: Fraction,
    magnitude: Fraction,
) -> Result<OddDesign, &'static str> {
    let t = f(t)?;
    let s = f(operating)?;
    if t <= n(-1) || t >= n(1) || t == n(0) {
        return Err("fourth normalized level must lie strictly inside (-1,1), distinct from zero");
    }
    if s < n(-1) || s > n(1) {
        return Err("operating level outside registered span");
    }
    let target = nonnegative(magnitude)?;
    let [a, b, c, d] = radii;
    let e = [
        nonnegative(a)?,
        nonnegative(b)?,
        nonnegative(c)?,
        nonnegative(d)?,
    ];
    let x = [n(-1), n(0), n(1), t];
    let w: [Rat; 4] = std::array::from_fn(|i| {
        let denom = (0..4)
            .filter(|&j| j != i)
            .fold(n(1), |p, j| p.mul(&x[i].sub(&x[j])));
        n(1).div(&denom)
    });
    let radius = (0..4).fold(n(0), |z, i| z.add(&absolute(&w[i]).mul(&e[i])));
    let blind = radius.mul(&n(2));
    let reports: [Rat; 4] = std::array::from_fn(|i| {
        if w[i] < n(0) {
            n(0).sub(&e[i])
        } else {
            e[i].clone()
        }
    });
    // A flat quadratic and the cubic taking 2*reports at all four nodes
    // are observationally identical: their signed errors are opposite and
    // both meet the closed hard bounds. Interpolating its three anchor values
    // in ascending powers gives this witness (b+d = endpoint secant).
    let constant = reports[1].mul(&n(2));
    let cubic = [
        constant.clone(),
        reports[2].sub(&reports[0]).sub(&blind),
        reports[0].add(&reports[2]).sub(&constant),
        blind.clone(),
    ];
    let op_factor = absolute(&s.mul(&s).mul(&s).sub(&s));
    Ok(OddDesign {
        weights: std::array::from_fn(|i| cf(&w[i])),
        radius: cf(&radius),
        blind_coefficient: cf(&blind),
        blind_operating_effect: cf(&blind.mul(&op_factor)),
        common_reports: std::array::from_fn(|i| cf(&reports[i])),
        cubic: std::array::from_fn(|i| cf(&cubic[i])),
        guaranteed_separation: target > blind,
        radius_key: radius,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_witness_and_strict_detection() {
        let r = design([1, 2], [[1, 1]; 4], [1, 2], [12, 1]).unwrap();
        // w=(-1/3,2,1,-8/3): sum |w|=6; detectable only strictly above 12.
        assert_eq!(
            r.weights,
            [[-1, 3], [2, 1], [1, 1], [-8, 3]].map(|z| cf(&f(z).unwrap()))
        );
        assert_eq!(r.radius, cf(&n(6)));
        assert_eq!(r.cubic, [2, -10, -2, 12].map(|k| cf(&n(k))));
        assert!(!r.guaranteed_separation);
        assert_eq!(r.blind_operating_effect, cf(&f([9, 2]).unwrap()));
    }
    #[test]
    fn unequal_anchor_errors_break_symmetry_and_near_zero_is_ill_conditioned() {
        let rows: Vec<_> = [[1, 2], [-1, 2], [1, 1_000_000]]
            .iter()
            .map(|&t| design(t, [[3, 1], [1, 1], [1, 1], [1, 1]], [1, 2], [20, 1]).unwrap())
            .collect();
        assert_eq!(optima(&rows), vec![0]);
        assert!(rows[0].guaranteed_separation);
        assert!(!rows[2].guaranteed_separation);
        assert_eq!(rows[0].radius, cf(&f([20, 3]).unwrap()));
    }
    #[test]
    fn no_noise_is_not_unbounded_and_invalid_rationals_fail() {
        let a = design([1, 3], [[0, 1]; 4], [-1, 1], [1, 5]).unwrap();
        assert!(a.guaranteed_separation);
        assert_eq!(a.blind_operating_effect, cf(&n(0)));
        for t in [[-1, 1], [1, 1], [0, 3], [1, 0]] {
            assert!(design(t, [[0, 1]; 4], [0, 1], [1, 1]).is_err());
        }
        assert!(design([1, 3], [[-1, 1]; 4], [0, 1], [1, 1]).is_err());
    }
}
