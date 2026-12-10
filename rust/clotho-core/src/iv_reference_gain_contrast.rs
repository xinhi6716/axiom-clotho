//! Exact signed contrast after transfer of a separately calibrated gain.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};

pub type Band = [f64; 2];

#[derive(Clone, Copy)]
pub struct Standard {
    pub stimulus: Band,
    pub response: Band,
}

#[derive(Debug)]
pub struct Contrast {
    pub gain_cf: [Exact; 2],
    pub corrected_cf: [Exact; 2],
    pub nominal_cf: [Exact; 2],
    pub nominal_gain_supported: bool,
    pub direction: &'static str,
    pub nominal_direction: &'static str,
}

fn band(x: Band) -> Result<[Rat; 2], &'static str> {
    if x.iter().any(|v| !v.is_finite()) || x[0] > x[1] {
        return Err("expected a finite ordered hard interval");
    }
    Ok(x.map(Rat::from_f64))
}

fn direction(x: &[Rat; 2]) -> &'static str {
    let zero = Rat::from_i64(0);
    if x[0] > zero {
        "positive"
    } else if x[1] < zero {
        "negative"
    } else if x[0] == zero && x[1] == zero {
        "exact_zero"
    } else {
        "not_certified"
    }
}

/// Exact image of the declared simultaneous closed boxes. 'None' means
/// the stated standards and common gain prior have no common witness.
/// No statistical independence or physical transfer is inferred.
pub fn contrast(
    device: Band,
    reference: Band,
    gain_prior: Band,
    nominal_gain: f64,
    standards: &[Standard],
) -> Result<Option<Contrast>, &'static str> {
    if !(1..=256).contains(&standards.len()) {
        return Err("require 1 to 256 independently supplied hard gain standards");
    }
    let (d, r, mut g) = (band(device)?, band(reference)?, band(gain_prior)?);
    if !nominal_gain.is_finite() || nominal_gain <= 0.0 || gain_prior[0] <= 0.0 {
        return Err("gain prior and nominal gain must be positive");
    }
    let nominal = Rat::from_f64(nominal_gain);
    if nominal < g[0] || nominal > g[1] {
        return Err("nominal gain must belong to the registered gain prior");
    }
    // Validate every qualified standard, even once the intersection is empty.
    for s in standards {
        let (a, v) = (band(s.stimulus)?, band(s.response)?);
        if s.stimulus[0] <= 0.0 || s.response[0] < 0.0 {
            return Err("standards need positive known stimulus and nonnegative response");
        }
        g[0] = g[0].clone().max(v[0].div(&a[1]));
        g[1] = g[1].clone().min(v[1].div(&a[0]));
    }
    if g[0] > g[1] {
        return Ok(None);
    }
    let products = [
        g[0].mul(&r[0]),
        g[0].mul(&r[1]),
        g[1].mul(&r[0]),
        g[1].mul(&r[1]),
    ];
    let x = [
        d[0].sub(products.iter().max().expect("four products")),
        d[1].sub(products.iter().min().expect("four products")),
    ];
    let n = [d[0].sub(&nominal.mul(&r[1])), d[1].sub(&nominal.mul(&r[0]))];
    Ok(Some(Contrast {
        gain_cf: [cf(&g[0]), cf(&g[1])],
        corrected_cf: [cf(&x[0]), cf(&x[1])],
        nominal_cf: [cf(&n[0]), cf(&n[1])],
        nominal_gain_supported: nominal >= g[0] && nominal <= g[1],
        direction: direction(&x),
        nominal_direction: direction(&n),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cf2(a: f64, b: f64) -> [Exact; 2] {
        [a, b].map(|x| cf(&Rat::from_f64(x)))
    }
    #[test]
    fn point_gain_can_manufacture_a_direction() {
        let s = Standard {
            stimulus: [8., 8.],
            response: [7., 9.],
        };
        let got = contrast([1., 1.], [1., 1.], [0.5, 2.], 0.875, &[s])
            .unwrap()
            .unwrap();
        assert_eq!(got.gain_cf, cf2(0.875, 1.125));
        assert_eq!(got.corrected_cf, cf2(-0.125, 0.125));
        assert_eq!(got.nominal_cf, cf2(0.125, 0.125));
        assert_eq!(got.direction, "not_certified");
        assert_eq!(got.nominal_direction, "positive");
        assert!(got.nominal_gain_supported);
    }
    #[test]
    fn multiple_standards_and_signed_reference() {
        let s = Standard {
            stimulus: [2., 4.],
            response: [1., 4.],
        };
        let t = Standard {
            stimulus: [1., 2.],
            response: [1., 1.],
        };
        let got = contrast([3., 4.], [-2., 1.], [0.25, 4.], 2., &[s, t])
            .unwrap()
            .unwrap();
        assert_eq!(got.gain_cf, cf2(0.5, 1.));
        assert_eq!(got.corrected_cf, cf2(2., 6.));
        assert_eq!(got.direction, "positive");
        assert!(!got.nominal_gain_supported);
        let negative = contrast([-4., -3.], [-1., 2.], [0.25, 4.], 2., &[s, t])
            .unwrap()
            .unwrap();
        assert_eq!(negative.corrected_cf, cf2(-6., -2.));
        assert_eq!(negative.direction, "negative");
    }
    #[test]
    fn tangent_zero_and_incompatible_are_distinct() {
        let s = Standard {
            stimulus: [3., 3.],
            response: [1., 1.],
        };
        let t = Standard {
            stimulus: [1., 1.],
            response: [1., 1.],
        };
        let got = contrast([0., 0.], [0., 0.], [0.25, 4.], 1., &[s])
            .unwrap()
            .unwrap();
        assert_eq!(got.direction, "exact_zero");
        assert_eq!(got.gain_cf[0], cf(&Rat::from_i64(1).div(&Rat::from_i64(3))));
        assert!(contrast([0., 0.], [0., 0.], [0.25, 4.], 1., &[s, t])
            .unwrap()
            .is_none());
        assert!(contrast(
            [0., 0.],
            [0., 0.],
            [0.25, 4.],
            1.,
            &[
                s,
                t,
                Standard {
                    stimulus: [0., 1.],
                    response: [1., 1.]
                }
            ]
        )
        .is_err());
    }
}
