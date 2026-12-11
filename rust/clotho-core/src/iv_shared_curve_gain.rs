//! Owner-calibrated distance to a one-factor family of complete registered curves.
//!
//! At a declared knot j the pre-sweep forecast is b[j] + s*a[j], with ONE
//! independently bounded gain s per entire owner curve. A radius r allows
//! symmetric additive error of at most r at every knot. Rows never get
//! independent fitted gains. We use rationals even for strip intersections.
//! No interpolation, inferred mechanism, or physical calibration is implicit.
pub use crate::iv_affine_gain_target::{Band, Fraction};
use crate::{
    iv_forest_rational::Rat, iv_joint_forecast_calibration::decode_cf,
    iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};
use std::cmp::Ordering;

pub const MAX_KNOTS: usize = 64;
pub const MAX_OWNERS: usize = 256;
type E = &'static str;

fn z() -> Rat {
    Rat::from_i64(0)
}
fn frac([n, d]: Fraction) -> Result<Rat, E> {
    if d <= 0 {
        return Err("nonpositive exact denominator");
    }
    Ok(Rat::from_i64(n).div(&Rat::from_i64(d)))
}
fn abs(a: &Rat) -> Rat {
    if a < &z() {
        z().sub(a)
    } else {
        a.clone()
    }
}
fn ordered(a: Rat, b: Rat) -> [Rat; 2] {
    if a <= b {
        [a, b]
    } else {
        [b, a]
    }
}

/// Strictly positive finite closed gain support, including a singleton.
pub fn validate_gain(gain: Band) -> Result<(), E> {
    let (l, h) = (frac(gain[0])?, frac(gain[1])?);
    if l <= z() || l > h {
        Err("invalid positive common gain range")
    } else {
        Ok(())
    }
}

/// A pre-sweep owner-specific standards result may narrow, never enlarge,
/// the globally registered gain support. Do not clip an inconsistent report.
pub fn local_gain(prior: Band, local: Option<Band>) -> Result<Band, E> {
    validate_gain(prior)?;
    if let Some(band) = local {
        validate_gain(band)?;
        if frac(band[0])? < frac(prior[0])? || frac(band[1])? > frac(prior[1])? {
            return Err("owner gain is not a subset of the registered prior");
        }
        Ok(band)
    } else {
        Ok(prior)
    }
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Radius(Rat);
impl Radius {
    pub fn exact(&self) -> Exact {
        cf(&self.0)
    }
    pub fn restore(exact: &Exact) -> Result<Self, E> {
        if exact.0 {
            return Err("negative calibration radius");
        }
        Ok(Self(decode_cf(&exact.1)?))
    }
}

/// Finite split rank. Rank > n is retained: do not clip it or invent a bound.
pub fn rank(n: usize, [p, d]: [u64; 2]) -> Result<usize, E> {
    if n == 0 || n > MAX_OWNERS || p == 0 || p >= d {
        return Err("invalid coverage or owner count");
    }
    Ok((((n as u128 + 1) * u128::from(p) + u128::from(d) - 1) / u128::from(d)) as usize)
}
/// Exactly one score per predeclared distinct calibration owner, never one per knot.
pub fn calibrate(mut scores: Vec<Radius>, coverage: [u64; 2]) -> Result<Option<Radius>, E> {
    let k = rank(scores.len(), coverage)?;
    if k > scores.len() {
        return Ok(None);
    }
    scores.sort_unstable();
    Ok(Some(scores.swap_remove(k - 1)))
}

pub struct Curve {
    gain: [Rat; 2],
    // (pre-sweep base, signed coefficient, coefficient absolute value)
    rows: Vec<(Rat, Rat, Rat)>,
}
pub struct Required {
    pub joint: Radius,
    /// Control only: independently choose a gain at every knot.
    pub separate: Radius,
    /// The entire closed set of optimizers of the joint loss.
    pub optimal_gain_cf: [Exact; 2],
}
impl Curve {
    pub fn new(gain: Band, base: &[Fraction], reference: &[Fraction]) -> Result<Self, E> {
        validate_gain(gain)?;
        if !(1..=MAX_KNOTS).contains(&base.len()) || base.len() != reference.len() {
            return Err("incomplete or unbounded curve");
        }
        let rows = base
            .iter()
            .zip(reference)
            .map(|(&b, &a)| {
                let a = frac(a)?;
                let m = abs(&a);
                Ok((frac(b)?, a, m))
            })
            .collect::<Result<_, E>>()?;
        Ok(Self {
            gain: [frac(gain[0])?, frac(gain[1])?],
            rows,
        })
    }
    fn offsets(&self, obs: &[Fraction]) -> Result<Vec<Rat>, E> {
        if obs.len() != self.rows.len() {
            return Err("observations do not cover every registered knot");
        }
        self.rows
            .iter()
            .zip(obs)
            .map(|((b, _, _), &y)| Ok(frac(y)?.sub(b)))
            .collect()
    }
    // At a given r, intersect every strip in the original shared parameter.
    fn window(&self, d: &[Rat], r: &Rat) -> Option<[Rat; 2]> {
        let [mut l, mut h] = self.gain.clone();
        for ((_, a, _), t) in self.rows.iter().zip(d) {
            if a.sign() == Ordering::Equal {
                if abs(t) > *r {
                    return None;
                }
            } else {
                let [x, y] = ordered(t.sub(r).div(a), t.add(r).div(a));
                l = l.max(x);
                h = h.min(y);
                if l > h {
                    return None;
                }
            }
        }
        Some([l, h])
    }
    /// Half-line interval Helly characterization. For t=y-b, two nonzero strips
    /// can intersect iff |t_i*a_j - t_j*a_i| <= r*(|a_i|+|a_j|).
    /// The physical gain interval supplies two more limits for each strip;
    /// a zero slope supplies its own irreducible absolute error.
    pub fn required(&self, obs: &[Fraction]) -> Result<Required, E> {
        let d = self.offsets(obs)?;
        let mut separate = z();
        for ((_, a, _), t) in self.rows.iter().zip(&d) {
            let [lo, hi] = ordered(a.mul(&self.gain[0]), a.mul(&self.gain[1]));
            separate = separate.max(lo.sub(t)).max(t.sub(&hi));
        }
        let mut joint = separate.clone();
        for (i, (_, a, ma)) in self.rows.iter().enumerate() {
            if ma.sign() == Ordering::Equal {
                continue;
            }
            for (j, (_, b, mb)) in self.rows[..i].iter().enumerate() {
                if mb.sign() == Ordering::Equal {
                    continue;
                }
                let e = abs(&d[i].mul(b).sub(&d[j].mul(a))).div(&ma.add(mb));
                joint = joint.max(e);
            }
        }
        let w = self
            .window(&d, &joint)
            .ok_or("internal inconsistency: unattained closed minimum")?;
        Ok(Required {
            joint: Radius(joint),
            separate: Radius(separate),
            optimal_gain_cf: [cf(&w[0]), cf(&w[1])],
        })
    }
    pub fn witness(&self, obs: &[Fraction], r: &Radius) -> Result<Option<[Exact; 2]>, E> {
        Ok(self
            .window(&self.offsets(obs)?, &r.0)
            .map(|w| [cf(&w[0]), cf(&w[1])]))
    }
    /// Sharp single-coordinate projections; their Cartesian product is NOT the issued set.
    pub fn projections(&self, r: &Radius) -> Vec<[Exact; 2]> {
        self.rows
            .iter()
            .map(|(b, a, _)| {
                let [lo, hi] = ordered(b.add(&a.mul(&self.gain[0])), b.add(&a.mul(&self.gain[1])));
                [cf(&lo.sub(&r.0)), cf(&hi.add(&r.0))]
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn f(x: i64) -> Fraction {
        [x, 1]
    }
    fn ex(n: i64, d: i64) -> Exact {
        cf(&frac([n, d]).unwrap())
    }
    fn r(n: i64, d: i64) -> Radius {
        Radius(frac([n, d]).unwrap())
    }
    #[test]
    fn independent_per_knot_success_has_no_common_gain() {
        let c = Curve::new([f(1), f(3)], &[f(0); 4], &[f(1); 4]).unwrap();
        let ys = [f(1), f(3), f(1), f(3)];
        let s = c.required(&ys).unwrap();
        assert_eq!((s.joint, s.separate), (r(1, 1), r(0, 1)));
        assert_eq!(s.optimal_gain_cf, [ex(2, 1), ex(2, 1)]);
        assert!(c.witness(&ys, &r(99, 100)).unwrap().is_none());
        assert_eq!(
            c.witness(&ys, &r(3, 2)).unwrap().unwrap(),
            [ex(3, 2), ex(5, 2)]
        );
        assert_eq!(c.projections(&r(0, 1))[2], [ex(1, 1), ex(3, 1)]);
    }
    #[test]
    fn signed_slopes_non_dyadic_and_zero_constant() {
        let c = Curve::new([f(1), f(5)], &[f(1), f(3), f(8)], &[f(2), f(-1), f(0)]).unwrap();
        let s = c.required(&[f(4), f(-1), f(8)]).unwrap();
        // |3-2s|=|-4+s|, s=7/3, r=5/3.
        assert_eq!(s.joint, r(5, 3));
        assert_eq!(s.optimal_gain_cf, [ex(7, 3), ex(7, 3)]);
        let t = c.required(&[f(4), f(-1), f(5)]).unwrap();
        assert_eq!((t.joint, t.separate), (r(3, 1), r(3, 1)));
        assert_eq!(t.optimal_gain_cf, [ex(1, 1), ex(3, 1)]);
    }
    #[test]
    fn fixed_gain_plateau_clamp_and_exact_finite_rank() {
        let c = Curve::new([f(2), f(2)], &[f(0), f(2)], &[f(-1), f(1)]).unwrap();
        let s = c.required(&[f(-2), [9, 2]]).unwrap();
        assert_eq!((s.joint, s.separate), (r(1, 2), r(1, 2)));
        assert_eq!(s.optimal_gain_cf, [ex(2, 1), ex(2, 1)]);
        let c = Curve::new([f(1), f(2)], &[f(4); 2], &[f(0); 2]).unwrap();
        assert_eq!(
            c.required(&[f(7), f(6)]).unwrap().optimal_gain_cf,
            [ex(1, 1), ex(2, 1)]
        );
        let scores = vec![r(9, 1), r(4, 3), r(0, 1)];
        assert_eq!(calibrate(scores.clone(), [1, 2]).unwrap(), Some(r(4, 3)));
        assert_eq!(calibrate(scores, [9, 10]).unwrap(), None);
        assert_eq!(rank(256, [u64::MAX - 1, u64::MAX]).unwrap(), 257);
    }
    #[test]
    fn one_ulp_below_binary64_resolution_is_not_silently_tied() {
        let den = 1i64 << 62;
        let c = Curve::new([f(1), f(2)], &[f(0); 2], &[f(1); 2]).unwrap();
        // Rounded binary64 would identify these two reported exact labels.
        let y = [f(1), [den + 1, den]];
        let s = c.required(&y).unwrap();
        let exact = Rat::from_i64(1).div(&Rat::from_i64(den).mul(&Rat::from_i64(2)));
        assert_eq!(s.joint, Radius(exact.clone()));
        assert_eq!(Radius::restore(&s.joint.exact()).unwrap(), s.joint);
        assert_eq!(s.separate, r(0, 1));
        assert!(c.witness(&y, &r(0, 1)).unwrap().is_none());
        let point = cf(&Rat::from_i64(1).add(&exact));
        assert_eq!(s.optimal_gain_cf, [point.clone(), point]);
    }
    #[test]
    fn rejects_incomplete_inputs_bad_radii_and_negative_gain() {
        assert!(Curve::new([f(-1), f(2)], &[f(0)], &[f(1)]).is_err());
        assert!(Curve::new([f(1), f(2)], &[[1, 0]], &[f(1)]).is_err());
        let c = Curve::new([f(1), f(2)], &[f(0)], &[f(1)]).unwrap();
        assert!(c.required(&[]).is_err());
        assert!(c.required(&[[1, -1]]).is_err());
        assert!(Radius::restore(&(true, vec!["0".into()])).is_err());
        assert!(Radius::restore(&(false, vec!["1".into(), "1".into()])).is_err());
    }
}
