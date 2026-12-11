//! Full-roster split-conformal rank bounds for hard, partial I–V observations.
//! Unknown endpoints are infinities, never dropped measurements. Only the
//! upper rank encloses the complete-data oracle. Bounds do not require that
//! all independently extreme completions are jointly attainable.
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

/// Signed, closed observation support in amperes; a missing lower/upper
/// endpoint means minus/plus infinity. The target must actually be defined.
pub type CurrentSupport = [Option<Fraction>; 2];

/// Lower and upper bounds on a physical owner's complete latent score.
#[derive(Clone, Debug)]
pub struct OwnerBound {
    populated: bool,
    lower: Rat,
    upper: Option<Rat>,
}
#[derive(Clone, Debug)]
pub struct Radius {
    pub rank: usize,
    pub finite_upper_owners: usize,
    pub lower_diagnostic_cf: Option<Exact>,
    pub upper_cf: Option<Exact>,
}

fn abs(x: &Rat) -> Rat {
    if x < &Rat::from_i64(0) {
        Rat::from_i64(0).sub(x)
    } else {
        x.clone()
    }
}
impl Default for OwnerBound {
    fn default() -> Self {
        Self::new()
    }
}
impl OwnerBound {
    pub fn new() -> Self {
        Self {
            populated: false,
            lower: Rat::from_i64(0),
            upper: Some(Rat::from_i64(0)),
        }
    }
    /// Add one entire acquisition to this owner's maximum, against the
    /// exact binary64 center produced by the deployed estimator.
    pub fn add_curve(
        &mut self,
        center: &[f64],
        scale: &[Fraction],
        observed: &[CurrentSupport],
    ) -> Result<(), &'static str> {
        if center.is_empty()
            || center.len() > 512
            || center.len() != scale.len()
            || center.len() != observed.len()
        {
            return Err("support, centers, positive scales must cover every registered knot");
        }
        let mut next = self.clone();
        for ((&mu, &s), support) in center.iter().zip(scale).zip(observed) {
            if !mu.is_finite() {
                return Err("nonfinite frozen center");
            }
            let s = f(s)?;
            if s <= Rat::from_i64(0) {
                return Err("scale must be positive");
            }
            let mu = Rat::from_f64(mu);
            let lo = support[0].map(f).transpose()?;
            let hi = support[1].map(f).transpose()?;
            if matches!((&lo,&hi),(Some(l),Some(h)) if l>h) {
                return Err("reversed signed observation support");
            }
            let minimum = match (&lo, &hi) {
                (Some(l), _) if l > &mu => l.sub(&mu),
                (_, Some(h)) if h < &mu => mu.sub(h),
                _ => Rat::from_i64(0),
            }
            .div(&s);
            next.lower = next.lower.max(minimum);
            next.upper = match (next.upper, lo, hi) {
                (Some(old), Some(l), Some(h)) => {
                    Some(old.max(abs(&l.sub(&mu)).max(abs(&h.sub(&mu))).div(&s)))
                }
                _ => None,
            };
        }
        next.populated = true;
        *self = next;
        Ok(())
    }
    pub fn encoded(&self) -> (Exact, Option<Exact>) {
        (cf(&self.lower), self.upper.as_ref().map(cf))
    }
}
/// Select the same full-roster rank on both sides. Sorting the finite upper
/// endpoints is valid because all other endpoints are +infinity, but the
/// conformal rank must NEVER be recalculated from that shortened list.
pub fn conservative_radius(v: &[OwnerBound], alpha: Fraction) -> Result<Radius, &'static str> {
    let [a, b] = alpha;
    if !(0 < a && a < b) || v.len() > 4096 {
        return Err("require 0<alpha<1 and <=4096 registered owners");
    }
    if v.iter().any(|o| !o.populated) {
        return Err("owner without declared acquisition support");
    }
    let n = v.len() + 1;
    let k = n - ((n as i128 * a as i128) / (b as i128)) as usize;
    let mut lows = v.iter().map(|s| &s.lower).collect::<Vec<_>>();
    let mut highs = v
        .iter()
        .filter_map(|s| s.upper.as_ref())
        .collect::<Vec<_>>();
    lows.sort_unstable();
    highs.sort_unstable();
    Ok(Radius {
        rank: k,
        finite_upper_owners: highs.len(),
        lower_diagnostic_cf: lows.get(k - 1).map(|r| cf(r)),
        upper_cf: highs.get(k - 1).map(|r| cf(r)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn num(i: i64) -> Option<Fraction> {
        Some([i, 1])
    }
    #[test]
    fn partial_signed_distances_and_max_are_exact() {
        let mut a = OwnerBound::new();
        a.add_curve(
            &[-0.5, 1.0],
            &[[1, 2], [2, 1]],
            &[[num(-2), num(-1)], [None, num(-3)]],
        )
        .unwrap();
        assert_eq!(a.encoded(), (cf(&Rat::from_i64(2)), None));
        let mut b = OwnerBound::new();
        b.add_curve(
            &[-0.5, 1.0],
            &[[1, 2], [2, 1]],
            &[[num(-2), num(2)], [num(-3), num(-1)]],
        )
        .unwrap();
        assert_eq!(
            b.encoded(),
            (cf(&Rat::from_i64(1)), Some(cf(&Rat::from_i64(5))))
        );
        assert!(b
            .add_curve(&[0.0], &[[1, 1]], &[[num(1), num(-1)]])
            .is_err());
        assert_eq!(b.encoded().1, Some(cf(&Rat::from_i64(5))));
    }
    #[test]
    fn unbounded_owners_stay_in_denominator_and_cannot_shrink_upper() {
        let pool = (0..19)
            .map(|i| {
                let mut b = OwnerBound::new();
                b.add_curve(&[0.0], &[[1, 1]], &[[num(i), num(i)]]).unwrap();
                b
            })
            .collect::<Vec<_>>();
        for lost in 0..=19 {
            let mut x = pool.clone();
            for s in x.iter_mut().rev().take(lost) {
                s.add_curve(&[0.0], &[[1, 1]], &[[None, None]]).unwrap();
            }
            let z = conservative_radius(&x, [1, 10]).unwrap();
            assert_eq!((z.rank, z.finite_upper_owners), (18, 19 - lost));
            assert_eq!(z.lower_diagnostic_cf, Some(cf(&Rat::from_i64(17))));
            assert_eq!(
                z.upper_cf,
                if lost <= 1 {
                    Some(cf(&Rat::from_i64(17)))
                } else {
                    None
                }
            );
        }
        assert!(conservative_radius(&pool[..8], [1, 10])
            .unwrap()
            .lower_diagnostic_cf
            .is_none());
        assert!(conservative_radius(&[OwnerBound::new()], [1, 10]).is_err());
    }
}
