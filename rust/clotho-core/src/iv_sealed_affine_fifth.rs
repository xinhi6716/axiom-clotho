//! A sharp fifth *reported* point for an affine signal plus one unknown pole.
//! Three exact prefix readings, a fourth signed hard error, and an independent
//! fifth signed error. Clock/identity qualification belongs to the caller.
use crate::iv_equal_step_one_pole::Fraction;
use crate::iv_forest_rational::Rat;
use crate::iv_short_clock_moments::Exact;
use crate::iv_square_joint_exact_triplet::cf;
use std::cmp::Ordering;

pub type HardBand = [Fraction; 2];
fn f(q: Fraction) -> Result<Rat, &'static str> {
    if q[1] <= 0 {
        return Err("Use [numerator, strictly positive denominator]");
    }
    Ok(Rat::from_i64(q[0]).div(&Rat::from_i64(q[1])))
}
fn band(x: HardBand) -> Result<[Rat; 2], &'static str> {
    let a = f(x[0])?;
    let b = f(x[1])?;
    if a > b {
        return Err("Reversed hard band");
    }
    Ok([a, b])
}
fn encoded(v: &[Rat; 2]) -> [Exact; 2] {
    [cf(&v[0]), cf(&v[1])]
}

/// All ranges are sharp and closed under the explicitly registered model.
#[derive(Clone, Debug)]
pub struct Support {
    rate: [Rat; 2],
    fourth: [Rat; 2],
    reported: [Rat; 2],
    pub affine_only: bool,
}
impl Support {
    pub fn rate_cf(&self) -> [Exact; 2] {
        encoded(&self.rate)
    }
    pub fn fourth_cf(&self) -> [Exact; 2] {
        encoded(&self.fourth)
    }
    pub fn reported_cf(&self) -> [Exact; 2] {
        encoded(&self.reported)
    }
    /// Relation of the entire independently known closed *reported* band, not
    /// a second estimate of the prebound analog error.
    pub fn relation(&self, observed: HardBand) -> Result<&'static str, &'static str> {
        let [lo, hi] = band(observed)?;
        let [a, b] = &self.reported;
        Ok(if hi < *a || lo > *b {
            "outside"
        } else if lo >= *a && hi <= *b {
            "contained"
        } else {
            "partial_overlap"
        })
    }
}

/// `None`: the prefix itself refutes this family; issue no fifth prediction.
/// No ratio is fitted to the fifth label. See docs/IV_SEALED_AFFINE_FIFTH.md.
pub fn predict(
    readings: [Fraction; 4],
    rate_band: HardBand,
    fourth_error: HardBand,
    fifth_error: HardBand,
) -> Result<Option<Support>, &'static str> {
    let [y0, y1, y2, raw3] = readings;
    let (y0, y1, y2, raw3) = (f(y0)?, f(y1)?, f(y2)?, f(raw3)?);
    let rate = band(rate_band)?;
    if rate[0].sign() != Ordering::Greater || rate[1] >= Rat::from_i64(1) {
        return Err("Pole band must be contained strictly between zero and one");
    }
    let err3 = band(fourth_error)?;
    let err4 = band(fifth_error)?;
    let two = Rat::from_i64(2);
    let a = y2.sub(&two.mul(&y1)).add(&y0);
    let d = two.mul(&y2).sub(&y1);
    let rlo = d.add(&a.mul(&rate[0]));
    let rhi = d.add(&a.mul(&rate[1]));
    let lo = raw3.sub(&err3[1]).max(rlo.clone().min(rhi.clone()));
    let hi = raw3.sub(&err3[0]).min(rlo.max(rhi));
    if lo > hi {
        return Ok(None);
    }
    let flat = a.sign() == Ordering::Equal;
    let map = |x: &Rat| {
        let linear = two.mul(x).sub(&y2);
        if flat {
            linear
        } else {
            let b = x.sub(&d);
            linear.add(&b.mul(&b).div(&a))
        }
    };
    let reported = [map(&lo).add(&err4[0]), map(&hi).add(&err4[1])];
    let rates = if flat {
        rate
    } else {
        let a0 = lo.sub(&d).div(&a);
        let a1 = hi.sub(&d).div(&a);
        [a0.clone().min(a1.clone()), a0.max(a1)]
    };
    Ok(Some(Support {
        rate: rates,
        fourth: [lo, hi],
        reported,
        affine_only: flat,
    }))
}
