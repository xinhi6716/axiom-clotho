//! An exact common-line falsifier on registered matched history differences.
//! There is no waveform interpolant: the line is the nuisance null being tested.
pub mod transfer;
pub mod curved;

use crate::{
    iv_affine_gain_target::{Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::cmp::Ordering;

pub struct Reading {
    pub report: Fraction,
    /// Signed report minus (terminal + shared additive waveform).
    pub signed_error: Band,
}

pub struct TightTriple {
    pub indices: [usize; 3],
    pub middle_side: &'static str,
}
pub struct ResultAudit {
    pub feasible: bool,
    pub differences_cf: Vec<[Exact; 2]>,
    pub affine_extra_cf: Exact,
    pub constant_extra_cf: Exact,
    pub adjacent_extra_cf: Exact,
    pub tight_triple: Option<TightTriple>,
    pub offset_cf: Exact,
    pub slope_cf: Exact,
    pub line_cf: Vec<Exact>,
}

fn frac([n, d]: Fraction) -> Result<Rat, &'static str> {
    if d <= 0 {
        return Err("expected a positive fractional denominator");
    }
    Ok(Rat::from_i64(n).div(&Rat::from_i64(d)))
}
fn corrected(r: &Reading) -> Result<[Rat; 2], &'static str> {
    let y = frac(r.report)?;
    let lo = frac(r.signed_error[0])?;
    let hi = frac(r.signed_error[1])?;
    if lo > hi {
        return Err("reversed signed hard error endpoints");
    }
    Ok([y.sub(&hi), y.sub(&lo)])
}
fn mid(a: &Rat, b: &Rat) -> Rat {
    a.add(b).div(&Rat::from_i64(2))
}

/// The caller independently qualifies matching and receipt of both attained
/// histories; boxes are joint outer bounds, not independent random noise.
/// Sharp in their declared Cartesian relaxation. The result is not intrinsic
/// state attribution and is not a prediction at an unobserved delay.
pub fn audit(delays: &[i64], pairs: &[[Reading; 2]]) -> Result<ResultAudit, &'static str> {
    if !(3..=5).contains(&delays.len())
        || pairs.len() != delays.len()
        || delays[0] < 0
        || delays.windows(2).any(|w| w[0] >= w[1])
    {
        return Err("expected 3 to 5 increasing, nonnegative matched delays");
    }
    let t: Vec<_> = delays.iter().copied().map(Rat::from_i64).collect();
    let band: Vec<_> = pairs
        .iter()
        .map(|[h1, h2]| {
            let x = corrected(h1)?;
            let y = corrected(h2)?;
            Ok::<_, &'static str>([y[0].sub(&x[1]), y[1].sub(&x[0])])
        })
        .collect::<Result<_, _>>()?;
    let zero = Rat::from_i64(0);
    let two = Rat::from_i64(2);
    let n = t.len();
    // Three strips meet iff the middle band meets the interpolated interval
    // of the outside two. Expanding all three by s closes either gap by 2s.
    // By planar Helly this condition for all triples suffices for the full line.
    let mut best = zero.clone();
    let mut adjacent = zero.clone();
    let mut tight = None;
    for i in 0..n - 2 {
        for j in i + 1..n - 1 {
            for k in j + 1..n {
                let dt = t[k].sub(&t[i]);
                let left = t[k].sub(&t[j]);
                let right = t[j].sub(&t[i]);
                let bridge = |side: usize| {
                    band[i][side]
                        .mul(&left)
                        .add(&band[k][side].mul(&right))
                        .div(&dt)
                };
                let above = band[j][0].sub(&bridge(1));
                let below = bridge(0).sub(&band[j][1]);
                for (gap, side) in [(above, "above"), (below, "below")] {
                    let extra = gap.div(&two);
                    if k == i + 2 {
                        adjacent = adjacent.max(extra.clone());
                    }
                    if extra > best {
                        best = extra;
                        tight = Some(TightTriple {
                            indices: [i, j, k],
                            middle_side: side,
                        });
                    }
                }
            }
        }
    }
    let max_low = band.iter().map(|b| &b[0]).max().unwrap();
    let min_high = band.iter().map(|b| &b[1]).min().unwrap();
    let constant = zero.clone().max(max_low.sub(min_high).div(&two));
    // Independent constructive upper bound on minimax slack: in each pair,
    // eliminating intercept bounds the common slope on the expanded boxes.
    let expanded: Vec<_> = band
        .iter()
        .map(|b| [b[0].sub(&best), b[1].add(&best)])
        .collect();
    let mut slopes = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n - 1 {
        for j in i + 1..n {
            let dt = t[j].sub(&t[i]);
            slopes.push([
                expanded[j][0].sub(&expanded[i][1]).div(&dt),
                expanded[j][1].sub(&expanded[i][0]).div(&dt),
            ]);
        }
    }
    let lo = slopes.iter().map(|v| &v[0]).max().unwrap();
    let hi = slopes.iter().map(|v| &v[1]).min().unwrap();
    if lo > hi {
        return Err("internal slope witness failure");
    }
    let slope = mid(lo, hi);
    let intercepts: Vec<_> = expanded
        .iter()
        .zip(&t)
        .map(|(b, x)| {
            let z = slope.mul(x);
            [b[0].sub(&z), b[1].sub(&z)]
        })
        .collect();
    let lo = intercepts.iter().map(|v| &v[0]).max().unwrap();
    let hi = intercepts.iter().map(|v| &v[1]).min().unwrap();
    if lo > hi {
        return Err("internal offset witness failure");
    }
    let offset = mid(lo, hi);
    let line_cf = t.iter().map(|x| cf(&offset.add(&slope.mul(x)))).collect();
    Ok(ResultAudit {
        feasible: best.sign() == Ordering::Equal,
        differences_cf: band.iter().map(|b| [cf(&b[0]), cf(&b[1])]).collect(),
        affine_extra_cf: cf(&best),
        constant_extra_cf: cf(&constant),
        adjacent_extra_cf: cf(&adjacent),
        tight_triple: tight,
        offset_cf: cf(&offset),
        slope_cf: cf(&slope),
        line_cf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rational(x: [i64; 2]) -> Exact {
        cf(&frac(x).unwrap())
    }
    fn read(y: i64, lo: i64, hi: i64) -> Reading {
        Reading {
            report: [y, 6],
            signed_error: [[lo, 6], [hi, 6]],
        }
    }
    #[test]
    fn independent_slope_elimination_oracle_on_irrregular_signed_packets() {
        // Eliminate intercept from EVERY pair, then compare every lower slope
        // with every upper slope, including disjoint pairs. This does not use
        // a triple, a projected grid, floating arithmetic or Helly.
        let mut seed = 41u64;
        let mut draw = |k: i64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) % (k as u64)) as i64
        };
        let mut positives = 0;
        for ncase in 0..512 {
            let n = 3 + ncase % 3;
            let mut t = Vec::new();
            let mut pairs = Vec::new();
            let mut b = Vec::new();
            let mut at = 0;
            for _ in 0..n {
                at += draw(7) + 1;
                t.push(at);
                let f = draw(601) - 300;
                let x = draw(25) - 12;
                let y = draw(25) - 12;
                let xl = draw(9) - 4;
                let xh = xl + draw(6);
                let yl = draw(9) - 4;
                let yh = yl + draw(6);
                pairs.push([read(f + x, xl, xh), read(f + y, yl, yh)]);
                b.push([y - x - yh + xl, y - x - yl + xh]);
            }
            let mut bounds = vec![];
            for i in 0..n {
                for j in i + 1..n {
                    bounds.push((b[j][0] - b[i][1], b[j][1] - b[i][0], t[j] - t[i]));
                }
            }
            let (mut top, mut bottom) = (0, 1);
            for &(l, _, w) in &bounds {
                for &(_, u, v) in &bounds {
                    let num = l * v - u * w;
                    let den = 12 * (w + v); // 6 converts raw units; 2 expands both boxes.
                    if num * bottom > top * den {
                        top = num;
                        bottom = den;
                    }
                }
            }
            let z = audit(&t, &pairs).unwrap();
            assert_eq!(z.affine_extra_cf, rational([top, bottom]));
            assert_eq!(z.feasible, top == 0);
            positives += usize::from(top > 0);
            for (got, want) in z.differences_cf.iter().zip(&b) {
                assert_eq!(*got, [rational([want[0], 6]), rational([want[1], 6])]);
            }
        }
        assert!(positives > 0 && positives < 512);
    }
    #[test]
    fn unbounded_integer_arithmetic_and_degenerate_input() {
        let row = || {
            [
                Reading {
                    report: [i64::MIN, 1],
                    signed_error: [[i64::MIN, 1], [i64::MIN, 1]],
                },
                Reading {
                    report: [i64::MAX, 1],
                    signed_error: [[i64::MAX, 1], [i64::MAX, 1]],
                },
            ]
        };
        let t = [0, 1, i64::MAX];
        let z = audit(&t, &[row(), row(), row()]).unwrap();
        assert_eq!(z.affine_extra_cf, rational([0, 1]));
        assert_eq!(z.constant_extra_cf, rational([0, 1]));
        assert!(audit(&[1, 1, 2], &[row(), row(), row()]).is_err());
        let mut p = [row(), row(), row()];
        p[2][0].signed_error = [[1, 1], [-1, 1]];
        assert!(audit(&t, &p).is_err());
    }
}
