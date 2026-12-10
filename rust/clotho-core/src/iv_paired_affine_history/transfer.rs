//! Extrapolate only the declared affine *difference* to an attained H1
//! reference at the future H2 delay. The shared fixture remains unrestricted.
use super::{corrected, frac, mid, Reading};
use crate::{
    iv_affine_gain_target::Band, iv_forest_rational::Rat, iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

type Bounds = [Rat; 2];
pub struct PrefixWitness {
    pub h1_corrected_cf: Exact,
    pub h2_corrected_cf: Exact,
    pub h1_error_cf: Exact,
    pub h2_error_cf: Exact,
}
pub struct Witness {
    pub offset_cf: Exact,
    pub slope_cf: Exact,
    pub prefix: Vec<PrefixWitness>,
    pub target_h1_error_cf: Exact,
    pub target_h1_corrected_cf: Exact,
    pub differential_cf: Exact,
    pub target_h2_error_cf: Exact,
    pub target_report_cf: Exact,
}
pub struct Forecast {
    pub differential_cf: [Exact; 2],
    pub target_report_cf: [Exact; 2],
    pub latest_pair_target_report_cf: [Exact; 2],
    pub witnesses: [Witness; 2],
}
pub enum Outcome {
    IncompatiblePrefix,
    Predicted(Box<Forecast>),
}

fn enc(x: &Bounds) -> [Exact; 2] {
    [cf(&x[0]), cf(&x[1])]
}

/// The matched prefix must be complete, with 2–5 ordered delays and a further
/// target delay. For fixed differential z at the target, each prefix box
/// gives a scalar closed interval of slopes. Such intervals intersect iff
/// all pairs intersect. Sharp in the declared Cartesian signed-error model.
pub fn forecast(
    delays: &[i64],
    pairs: &[[Reading; 2]],
    target_delay: i64,
    earlier_target: &Reading,
    target_error: Band,
) -> Result<Outcome, &'static str> {
    if !(2..=5).contains(&delays.len())
        || pairs.len() != delays.len()
        || delays[0] < 0
        || delays.windows(2).any(|t| t[0] >= t[1])
        || target_delay <= *delays.last().unwrap()
    {
        return Err("need 2–5 ordered nonnegative prefix delays and a strictly later target");
    }
    let t: Vec<_> = delays.iter().copied().map(Rat::from_i64).collect();
    let ts = Rat::from_i64(target_delay);
    let h1t = corrected(earlier_target)?;
    let e2 = [frac(target_error[0])?, frac(target_error[1])?];
    if e2[0] > e2[1] {
        return Err("reversed target signed-error band");
    }
    let mut bands = Vec::new();
    let mut channels = Vec::new();
    for [r1, r2] in pairs {
        let x = corrected(r1)?;
        let y = corrected(r2)?;
        bands.push([y[0].sub(&x[1]), y[1].sub(&x[0])]);
        channels.push((x, y, frac(r1.report)?, frac(r2.report)?));
    }
    let pair_band = |i: usize, j: usize| {
        let dt = t[j].sub(&t[i]);
        let left = ts.sub(&t[j]); // positive multiplier on the subtracted observation
        let right = ts.sub(&t[i]);
        [0, 1].map(|s| {
            bands[j][s]
                .mul(&right)
                .sub(&bands[i][1 - s].mul(&left))
                .div(&dt)
        })
    };
    let n = t.len();
    let latest = pair_band(n - 2, n - 1);
    let mut z = latest.clone();
    for j in 1..n {
        for i in 0..j {
            let p = pair_band(i, j);
            z[0] = z[0].clone().max(p[0].clone());
            z[1] = z[1].clone().min(p[1].clone());
            if z[0] > z[1] {
                return Ok(Outcome::IncompatiblePrefix);
            }
        }
    }
    let reports = |x: &Bounds| [0, 1].map(|s| h1t[s].add(&x[s]).add(&e2[s]));
    let yr = reports(&z);
    let witness = |k: usize| -> Result<Witness, &'static str> {
        let mut lows = Vec::new();
        let mut highs = Vec::new();
        for (i, b) in bands.iter().enumerate() {
            let h = ts.sub(&t[i]);
            lows.push(z[k].sub(&b[1]).div(&h));
            highs.push(z[k].sub(&b[0]).div(&h));
        }
        let lo = lows.iter().max().unwrap();
        let hi = highs.iter().min().unwrap();
        if lo > hi {
            return Err("empty endpoint slope witness");
        }
        let slope = mid(lo, hi);
        let offset = z[k].sub(&slope.mul(&ts));
        let mut prefix = Vec::new();
        for (i, (x, y, y1, y2)) in channels.iter().enumerate() {
            let zi = offset.add(&slope.mul(&t[i]));
            let x1 = x[0].clone().max(y[0].sub(&zi));
            let x2 = x1.add(&zi);
            if x1 > x[1] || x2 < y[0] || x2 > y[1] {
                return Err("invalid endpoint history witness");
            }
            prefix.push(PrefixWitness {
                h1_corrected_cf: cf(&x1),
                h2_corrected_cf: cf(&x2),
                h1_error_cf: cf(&y1.sub(&x1)),
                h2_error_cf: cf(&y2.sub(&x2)),
            });
        }
        Ok(Witness {
            offset_cf: cf(&offset),
            slope_cf: cf(&slope),
            prefix,
            target_h1_error_cf: cf(&frac(earlier_target.report)?.sub(&h1t[k])),
            target_h1_corrected_cf: cf(&h1t[k]),
            differential_cf: cf(&z[k]),
            target_h2_error_cf: cf(&e2[k]),
            target_report_cf: cf(&yr[k]),
        })
    };
    Ok(Outcome::Predicted(Box::new(Forecast {
        differential_cf: enc(&z),
        target_report_cf: enc(&yr),
        latest_pair_target_report_cf: enc(&reports(&latest)),
        witnesses: [witness(0)?, witness(1)?],
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn read(y: i64, e: [i64; 2]) -> Reading {
        Reading {
            report: [y, 3],
            signed_error: e.map(|x| [x, 3]),
        }
    }
    #[test]
    fn compare_all_attained_strip_intersections_and_their_extrema() {
        // Independent finite-vertex oracle: the 2D strip polygon in (a,b)
        // is compact for >=2 distinct times. Every boundary extremum is
        // attained at a vertex formed by two nonparallel boundary lines.
        let mut seed = 7000411u64;
        let mut k = |n: i64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 32) % (n as u64)) as i64
        };
        let mut rejected = 0;
        for case in 0..216 {
            let n = 2 + case % 4;
            let mut t = Vec::new();
            let mut input = Vec::new();
            let mut boxes = Vec::new();
            let mut now = k(3);
            let m = k(9) - 4;
            let c = k(11) - 5;
            for j in 0..n {
                now += 1 + k(4);
                t.push(now);
                let a = k(71) - 35;
                let z = c + m * now + if case % 3 == 0 && j == n / 2 { 12 } else { 0 };
                let d1 = k(7) - 3;
                let d2 = k(7) - 3;
                let e1 = [d1 - k(4), d1 + k(4)];
                let e2 = [d2 - k(4), d2 + k(4)];
                let b = a + z + d2 - d1;
                input.push([read(a, e1), read(b, e2)]);
                boxes.push([b - e2[1] - a + e1[0], b - e2[0] - a + e1[1]]);
            }
            let target = now + 1 + k(5);
            let mut supported = Vec::new();
            for j in 1..n {
                for i in 0..j {
                    for u in boxes[i] {
                        for v in boxes[j] {
                            let dt = t[j] - t[i];
                            let dz = v - u;
                            if t.iter().zip(&boxes).all(|(&x, b)| {
                                let y = u * dt + dz * (x - t[i]);
                                b[0] * dt <= y && y <= b[1] * dt
                            }) {
                                supported
                                    .push(frac([u * dt + dz * (target - t[i]), 3 * dt]).unwrap());
                            }
                        }
                    }
                }
            }
            match forecast(&t, &input, target, &read(7, [-1, 2]), [[-2, 3], [3, 3]]).unwrap() {
                Outcome::Predicted(p) => {
                    let lo = supported.iter().min().unwrap();
                    let hi = supported.iter().max().unwrap();
                    assert_eq!(p.differential_cf, [cf(lo), cf(hi)]);
                    assert_eq!(
                        p.target_report_cf,
                        [
                            cf(&lo.add(&Rat::from_i64(1))),
                            cf(&hi.add(&frac([11, 3]).unwrap()))
                        ]
                    );
                }
                Outcome::IncompatiblePrefix => {
                    assert!(supported.is_empty());
                    rejected += 1;
                }
            }
        }
        assert!(rejected > 0 && rejected < 216);
    }
}
