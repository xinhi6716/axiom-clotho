//! Exact fifth-point forecast for an affine sequence plus one real decaying pole.
//! All four historical reports may have separate, signed hard error boxes.
use crate::iv_equal_step_one_pole::Fraction;
use crate::iv_forest_rational::Rat;
use crate::iv_short_clock_moments::Exact;
use crate::iv_square_joint_exact_triplet::cf;
use std::cmp::Ordering;

pub type Band = [Fraction; 2];
type B = [Rat; 2];
type X = [Rat; 4];
const C: [i64; 4] = [0, 1, -2, 1];
const D: [i64; 4] = [-1, 2, -1, 0];
fn n(i: i64) -> Rat {
    Rat::from_i64(i)
}
fn q(x: Fraction) -> Result<Rat, &'static str> {
    if x[1] <= 0 {
        return Err("Use [numerator, strictly positive denominator]");
    }
    Ok(n(x[0]).div(&n(x[1])))
}
fn band(x: Band) -> Result<B, &'static str> {
    let a = q(x[0])?;
    let b = q(x[1])?;
    if a > b {
        return Err("Reversed signed or rate band");
    }
    Ok([a, b])
}
fn enc(v: &B) -> [Exact; 2] {
    [cf(&v[0]), cf(&v[1])]
}
fn singleton(v: &Rat) -> B {
    [v.clone(), v.clone()]
}
fn extend(b: &mut B, v: &Rat) {
    if *v < b[0] {
        b[0] = v.clone();
    }
    if *v > b[1] {
        b[1] = v.clone();
    }
}
/// Intersect with a+b*r >= 0. All endpoints are closed.
fn clip(range: &mut B, a: &Rat, b: &Rat) -> bool {
    match b.sign() {
        Ordering::Equal => return a.sign() != Ordering::Less,
        Ordering::Greater => {
            let t = n(0).sub(a).div(b);
            if t > range[0] {
                range[0] = t;
            }
        }
        Ordering::Less => {
            let t = n(0).sub(a).div(b);
            if t < range[1] {
                range[1] = t;
            }
        }
    }
    range[0] <= range[1]
}
fn fifth(x: &X, r: &Rat) -> Rat {
    x[3].mul(&n(2))
        .sub(&x[2])
        .add(&r.mul(&x[1].sub(&x[2].mul(&n(2))).add(&x[3])))
}

#[derive(Clone)]
struct Point {
    r: Rat,
    x: X,
    y: Rat,
}
struct Stats {
    r: B,
    x: [B; 4],
    y: [Point; 2],
}
impl Stats {
    fn new(p: &Point) -> Self {
        Self {
            r: singleton(&p.r),
            x: std::array::from_fn(|i| singleton(&p.x[i])),
            y: [p.clone(), p.clone()],
        }
    }
    fn include(&mut self, p: &Point) {
        extend(&mut self.r, &p.r);
        for (i, b) in self.x.iter_mut().enumerate() {
            extend(b, &p.x[i]);
        }
        if p.y < self.y[0].y {
            self.y[0] = p.clone();
        }
        if p.y > self.y[1].y {
            self.y[1] = p.clone();
        }
    }
}
/// A common feasible prefix, rate, fifth truth, and signed fifth error attaining the bound.
#[derive(Debug, Clone)]
pub struct Witness {
    pub rate_cf: Exact,
    pub past_cf: [Exact; 4],
    pub true_cf: Exact,
    pub error_cf: Exact,
    pub reported_cf: Exact,
}
/// CFs encode arbitrary-size exact answers; bands include both endpoints.
#[derive(Debug, Clone)]
pub struct Support {
    pub rate_band_cf: [Exact; 2],
    pub past_bands_cf: [[Exact; 2]; 4],
    pub true_band_cf: [Exact; 2],
    pub reported_band_cf: [Exact; 2],
    pub independent_reported_band_cf: [Exact; 2],
    pub witnesses: [Witness; 2],
}

/// Error is report minus truth, not a truth correction. The fifth has no label.
/// Errors must admit the full simultaneous Cartesian product. None means no prefix fit.
pub fn predict(
    reports: [Fraction; 4],
    rate_band: Band,
    signed_errors: [Band; 5],
) -> Result<Option<Support>, &'static str> {
    let prior = band(rate_band)?;
    if prior[0] <= n(0) || prior[1] >= n(1) {
        return Err("Require 0 < rate_low <= rate_high < 1");
    }
    let mut bx: [B; 4] = std::array::from_fn(|_| [n(0), n(0)]);
    for i in 0..4 {
        let reading = q(reports[i])?;
        let e = band(signed_errors[i])?;
        bx[i] = [reading.sub(&e[1]), reading.sub(&e[0])];
    }
    let err4 = band(signed_errors[4])?;
    let mut stats: Option<Stats> = None;
    for j in 0..4 {
        let wc = n(C[j]);
        let wd = n(D[j]);
        let s = n(if j % 2 == 0 { -1 } else { 1 });
        for bits in 0..8 {
            let mut x: X = std::array::from_fn(|_| n(0));
            let mut nc = n(0);
            let mut nd = n(0);
            let mut k = 0;
            for i in 0..4 {
                if i == j {
                    continue;
                }
                x[i] = bx[i][(bits >> k) & 1].clone();
                nc = nc.sub(&x[i].mul(&n(C[i])));
                nd = nd.sub(&x[i].mul(&n(D[i])));
                k += 1;
            }
            // Free ordinate x_j = (nc+nd*r)/(wc+wd*r), denominator sign fixed.
            let mut range = prior.clone();
            if !clip(
                &mut range,
                &s.mul(&nc.sub(&wc.mul(&bx[j][0]))),
                &s.mul(&nd.sub(&wd.mul(&bx[j][0]))),
            ) || !clip(
                &mut range,
                &s.mul(&wc.mul(&bx[j][1]).sub(&nc)),
                &s.mul(&wd.mul(&bx[j][1]).sub(&nd)),
            ) {
                continue;
            }
            // Both x_j and the terminal functional are monotone or constant along each face.
            for r in range {
                x[j] = nc.add(&nd.mul(&r)).div(&wc.add(&wd.mul(&r)));
                let p = Point {
                    y: fifth(&x, &r),
                    r,
                    x: x.clone(),
                };
                if let Some(t) = &mut stats {
                    t.include(&p);
                } else {
                    stats = Some(Stats::new(&p));
                }
            }
        }
    }
    let Some(st) = stats else { return Ok(None); };
    let witnesses = std::array::from_fn(|h| {
        let p = &st.y[h];
        Witness {
            rate_cf: cf(&p.r),
            past_cf: std::array::from_fn(|i| cf(&p.x[i])),
            true_cf: cf(&p.y),
            error_cf: cf(&err4[h]),
            reported_cf: cf(&p.y.add(&err4[h])),
        }
    });
    // Fair relaxation keeps all exact coordinate and rate projections, plus the same
    // single rate throughout the recurrence, but forgets their coupled equality.
    let independent = std::array::from_fn(|h| {
        let x = [
            st.x[0][h].clone(),
            st.x[1][h].clone(),
            st.x[2][1 - h].clone(),
            st.x[3][h].clone(),
        ];
        let a = fifth(&x, &st.r[0]);
        let b = fifth(&x, &st.r[1]);
        (if h == 0 { a.min(b) } else { a.max(b) }).add(&err4[h])
    });
    Ok(Some(Support {
        rate_band_cf: enc(&st.r),
        past_bands_cf: std::array::from_fn(|i| enc(&st.x[i])),
        true_band_cf: [cf(&st.y[0].y), cf(&st.y[1].y)],
        reported_band_cf: std::array::from_fn(|h| cf(&st.y[h].y.add(&err4[h]))),
        independent_reported_band_cf: enc(&independent),
        witnesses,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn z(v: i64) -> Fraction {
        [v, 1]
    }
    fn b(l: i64, h: i64) -> Band {
        [z(l), z(h)]
    }
    const P: Band = [[1, 4], [3, 4]];
    fn e(a: i64, d: i64) -> Exact {
        cf(&q([a, d]).unwrap())
    }
    #[test]
    fn all_four_boxes_clip_both_support_and_fair_control() {
        let s = predict(
            [z(0); 4],
            P,
            [b(-4, -3), b(-1, 0), b(-4, -2), b(-4, 1), b(0, 0)],
        )
        .unwrap()
        .unwrap();
        assert_eq!(s.rate_band_cf, [e(1, 4), e(1, 3)]);
        assert_eq!(s.true_band_cf, [e(91, 16), e(19, 3)]);
        assert_eq!(s.reported_band_cf, s.true_band_cf);
        assert_eq!(s.independent_reported_band_cf, [e(263, 48), e(19, 3)]);
        assert_eq!(s.past_bands_cf[1], [e(5, 6), e(1, 1)]);
        assert_eq!(s.past_bands_cf[2], [e(2, 1), e(19, 9)]);
        assert_eq!(s.past_bands_cf[3], [e(15, 4), e(4, 1)]);
        assert_eq!(
            s.witnesses[0].past_cf,
            [e(3, 1), e(1, 1), e(2, 1), e(15, 4)]
        );
        assert_eq!(s.witnesses[1].past_cf, [e(3, 1), e(1, 1), e(2, 1), e(4, 1)]);
    }
    #[test]
    fn signed_fifth_and_zero_pole_amplitude() {
        let mut err = [b(-2, -2); 5];
        err[4] = b(-5, 2);
        let s = predict([z(-3), z(-2), z(-1), z(0)], P, err)
            .unwrap()
            .unwrap();
        assert_eq!(s.rate_band_cf, [e(1, 4), e(3, 4)]);
        assert_eq!(s.true_band_cf, [e(3, 1), e(3, 1)]);
        assert_eq!(s.reported_band_cf, [e(-2, 1), e(5, 1)]);
        assert_eq!(s.witnesses[0].error_cf, e(-5, 1));
    }
    #[test]
    fn singleton_negative_decay_and_contradiction() {
        let p = [[1, 2]; 2];
        let es = [b(0, 0); 5];
        let s = predict([z(-8), z(-4), z(-2), z(-1)], p, es)
            .unwrap()
            .unwrap();
        assert_eq!(s.reported_band_cf, [e(-1, 2), e(-1, 2)]);
        assert!(predict([z(-8), z(-4), z(-2), z(0)], p, es)
            .unwrap()
            .is_none());
        assert!(predict([z(0); 4], [z(0), [1, 2]], es).is_err());
        assert!(predict([z(0); 4], [[1, 2], z(1)], es).is_err());
        let mut bad = es;
        bad[0] = b(1, 0);
        assert!(predict([z(0); 4], P, bad).is_err());
        let mut bad = es;
        bad[4][0] = [0, -1];
        assert!(predict([z(0); 4], P, bad).is_err());
    }
    #[test]
    fn exact_widening_beyond_i64() {
        let es = [b(i64::MIN, i64::MIN); 5];
        let t = predict([z(i64::MAX); 4], P, es).unwrap().unwrap();
        assert_eq!(t.true_band_cf[0], cf(&n(i64::MAX).sub(&n(i64::MIN))));
        assert_eq!(t.reported_band_cf, [e(i64::MAX, 1), e(i64::MAX, 1)]);
    }
    #[test]
    fn reduces_to_existing_single_box_forecast_without_changing_the_sealed_workflow() {
        let (mut issued, mut empty) = (0, 0);
        for y0 in -1..=1 {
            for y1 in -1..=1 {
                for y2 in -1..=1 {
                    for y3 in [-3, -1, 0, 1, 3] {
                        for e3 in [b(0, 0), b(-1, 1)] {
                            let y = [z(y0), z(y1), z(y2), z(y3)];
                            let e4 = b(-1, 2);
                            let single =
                                crate::iv_sealed_affine_fifth::predict(y, P, e3, e4).unwrap();
                            let joint = predict(y, P, [b(0, 0), b(0, 0), b(0, 0), e3, e4]).unwrap();
                            match (single, joint) {
                                (Some(a), Some(b)) => {
                                    assert_eq!(a.reported_cf(), b.reported_band_cf);
                                    assert_eq!(a.fourth_cf(), b.past_bands_cf[3]);
                                    assert_eq!(a.rate_cf(), b.rate_band_cf);
                                    issued += 1;
                                }
                                (None, None) => empty += 1,
                                _ => panic!("Disagreed for {:?}, {:?}", y, e3),
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(issued + empty, 270);
        assert!(issued > 20 && empty > 20);
    }
}
