//! Five attained, equally spaced point reports: necessary rank-one test for
//! an independently qualified affine latent signal plus ONE exponential.
//! The signed amplitudes and the affine offset/slope are unrestricted.
//! This is a retrospective inconsistency diagnostic, not a predictor,
//! a fixture identifier, a pole counter, or a device-memory detector.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};
use std::cmp::Ordering;

/// Exact integer numerator and strictly positive denominator; reduction is optional.
pub type Fraction = [i64; 2];

#[derive(Clone, Copy, Debug)]
pub struct Qualifications {
    pub affine_latent_independently_qualified: bool,
    pub attained_point_samples_qualified: bool,
    pub common_undisturbed_path_qualified: bool,
    pub simultaneous_error_qualified: bool,
}
impl Qualifications {
    pub fn hold_reason(self) -> Option<&'static str> {
        if !self.affine_latent_independently_qualified {
            Some("hold_affine_latent_not_independently_qualified")
        } else if !self.attained_point_samples_qualified {
            Some("hold_attained_point_samples_unqualified")
        } else if !self.common_undisturbed_path_qualified {
            Some("hold_common_undisturbed_path_unqualified")
        } else if !self.simultaneous_error_qualified {
            Some("hold_simultaneous_error_unqualified")
        } else {
            None
        }
    }
}

#[derive(Debug)]
pub enum Audit {
    Hold(&'static str),
    Scored(Score),
}
#[derive(Debug)]
pub struct Score {
    pub status: &'static str,
    /// Raw signed second differences; not deconvolved latent quantities.
    pub second_differences_cf: [Exact; 3],
    pub determinant_cf: Exact,
    /// Closed range when zero or one input error has width; certified outer otherwise.
    pub determinant_support_outer_cf: [Exact; 2],
    /// Refers to the supplied simultaneous Cartesian hard box, not a distribution.
    pub determinant_support_kind: &'static str,
}

fn integer(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn rational([n, d]: Fraction) -> Result<Rat, &'static str> {
    if d <= 0 {
        Err("Exact fraction denominator must be positive")
    } else {
        Ok(integer(n).div(&integer(d)))
    }
}
fn decode5(v: [Fraction; 5]) -> Result<[Rat; 5], &'static str> {
    let [a, b, c, d, e] = v;
    Ok([
        rational(a)?,
        rational(b)?,
        rational(c)?,
        rational(d)?,
        rational(e)?,
    ])
}
fn abs(x: &Rat) -> Rat {
    if x.sign() == Ordering::Less {
        integer(0).sub(x)
    } else {
        x.clone()
    }
}
fn twice(x: &Rat) -> Rat {
    x.add(x)
}
fn d2(y: &[Rat; 5]) -> [Rat; 3] {
    std::array::from_fn(|i| y[i].sub(&twice(&y[i + 1])).add(&y[i + 2]))
}
fn det(v: &[Rat; 3]) -> Rat {
    v[0].mul(&v[2]).sub(&v[1].mul(&v[1]))
}

pub fn clock_hold(
    q: Qualifications,
    times: Option<[Fraction; 5]>,
) -> Result<Option<&'static str>, &'static str> {
    if let Some(why) = q.hold_reason() {
        return Ok(Some(why));
    }
    let Some(t)=times else { return Ok(Some("hold_missing_attained_times")); };
    let t = decode5(t)?;
    let h = t[1].sub(&t[0]);
    if h.sign() != Ordering::Greater || t.windows(2).any(|p| p[1].sub(&p[0]) != h) {
        return Ok(Some("hold_nonuniform_or_unordered_attained_times"));
    }
    Ok(None)
}

fn products(x: &[Rat; 2], y: &[Rat; 2]) -> [Rat; 2] {
    let p = [
        x[0].mul(&y[0]),
        x[0].mul(&y[1]),
        x[1].mul(&y[0]),
        x[1].mul(&y[1]),
    ];
    [
        p.iter().min().unwrap().clone(),
        p.iter().max().unwrap().clone(),
    ]
}
fn squares(x: &[Rat; 2]) -> [Rat; 2] {
    let z = integer(0);
    let (ll, hh) = (x[0].mul(&x[0]), x[1].mul(&x[1]));
    let lo = if x[0] <= z && x[1] >= z {
        z
    } else {
        ll.clone().min(hh.clone())
    };
    [lo, ll.max(hh)]
}

// Enclose D for all attainable errors simultaneously, preserving shared-point
// cancellations in the exact linear term before relaxing the quadratic term.
fn enclose(center: &[Rat; 5], widths: &[Rat; 5]) -> ([Rat; 2], &'static str) {
    let v = d2(center);
    let [a, b, c] = &v;
    let d = det(&v);
    let gradient = [
        c.clone(),
        integer(0).sub(&twice(&c.add(b))),
        c.add(&twice(&twice(b))).add(a),
        integer(0).sub(&twice(&a.add(b))),
        a.clone(),
    ];
    let mut active = widths
        .iter()
        .enumerate()
        .filter(|(_, w)| w.sign() != Ordering::Equal);
    match (active.next(), active.next()) {
        (None, _) => return ([d.clone(), d], "exact_point"),
        (Some((j, w)), None) => {
            // Moving one true reading by t perturbs all differences containing
            // it. D(t) = D(0) + g_j t + q_j t^2 on the CLOSED interval [-w,w].
            // The q_j are det(d2(e_j)) for unit vectors in the raw coordinates.
            let q = integer([0, -1, -3, -1, 0][j]);
            let g = &gradient[j];
            let eval = |t: &Rat| d.add(&g.add(&q.mul(t)).mul(t));
            let neg_w = integer(0).sub(w);
            let (a, b) = (eval(&neg_w), eval(w));
            let (mut lo, mut hi) = (a.clone().min(b.clone()), a.max(b));
            if q.sign() != Ordering::Equal {
                let t = integer(0).sub(g).div(&twice(&q));
                if neg_w <= t && t <= *w {
                    let at_vertex = eval(&t);
                    lo = lo.min(at_vertex.clone());
                    hi = hi.max(at_vertex);
                }
            }
            return ([lo, hi], "exact_one_varying_read");
        }
        _ => {}
    }
    let radii: [Rat; 3] =
        std::array::from_fn(|i| widths[i].add(&twice(&widths[i + 1])).add(&widths[i + 2]));
    let [ra, rb, rc] = &radii;
    let linear = gradient
        .iter()
        .zip(widths.iter())
        .fold(integer(0), |s, (g, w)| s.add(&abs(g).mul(w)));
    let ac = ra.mul(rc);
    let lo = d.sub(&linear).sub(&ac).sub(&rb.mul(rb));
    let hi = d.add(&linear).add(&ac);

    // Both enclosures contain all images; intersecting cannot lose coverage.
    let shifted = |v: &Rat, r: &Rat| [v.sub(r), v.add(r)];
    let product = products(&shifted(a, ra), &shifted(c, rc));
    let square = squares(&shifted(b, rb));
    (
        [
            lo.max(product[0].sub(&square[1])),
            hi.min(product[1].sub(&square[0])),
        ],
        "conservative_outer",
    )
}

/// Each signed error band bounds *report minus true raw signal*, jointly for
/// all five points. No independence, stochastic coverage, new timing, latent
/// qualification or physical interpretation is inferred from reported values.
pub fn audit_five_point_hankel(
    q: Qualifications,
    times: Option<[Fraction; 5]>,
    reports: Option<[Fraction; 5]>,
    report_minus_truth: Option<[[Fraction; 2]; 5]>,
) -> Result<Audit, &'static str> {
    if let Some(why) = clock_hold(q, times)? {
        return Ok(Audit::Hold(why));
    }
    let (Some(y),Some(errors))=(reports,report_minus_truth) else {
        return Ok(Audit::Hold("hold_missing_readings_or_error_bands"));
    };
    let y = decode5(y)?;
    let mut center = y.clone();
    let mut widths: [Rat; 5] = std::array::from_fn(|_| integer(0));
    let two = integer(2);
    for (i, [l, u]) in errors.into_iter().enumerate() {
        let (l, u) = (rational(l)?, rational(u)?);
        if l > u {
            return Err("Signed report-minus-truth band must be ascending");
        }
        center[i] = y[i].sub(&l.add(&u).div(&two));
        widths[i] = u.sub(&l).div(&two);
    }
    let d2_raw = d2(&y);
    let (bounds, determinant_support_kind) = enclose(&center, &widths);
    let status = if bounds[0].sign() == Ordering::Greater {
        "positive_rank_one_excluded"
    } else if bounds[1].sign() == Ordering::Less {
        "negative_rank_one_excluded"
    } else {
        "zero_not_excluded"
    };
    Ok(Audit::Scored(Score {
        status,
        determinant_cf: cf(&det(&d2_raw)),
        second_differences_cf: std::array::from_fn(|i| cf(&d2_raw[i])),
        determinant_support_outer_cf: [cf(&bounds[0]), cf(&bounds[1])],
        determinant_support_kind,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: [Fraction; 5] = [[0, 1], [1, 1], [2, 1], [3, 1], [4, 1]];
    const TWO: [Fraction; 5] = [[2, 1], [1, 1], [5, 8], [7, 16], [41, 128]];
    const OPP: [Fraction; 5] = [[-6, 1], [-11, 2], [-35, 8], [-107, 32], [-323, 128]];
    const NO: [[Fraction; 2]; 5] = [[[0, 1]; 2]; 5];
    fn qual() -> Qualifications {
        Qualifications {
            affine_latent_independently_qualified: true,
            attained_point_samples_qualified: true,
            common_undisturbed_path_qualified: true,
            simultaneous_error_qualified: true,
        }
    }
    fn f(n: i64, d: i64) -> Exact {
        cf(&rational([n, d]).unwrap())
    }
    fn score(y: [Fraction; 5], e: [[Fraction; 2]; 5]) -> Score {
        let Audit::Scored(s)=audit_five_point_hankel(qual(),Some(T),Some(y),Some(e)).unwrap() else {
            panic!("qualified fixture held");
        };
        s
    }
    #[test]
    fn same_sign_fifth_breaks_the_four_sample_alias() {
        // One decaying pole, rate 3/10, plus affine baseline agrees on first four.
        let mut fit = TWO;
        fit[4] = [49, 160]; // 41/128 - 9/640.
        assert_eq!(score(fit, NO).status, "zero_not_excluded");
        let actual = score(TWO, NO);
        assert_eq!(actual.status, "positive_rank_one_excluded");
        assert_eq!(actual.second_differences_cf, [f(5, 8), f(3, 16), f(9, 128)]);
        assert_eq!(actual.determinant_cf, f(9, 1024));
        assert_eq!(
            actual.determinant_support_outer_cf,
            [f(9, 1024), f(9, 1024)]
        );
    }
    #[test]
    fn sign_of_amplitude_and_affine_baseline_do_not_create_a_pole() {
        assert_eq!(score(OPP, NO).determinant_cf, f(-9, 64));
        assert_eq!(score(OPP, NO).status, "negative_rank_one_excluded");
        let shifted = std::array::from_fn(|i| {
            let [n, d] = TWO[i];
            [(11 * i as i64 - 3) * d - n, d]
        });
        assert_eq!(score(shifted, NO).determinant_cf, f(9, 1024));
        // D=0 is necessary only: these samples have a=b=0,c=1.
        let mut spurious = [[0, 1]; 5];
        spurious[4] = [1, 1];
        assert_eq!(score(spurious, NO).status, "zero_not_excluded");
        assert_eq!(score([[1, 1]; 5], NO).status, "zero_not_excluded");
    }
    #[test]
    fn rigorous_joint_radius_and_equality_are_not_confused_with_point_test() {
        let small = score(TWO, [[[-1, 1000], [1, 1000]]; 5]);
        assert_eq!(
            small.determinant_support_outer_cf,
            [f(577, 128000), f(1673, 128000)]
        );
        assert_eq!(small.status, "positive_rank_one_excluded");
        let mut last = NO;
        last[4] = [[0, 1], [9, 640]];
        let s = score(TWO, last);
        assert_eq!(s.determinant_cf, f(9, 1024));
        assert_eq!(s.determinant_support_outer_cf, [f(0, 1), f(9, 1024)]);
        assert_eq!(s.status, "zero_not_excluded");
        // Known signed bias: report and truth have different determinants.
        last[4] = [[9, 640]; 2];
        let s = score(TWO, last);
        assert_eq!(s.determinant_cf, f(9, 1024));
        assert_eq!(s.determinant_support_outer_cf, [f(0, 1), f(0, 1)]);
        assert_eq!(s.status, "zero_not_excluded");
    }
    #[test]
    fn shared_raw_measurements_can_exclude_when_marginal_differences_cannot() {
        // a=c=1, b=-2, each with uniform radius 1/2. Independent extrema
        // give [-6,0]. The raw samples enter two or three differences each.
        let s = score(
            [[0, 1], [0, 1], [1, 1], [0, 1], [0, 1]],
            [[[-1, 8], [1, 8]]; 5],
        );
        assert_eq!(s.determinant_cf, f(-3, 1));
        assert_eq!(s.determinant_support_outer_cf, [f(-5, 1), f(-5, 4)]);
        assert_eq!(s.status, "negative_rank_one_excluded");
    }
    #[test]
    fn known_one_poles_and_every_raw_error_realization_stay_inside_outer() {
        // Cartesian closed boxes, not five independent stochastic intervals.
        // Integer determinant oracle enumerates endpoints AND interior,
        // independent of the interval implementation and exact-rational type.
        let x_cases = [
            [4, -3, 2, 5, -1],
            [-4, -1, 2, 5, 8],
            [1, 1, 1, 1, 1],
            [8, 4, 2, 1, 0],
            [5, 3, -9, -2, 4],
            [7, -9, 3, -11, 13],
        ];
        let widths = [2, 1, 0, 2, 1];
        for x in x_cases {
            let ([lo, hi], kind) = enclose(&x.map(integer), &widths.map(integer));
            assert_eq!(kind, "conservative_outer");
            for j in 0..243 {
                let mut digits = j;
                let y: [i64; 5] = std::array::from_fn(|i| {
                    let d = digits % 3;
                    digits /= 3;
                    x[i] + (d - 1) * widths[i]
                });
                let [a, b, c]: [i64; 3] = std::array::from_fn(|i| y[i] + y[i + 2] - 2 * y[i + 1]);
                let oracle = integer(a * c - b * b);
                assert!(lo <= oracle && oracle <= hi);
            }
        }
        for r in [0, 1, 2, 3, 4] {
            for amp in [-3, 0, 5] {
                let y = std::array::from_fn(|i| {
                    let den = 5i64.pow(i as u32);
                    [
                        ((2 * i) as i64 - 11) * den + amp * (r as i64).pow(i as u32),
                        den,
                    ]
                });
                assert_eq!(score(y, NO).status, "zero_not_excluded");
            }
        }
    }
    #[test]
    fn single_uncertain_middle_read_exact_range_and_interior_equality() {
        let mut y = [[0, 1]; 5];
        y[2] = [2, 1];
        let mut e = NO;
        e[2] = [[-1, 1], [1, 1]];
        let s = score(y, e);
        assert_eq!(s.determinant_support_kind, "exact_one_varying_read");
        assert_eq!(s.determinant_support_outer_cf, [f(-27, 1), f(-3, 1)]);
        assert_eq!(s.status, "negative_rank_one_excluded");
        y[2] = [1, 2];
        let s = score(y, e);
        assert_eq!(s.determinant_support_outer_cf, [f(-27, 4), f(0, 1)]);
        assert_eq!(s.status, "zero_not_excluded"); // only an interior raw read gives 0.
        e[2] = [[1, 2]; 2];
        let s = score(y, e);
        assert_eq!(s.determinant_support_kind, "exact_point");
        assert_eq!(s.determinant_cf, f(-3, 4));
        assert_eq!(s.determinant_support_outer_cf, [f(0, 1), f(0, 1)]);
    }
    #[test]
    fn single_uncertain_coordinate_matches_direct_raw_grid_including_stationary_points() {
        // With integer fixed readings, integer closed error limits and one
        // varying raw coordinate, every quadratic vertex is on the 1/6 grid.
        // Sum/products below use only raw integer samples scaled by 6: no
        // derivative or interval code from the production method is reused.
        let mut seed = 113u32;
        let mut draw = |n: i64| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as i64) % n
        };
        for j in 0..5 {
            for _ in 0..100 {
                let reports: [i64; 5] = std::array::from_fn(|_| draw(23) - 11);
                let biases: [i64; 5] = std::array::from_fn(|_| draw(5) - 2);
                let low = draw(7) - 4;
                let high = low + 1 + draw(5);
                let mut e = biases.map(|z| [[z, 1]; 2]);
                e[j] = [[low, 1], [high, 1]];
                let s = score(reports.map(|v| [v, 1]), e);
                let mut lo = i64::MAX;
                let mut hi = i64::MIN;
                for k in 6 * low..=6 * high {
                    let mut y: [i64; 5] = std::array::from_fn(|i| 6 * (reports[i] - biases[i]));
                    y[j] = 6 * reports[j] - k;
                    let [a, b, c]: [i64; 3] =
                        std::array::from_fn(|i| y[i] - 2 * y[i + 1] + y[i + 2]);
                    let det36 = a * c - b * b;
                    lo = lo.min(det36);
                    hi = hi.max(det36);
                }
                assert_eq!(s.determinant_support_outer_cf, [f(lo, 36), f(hi, 36)]);
                assert_eq!(s.determinant_support_kind, "exact_one_varying_read");
            }
        }
    }
    #[test]
    fn malformed_accepted_payload_rejected_and_unqualified_payload_unconsumed() {
        let mut t = T;
        t[0] = [0, 0];
        let mut q = qual();
        q.affine_latent_independently_qualified = false;
        assert!(matches!(
            audit_five_point_hankel(q, Some(t), None, None).unwrap(),
            Audit::Hold(_)
        ));
        assert!(clock_hold(qual(), Some(t)).is_err());
        t = T;
        t[3] = [7, 2];
        assert_eq!(
            clock_hold(qual(), Some(t)).unwrap(),
            Some("hold_nonuniform_or_unordered_attained_times")
        );
        assert!(matches!(
            audit_five_point_hankel(qual(), Some(T), None, None).unwrap(),
            Audit::Hold(_)
        ));
        let mut e = NO;
        e[3] = [[4, 7], [3, 7]];
        assert!(audit_five_point_hankel(qual(), Some(T), Some(TWO), Some(e)).is_err());
        let mut y = TWO;
        y[0] = [7, -9];
        assert!(audit_five_point_hankel(qual(), Some(T), Some(y), Some(NO)).is_err());
    }
}
