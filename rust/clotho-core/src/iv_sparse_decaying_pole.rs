//! Five samples of an affine response plus one real decaying exponential.
//! Exact sparse-box existence, not least squares, pole counting or a forecast.
use crate::{
    iv_five_point_hankel::{clock_hold, Fraction, Qualifications},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::cmp::Ordering::{Equal, Greater, Less};

#[derive(Debug)]
pub enum Audit {
    Hold(&'static str),
    Scored(Box<Score>),
}
#[derive(Debug)]
pub struct Score {
    pub status: &'static str,
    /// Zero-based index; when all bounds are points, use read zero as a fixed coordinate.
    pub coordinate_index: usize,
    pub varying_read_index: Option<usize>,
    pub true_coordinate_domain_cf: [Exact; 2],
    /// D(q) = c0 + c1*q + c2*q*q, q is the corrected raw value, NOT its error.
    pub polynomial_cf: [Exact; 3],
    pub affine_coordinate_cf: Option<Exact>,
    pub hankel_zero_possible: bool,
    pub branches: Vec<RootComponent>,
}
#[derive(Debug)]
pub struct RootComponent {
    pub curvature_sign: i8,
    pub kind: &'static str,
    pub endpoints_cf: [Exact; 2],
    pub closed: [bool; 2],
}

fn n(k: i64) -> Rat {
    Rat::from_i64(k)
}
fn rat([k, d]: Fraction) -> Result<Rat, &'static str> {
    if d <= 0 {
        return Err("Exact fraction denominator must be positive");
    }
    Ok(n(k).div(&n(d)))
}
fn neg(x: &Rat) -> Rat {
    n(0).sub(x)
}

#[derive(Clone)]
struct Line {
    c: Rat,
    s: Rat,
}
impl Line {
    fn val(&self, q: &Rat) -> Rat {
        self.c.add(&self.s.mul(q))
    }
    fn mul(&self, x: &Rat) -> Self {
        Self {
            c: self.c.mul(x),
            s: self.s.mul(x),
        }
    }
    fn sub(&self, x: &Self) -> Self {
        Self {
            c: self.c.sub(&x.c),
            s: self.s.sub(&x.s),
        }
    }
}
#[derive(Clone)]
struct Domain {
    lo: Rat,
    hi: Rat,
    lc: bool,
    hc: bool,
}
impl Domain {
    fn closed(lo: Rat, hi: Rat) -> Self {
        Self {
            lo,
            hi,
            lc: true,
            hc: true,
        }
    }
    fn occupied(&self) -> bool {
        self.lo < self.hi || (self.lo == self.hi && self.lc && self.hc)
    }
    // Intersect with L(q) >= 0 (strict means > 0). On ties, a prior open edge stays open.
    fn clip(&mut self, l: &Line, strict: bool) -> bool {
        match l.s.sign() {
            Equal => return l.c.sign() == Greater || (!strict && l.c.sign() == Equal),
            slope => {
                let cut = neg(&l.c).div(&l.s);
                if slope == Greater {
                    match cut.cmp(&self.lo) {
                        Greater => {
                            self.lo = cut;
                            self.lc = !strict;
                        }
                        Equal => self.lc &= !strict,
                        Less => {}
                    }
                } else {
                    match cut.cmp(&self.hi) {
                        Less => {
                            self.hi = cut;
                            self.hc = !strict;
                        }
                        Equal => self.hc &= !strict,
                        Greater => {}
                    }
                }
            }
        }
        self.occupied()
    }
    fn has(&self, q: &Rat) -> bool {
        (self.lo < *q || (self.lc && self.lo == *q)) && (*q < self.hi || (self.hc && self.hi == *q))
    }
}

struct RootRegion {
    kind: &'static str,
    d: Domain,
}
impl RootRegion {
    fn point(q: &Rat) -> Self {
        Self {
            kind: "exact_rational_point",
            d: Domain::closed(q.clone(), q.clone()),
        }
    }
}
// No floating threshold and no approximate square root. Endpoints and the
// interior vertex split the domain into strictly monotone quadratic segments.
fn roots(poly: &[Rat; 3], d: &Domain) -> Vec<RootRegion> {
    if !d.occupied() {
        return Vec::new();
    }
    let [c, b, a] = poly;
    let eval = |x: &Rat| c.add(&x.mul(&b.add(&a.mul(x))));
    if d.lo == d.hi {
        return if eval(&d.lo).sign() == Equal {
            vec![RootRegion::point(&d.lo)]
        } else {
            vec![]
        };
    }
    if a.sign() == Equal {
        if b.sign() == Equal {
            return if c.sign() == Equal {
                vec![RootRegion {
                    kind: "all_points_in_interval",
                    d: d.clone(),
                }]
            } else {
                vec![]
            };
        }
        let q = neg(c).div(b);
        return if d.has(&q) {
            vec![RootRegion::point(&q)]
        } else {
            vec![]
        };
    }
    let vertex = neg(b).div(&a.add(a));
    let mut knots = vec![(&d.lo, d.lc)];
    if d.lo < vertex && vertex < d.hi {
        knots.push((&vertex, true));
    }
    knots.push((&d.hi, d.hc));
    let signs = knots
        .iter()
        .map(|(x, _)| eval(x).sign())
        .collect::<Vec<_>>();
    let mut out = Vec::new();
    for (i, (x, included)) in knots.iter().enumerate() {
        if *included && signs[i] == Equal {
            out.push(RootRegion::point(x));
        }
        if i + 1 < knots.len()
            && ((signs[i] == Less && signs[i + 1] == Greater)
                || (signs[i] == Greater && signs[i + 1] == Less))
        {
            out.push(RootRegion {
                kind: "unique_root_in_open_interval",
                d: Domain {
                    lo: (*x).clone(),
                    hi: knots[i + 1].0.clone(),
                    lc: false,
                    hc: false,
                },
            });
        }
    }
    out
}

pub fn audit_sparse_decaying_pole(
    qualifications: Qualifications,
    independent_rate_band_qualified: bool,
    times: Option<[Fraction; 5]>,
    rate_band: Option<[Fraction; 2]>,
    reports: Option<[Fraction; 5]>,
    report_minus_truth: Option<[[Fraction; 2]; 5]>,
) -> Result<Audit, &'static str> {
    if let Some(why) = qualifications.hold_reason() {
        return Ok(Audit::Hold(why));
    }
    if !independent_rate_band_qualified {
        return Ok(Audit::Hold("hold_independent_rate_band_unqualified"));
    }
    if let Some(why) = clock_hold(qualifications, times)? {
        return Ok(Audit::Hold(why));
    }
    let Some([rl,rh])=rate_band else {return Ok(Audit::Hold("hold_missing_rate_band"));};
    let (rl, rh) = (rat(rl)?, rat(rh)?);
    if rl.sign() != Greater || rl > rh || rh >= n(1) {
        return Err("Require 0 < rate lower <= rate upper < 1");
    }
    let (Some(y),Some(e))=(reports,report_minus_truth) else {return Ok(Audit::Hold("hold_missing_readings_or_error_bands"));};
    let mut bands = Vec::with_capacity(5);
    let mut active = Vec::new();
    for (i, (report, [lo, hi])) in y.into_iter().zip(e).enumerate() {
        let (report, lo, hi) = (rat(report)?, rat(lo)?, rat(hi)?);
        if lo > hi {
            return Err("Signed report-minus-truth band must be ascending");
        }
        if lo < hi {
            active.push(i);
        }
        bands.push([report.sub(&hi), report.sub(&lo)]);
    }
    if active.len() > 1 {
        return Ok(Audit::Hold("hold_more_than_one_varying_true_read"));
    }
    let varying = active.first().copied();
    let j = varying.unwrap_or(0);
    let dom = Domain::closed(bands[j][0].clone(), bands[j][1].clone());
    let raw: [Line; 5] = std::array::from_fn(|i| {
        if i == j {
            Line { c: n(0), s: n(1) }
        } else {
            Line {
                c: bands[i][0].clone(),
                s: n(0),
            }
        }
    });
    let [a, b, c]: [Line; 3] = std::array::from_fn(|i| {
        let middle = raw[i + 1].mul(&n(2));
        Line {
            c: raw[i].c.sub(&middle.c).add(&raw[i + 2].c),
            s: raw[i].s.sub(&middle.s).add(&raw[i + 2].s),
        }
    });
    let poly = [
        a.c.mul(&c.c).sub(&b.c.mul(&b.c)),
        a.c.mul(&c.s)
            .add(&a.s.mul(&c.c))
            .sub(&n(2).mul(&b.c.mul(&b.s))),
        a.s.mul(&c.s).sub(&b.s.mul(&b.s)),
    ];
    let hankel_zero_possible = !roots(&poly, &dom).is_empty();
    // At least one second difference sees q with nonzero slope. Rank zero
    // means all three vanish at its unique zero; it puts NO restriction on r.
    let rows = [&a, &b, &c];
    let pivot = rows.iter().find(|l| l.s.sign() != Equal).unwrap();
    let affine_q = neg(&pivot.c).div(&pivot.s);
    let affine = if dom.has(&affine_q) && rows.iter().all(|l| l.val(&affine_q).sign() == Equal) {
        Some(cf(&affine_q))
    } else {
        None
    };
    let mut branches = Vec::new();
    let min_rate = b.sub(&a.mul(&rl));
    let max_rate = a.mul(&rh).sub(&b);
    for sign in [-1_i8, 1] {
        let sg = n(i64::from(sign));
        let mut d = dom.clone();
        if !d.clip(&a.mul(&sg), true)
            || !d.clip(&min_rate.mul(&sg), false)
            || !d.clip(&max_rate.mul(&sg), false)
        {
            continue;
        }
        for root in roots(&poly, &d) {
            branches.push(RootComponent {
                curvature_sign: sign,
                kind: root.kind,
                endpoints_cf: [cf(&root.d.lo), cf(&root.d.hi)],
                closed: [root.d.lc, root.d.hc],
            });
        }
    }
    let status = if !branches.is_empty() {
        "nonaffine_decaying_pole_compatible"
    } else if affine.is_some() {
        "affine_only_compatible"
    } else {
        "decaying_pole_and_affine_excluded"
    };
    Ok(Audit::Scored(Box::new(Score {
        status,
        coordinate_index: j,
        varying_read_index: varying,
        true_coordinate_domain_cf: [cf(&dom.lo), cf(&dom.hi)],
        polynomial_cf: std::array::from_fn(|i| cf(&poly[i])),
        affine_coordinate_cf: affine,
        hankel_zero_possible,
        branches,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    const ZERO: Fraction = [0, 1];
    const TIMES: [Fraction; 5] = [[-3, 2], [-1, 2], [1, 2], [3, 2], [5, 2]];
    const BAND: [Fraction; 2] = [[1, 8], [3, 4]];
    fn quals() -> Qualifications {
        Qualifications {
            affine_latent_independently_qualified: true,
            attained_point_samples_qualified: true,
            common_undisturbed_path_qualified: true,
            simultaneous_error_qualified: true,
        }
    }
    fn audit(y: [Fraction; 5], e: [[Fraction; 2]; 5], r: [Fraction; 2]) -> Score {
        match audit_sparse_decaying_pole(quals(), true, Some(TIMES), Some(r), Some(y), Some(e))
            .unwrap()
        {
            Audit::Scored(s) => *s,
            Audit::Hold(why) => panic!("{why}"),
        }
    }
    fn zeros() -> [[Fraction; 2]; 5] {
        [[ZERO, ZERO]; 5]
    }
    #[test]
    fn determinant_root_is_not_a_positive_decaying_rate_and_irrational_can_pass() {
        let y = [[-2, 1], ZERO, ZERO, [-1, 1], [-2, 1]];
        let mut e = zeros();
        e[2] = [[1, 2], [2, 1]]; // q in [-2,-1/2], determinant root has negative rate
        let bad = audit(y, e, BAND);
        assert!(
            bad.hankel_zero_possible
                && bad.affine_coordinate_cf.is_none()
                && bad.branches.is_empty()
        );
        assert_eq!(bad.status, "decaying_pole_and_affine_excluded");
        e[2] = [ZERO, [1, 1]];
        let good = audit(y, e, BAND);
        assert_eq!(good.branches.len(), 1);
        assert_eq!(good.varying_read_index, Some(2));
        assert_eq!(good.polynomial_cf, [-1, -6, -3].map(|k| cf(&n(k))));
        assert_eq!(good.branches[0].kind, "unique_root_in_open_interval");
        assert_eq!(good.branches[0].curvature_sign, -1);
        assert_eq!(good.branches[0].closed, [false, false]);
        assert_eq!(good.status, "nonaffine_decaying_pole_compatible");
        // Two adjacent rational brackets exclude the actual irrational r on either side.
        assert!(audit(y, e, [[1, 4], [7, 25]]).branches.is_empty()); // .28
        assert!(audit(y, e, [[3, 10], [1, 2]]).branches.is_empty()); // .30
    }
    #[test]
    fn affine_is_deflated_and_a_zero_primary_minor_is_not_sufficient() {
        let mut e = zeros();
        e[0] = [[-1, 1], [1, 1]];
        let affine = audit([1, 3, 5, 7, 9].map(|x| [x, 1]), e, BAND);
        assert_eq!(affine.status, "affine_only_compatible");
        assert_eq!(affine.affine_coordinate_cf, Some(cf(&n(1))));
        assert!(affine.branches.is_empty() && affine.hankel_zero_possible);
        let bad = audit([0, 0, 0, 0, 1].map(|x| [x, 1]), zeros(), BAND);
        assert!(
            bad.hankel_zero_possible
                && bad.branches.is_empty()
                && bad.affine_coordinate_cf.is_none()
        );
        let flat = audit([ZERO; 5], zeros(), BAND);
        assert_eq!(flat.varying_read_index, None);
        assert_eq!(flat.status, "affine_only_compatible");
    }
    #[test]
    fn each_position_preserves_biased_known_and_uncertain_endpoints() {
        // True data = +/-16*(1/2)^k + 3*k - 4. Perturb each REPORT by a distinct known bias.
        for sign in [-1, 1] {
            let values: [Fraction; 5] = std::array::from_fn(|i| {
                [(16_i64 >> i) * sign + 3 * i as i64 - 4 + i as i64 - 2, 1]
            });
            for j in 0..5 {
                for toward in [-1, 1] {
                    let mut e: [[Fraction; 2]; 5] = std::array::from_fn(|i| [[i as i64 - 2, 1]; 2]);
                    e[j][usize::from(toward == 1)][0] += toward;
                    let good = audit(values, e, [[1, 2], [1, 2]]);
                    assert_eq!(good.branches.len(), 1);
                    assert!(good.affine_coordinate_cf.is_none() && good.hankel_zero_possible);
                    assert_eq!(good.branches[0].curvature_sign, sign as i8);
                    assert_eq!(
                        good.branches[0].endpoints_cf,
                        [
                            cf(&n(values[j][0] - j as i64 + 2)),
                            cf(&n(values[j][0] - j as i64 + 2))
                        ]
                    );
                }
            }
        }
    }
    #[test]
    fn exact_open_endpoint_tangency_and_two_root_isolation() {
        let mut d = Domain::closed(n(0), n(4));
        d.lc = false;
        let two = [n(0), n(-2), n(1)]; // zero (excluded) and 2
        let v = roots(&two, &d);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].kind, "unique_root_in_open_interval");
        let tangent = [n(1), n(-2), n(1)];
        assert_eq!(roots(&tangent, &d)[0].d.lo, n(1));
        let halves = [n(1), n(-6), n(3)];
        assert_eq!(roots(&halves, &d).len(), 2);
        d.hi = n(1);
        d.hc = false;
        assert!(roots(&tangent, &d).is_empty());
        d.hc = true;
        assert_eq!(roots(&tangent, &d)[0].kind, "exact_rational_point");
        let all = [n(0), n(0), n(0)];
        assert_eq!(roots(&all, &d)[0].kind, "all_points_in_interval");
        assert!(!roots(&all, &d)[0].d.lc);
        let mut clipped = d.clone();
        assert!(!clipped.clip(&Line { c: n(0), s: n(-1) }, false)); // only boundary q=0, already open
    }
    #[test]
    fn qualification_checked_before_numbers_and_multi_active_returns_no_certificate() {
        assert!(matches!(
            audit_sparse_decaying_pole(quals(), false, None, None, None, None).unwrap(),
            Audit::Hold("hold_independent_rate_band_unqualified")
        ));
        let mut e = zeros();
        e[0][1] = [1, 1];
        e[4][1] = [2, 1];
        assert!(matches!(
            audit_sparse_decaying_pole(
                quals(),
                true,
                Some(TIMES),
                Some(BAND),
                Some([ZERO; 5]),
                Some(e)
            )
            .unwrap(),
            Audit::Hold("hold_more_than_one_varying_true_read")
        ));
        for r in [
            [[0, 1], [1, 2]],
            [[1, 2], [1, 1]],
            [[3, 4], [1, 2]],
            [[1, 0], [1, 2]],
        ] {
            assert!(audit_sparse_decaying_pole(
                quals(),
                true,
                Some(TIMES),
                Some(r),
                Some([ZERO; 5]),
                Some(zeros())
            )
            .is_err());
        }
    }
}
