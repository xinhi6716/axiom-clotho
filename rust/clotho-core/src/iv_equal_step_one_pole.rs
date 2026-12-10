//! Four equally spaced reports: exact one-pole + affine fixture compatibility.
//! This retrospective set excludes only the stated fixture and single C²-path family.
//! See docs/IV_EQUAL_STEP_ONE_POLE.md for the Peano kernel and sufficiency proof.

use crate::iv_forest_rational::Rat;
use crate::iv_short_clock_moments::Exact;
use crate::iv_square_joint_exact_triplet::cf;
use std::cmp::Ordering::{self, Equal, Greater, Less};

/// Signed rational numerator and strictly positive denominator (both integral).
pub type Fraction = [i64; 2];
fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn sq(x: &Rat) -> Rat {
    x.mul(x)
}
fn minus(x: &Rat) -> Rat {
    n(0).sub(x)
}
fn read(x: Fraction) -> Result<Rat, &'static str> {
    if x[1] <= 0 {
        return Err("Expected a strictly positive fraction denominator");
    }
    Ok(n(x[0]).div(&n(x[1])))
}
fn four(values: [Fraction; 4]) -> Result<[Rat; 4], &'static str> {
    let [a, b, c, d] = values;
    Ok([read(a)?, read(b)?, read(c)?, read(d)?])
}
fn step(times: [Fraction; 4]) -> Result<Option<Rat>, &'static str> {
    let [a, b, c, d] = four(times)?;
    let h = b.sub(&a);
    Ok((h.sign() == Greater && c.sub(&b) == h && d.sub(&c) == h).then_some(h))
}
/// Check actual event-spacing metadata before opening numerical report payloads.
pub fn has_equal_step(times: [Fraction; 4]) -> Result<bool, &'static str> {
    Ok(step(times)?.is_some())
}

/// Canonical one-surd form. Perfect rational radicals are always folded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactRate {
    pub offset_cf: Exact,
    pub root_sign: i8,
    pub radicand_cf: Exact,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RateComponent {
    pub lower: ExactRate,
    pub upper: ExactRate,
    pub lower_attained: bool,
    pub upper_attained: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoleReport {
    pub joint_rate_set: Vec<RateComponent>,
    pub independent_rate_set: Vec<RateComponent>,
    pub joint_rate_witness: Option<ExactRate>,
    pub independent_rate_witness: Option<ExactRate>,
    /// Side of the allowed contrast at each end of the declared band.
    pub endpoint_sides: [&'static str; 2],
}
/// Evaluate sign(u + v sqrt(d)) without approximating or squaring an
/// inequality before its two sides have known opposing signs.
fn one_sign(u: &Rat, v: &Rat, d: &Rat) -> Ordering {
    if v.sign() == Equal || d.sign() == Equal {
        return u.sign();
    }
    if u.sign() == Equal || u.sign() == v.sign() {
        return v.sign();
    }
    match sq(u).cmp(&sq(v).mul(d)) {
        Greater => u.sign(),
        Less => v.sign(),
        Equal => Equal,
    }
}
#[derive(Clone, Debug)]
struct Rate {
    u: Rat,
    s: i8,
    v: Rat,
}
impl Rate {
    fn rational(u: Rat) -> Self {
        Self { u, s: 0, v: n(0) }
    }
    fn root(u: Rat, s: i8, v: Rat) -> Self {
        if let Some(m) = v.sqrt_exact() {
            Self::rational(u.add(&n(s as i64).mul(&m)))
        } else {
            Self { u, s, v }
        }
    }
    fn encode(&self) -> ExactRate {
        ExactRate {
            offset_cf: cf(&self.u),
            root_sign: self.s,
            radicand_cf: cf(&self.v),
        }
    }
    fn compare(&self, o: &Self) -> Ordering {
        // A + t sqrt(w), with A = (u-u') + s sqrt(v).
        let d = self.u.sub(&o.u);
        let s = n(self.s as i64);
        let a = one_sign(&d, &s, &self.v);
        let t = n(-(o.s as i64)).sign();
        if t == Equal {
            return a;
        }
        if a == Equal || a == t {
            return t;
        }
        // Only opposite signs remain. sign(A²-w) is another one-surd sign.
        let z = one_sign(
            &sq(&d).add(&self.v).sub(&o.v),
            &n(2).mul(&d).mul(&s),
            &self.v,
        );
        match z {
            Greater => a,
            Less => t,
            Equal => Equal,
        }
    }
}
#[derive(Clone)]
struct Poly {
    a: Rat,
    b: Rat,
    c: Rat,
} // ax²+bx+c
impl Poly {
    fn roots(&self) -> Vec<Rate> {
        if self.a.sign() == Equal {
            return if self.b.sign() == Equal {
                Vec::new()
            } else {
                vec![Rate::rational(minus(&self.c).div(&self.b))]
            };
        }
        let disc = sq(&self.b).sub(&n(4).mul(&self.a).mul(&self.c));
        if disc.sign() == Less {
            return Vec::new();
        }
        let q = n(2).mul(&self.a);
        let u = minus(&self.b).div(&q);
        if disc.sign() == Equal {
            return vec![Rate::rational(u)];
        }
        let v = disc.div(&sq(&q));
        vec![Rate::root(u.clone(), -1, v.clone()), Rate::root(u, 1, v)]
    }
    fn sign_at(&self, x: &Rate) -> Ordering {
        let rational = self
            .a
            .mul(&sq(&x.u).add(&x.v))
            .add(&self.b.mul(&x.u))
            .add(&self.c);
        let radical = n(x.s as i64).mul(&n(2).mul(&self.a).mul(&x.u).add(&self.b));
        one_sign(&rational, &radical, &x.v)
    }
    fn sign_right(&self, x: &Rate) -> Ordering {
        let value = self.sign_at(x);
        if value != Equal {
            return value;
        }
        let twice_a = n(2).mul(&self.a);
        let slope = one_sign(
            &twice_a.mul(&x.u).add(&self.b),
            &twice_a.mul(&n(x.s as i64)),
            &x.v,
        );
        if slope == Equal {
            self.a.sign()
        } else {
            slope
        }
    }
}
#[derive(Clone)]
struct Piece {
    l: Rate,
    h: Rate,
    lc: bool,
    hc: bool,
}
impl Piece {
    fn encode(&self) -> RateComponent {
        RateComponent {
            lower: self.l.encode(),
            upper: self.h.encode(),
            lower_attained: self.lc,
            upper_attained: self.hc,
        }
    }
    fn witness(&self, lo: &Rat, hi: &Rat) -> Rate {
        if self.lc {
            return self.l.clone();
        }
        if self.hc {
            return self.h.clone();
        }
        // Open nonempty component: density of dyadic subdivisions of [lo,hi].
        // All decisions are exact; there is no tolerance or finite test grid.
        let (mut a, mut b) = (lo.clone(), hi.clone());
        loop {
            let m = a.add(&b).div(&n(2));
            let q = Rate::rational(m.clone());
            if q.compare(&self.l) != Greater {
                a = m;
            } else if q.compare(&self.h) != Less {
                b = m;
            } else {
                return q;
            }
        }
    }
}
fn add_piece(out: &mut Vec<Piece>, next: Piece) {
    if let Some(prev) = out.last_mut() {
        if prev.h.compare(&next.l) == Equal && (prev.hc || next.lc) {
            prev.h = next.h;
            prev.hc = next.hc;
            return;
        }
    }
    out.push(next);
}
fn passes(x: Ordering, strict: bool) -> bool {
    x == Less || (x == Equal && !strict)
}
fn side(p: &[Poly; 2], x: &Rate, strict: bool) -> &'static str {
    if !passes(p[0].sign_at(x), strict) {
        "above"
    } else if !passes(p[1].sign_at(x), strict) {
        "below"
    } else {
        "compatible"
    }
}
fn components(p: &[Poly; 2], lo: &Rate, hi: &Rate, strict: bool) -> Vec<Piece> {
    let mut cuts = vec![lo.clone(), hi.clone()];
    for poly in p {
        cuts.extend(
            poly.roots()
                .into_iter()
                .filter(|x| x.compare(lo) != Less && x.compare(hi) != Greater),
        );
    }
    cuts.sort_by(Rate::compare);
    cuts.dedup_by(|x, y| x.compare(y) == Equal);
    let mut out = Vec::new();
    for (i, x) in cuts.iter().enumerate() {
        if side(p, x, strict) == "compatible" {
            add_piece(
                &mut out,
                Piece {
                    l: x.clone(),
                    h: x.clone(),
                    lc: true,
                    hc: true,
                },
            );
        }
        if let Some(y) = cuts.get(i + 1) {
            if p.iter().all(|f| passes(f.sign_right(x), strict)) {
                add_piece(
                    &mut out,
                    Piece {
                        l: x.clone(),
                        h: y.clone(),
                        lc: false,
                        hc: false,
                    },
                );
            }
        }
    }
    out
}
// phi_r(y-u) = b-r a with y-u at one signed error corner. The four
// coefficients always have signs [-,+,-,+] for 0<r<1.
fn contrast(y: &[Rat; 4], u: &[Rat; 4]) -> (Rat, Rat) {
    let z: [Rat; 4] = std::array::from_fn(|i| y[i].sub(&u[i]));
    let a = z[2].sub(&n(2).mul(&z[1])).add(&z[0]);
    let b = z[3].sub(&n(2).mul(&z[2])).add(&z[1]);
    (b, minus(&a))
}
fn joint_poly(m: &Rat, s: &Rat, k: &Rat) -> Poly {
    // (m+sr)(1+r) - k(r²+r+1), denominator positive on band.
    Poly {
        a: s.sub(k),
        b: m.add(s).sub(k),
        c: m.sub(k),
    }
}
fn independent_poly(m: &Rat, s: &Rat, k: &Rat) -> Poly {
    Poly {
        a: n(0),
        b: s.sub(k),
        c: m.sub(k),
    }
}
/// Retrospective audit of a qualified, undisturbed equal-step packet. The
/// caller is responsible for the scope of clocks, bounds, plane and signal
/// family. None means unqualified spacing, not numerical family exclusion.
pub fn audit_equal_step_one_pole(
    times: [Fraction; 4],
    curvature_cap: Fraction,
    rate_band: [Fraction; 2],
    readings: [Fraction; 4],
    error_bounds: [[Fraction; 2]; 4],
) -> Result<Option<PoleReport>, &'static str> {
    let h = match step(times)? {
        Some(x) => x,
        None => return Ok(None),
    };
    let m = read(curvature_cap)?;
    let (lo, hi) = (read(rate_band[0])?, read(rate_band[1])?);
    if m.sign() == Less || lo.sign() != Greater || lo > hi || hi >= n(1) {
        return Err("Require M >= 0 and a closed sub-band 0 < lo <= hi < 1");
    }
    let y = four(readings)?;
    let lows = four(error_bounds.map(|u| u[0]))?;
    let highs = four(error_bounds.map(|u| u[1]))?;
    if (0..4).any(|i| lows[i] > highs[i]) {
        return Err("Reversed signed report-error bounds");
    }
    let upper_corner = std::array::from_fn(|i| {
        if i % 2 == 0 {
            lows[i].clone()
        } else {
            highs[i].clone()
        }
    });
    let lower_corner = std::array::from_fn(|i| {
        if i % 2 == 0 {
            highs[i].clone()
        } else {
            lows[i].clone()
        }
    });
    let (mu, su) = contrast(&y, &upper_corner);
    let (b, g) = contrast(&y, &lower_corner);
    let (ml, sl) = (minus(&b), minus(&g));
    let k = m.mul(&sq(&h));
    let strict = k.sign() == Greater;
    let joint = [joint_poly(&mu, &su, &k), joint_poly(&ml, &sl, &k)];
    let separate = [
        independent_poly(&mu, &su, &k),
        independent_poly(&ml, &sl, &k),
    ];
    let (l, r) = (Rate::rational(lo.clone()), Rate::rational(hi.clone()));
    let j = components(&joint, &l, &r, strict);
    let i = components(&separate, &l, &r, false);
    Ok(Some(PoleReport {
        joint_rate_witness: j.first().map(|p| p.witness(&lo, &hi).encode()),
        independent_rate_witness: i.first().map(|p| p.witness(&lo, &hi).encode()),
        joint_rate_set: j.iter().map(Piece::encode).collect(),
        independent_rate_set: i.iter().map(Piece::encode).collect(),
        endpoint_sides: [side(&joint, &l, strict), side(&joint, &r, strict)],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    const T: [Fraction; 4] = [[0, 1], [1, 1], [2, 1], [3, 1]];
    const BAND: [Fraction; 2] = [[1, 4], [3, 4]];
    const ZERO: [[Fraction; 2]; 4] = [[[0, 1]; 2]; 4];
    fn integral(x: i64) -> Fraction {
        [x, 1]
    }
    fn report(
        y: [Fraction; 4],
        m: Fraction,
        r: [Fraction; 2],
        e: [[Fraction; 2]; 4],
    ) -> PoleReport {
        audit_equal_step_one_pole(T, m, r, y, e).unwrap().unwrap()
    }
    fn endpoint(x: Fraction) -> ExactRate {
        Rate::rational(read(x).unwrap()).encode()
    }
    fn parts(v: &[RateComponent]) -> Vec<(bool, bool)> {
        v.iter()
            .map(|p| (p.lower_attained, p.upper_attained))
            .collect()
    }
    #[test]
    fn opposite_rejections_exact_algebraic_interior_not_endpoint_shortcut() {
        let q = report([[14, 1], [15, 1], [17, 1], [39, 2]], [1, 8], BAND, ZERO);
        assert_eq!(q.endpoint_sides, ["above", "below"]);
        assert_eq!(parts(&q.joint_rate_set), [(false, false)]);
        let c = &q.joint_rate_set[0];
        let low = Rate::root(read([-5, 18]).unwrap(), 1, read([133, 324]).unwrap());
        let high = Rate::root(read([-3, 14]).unwrap(), 1, read([149, 196]).unwrap());
        assert_eq!(c.lower, low.encode());
        assert_eq!(c.upper, high.encode());
        assert_eq!(q.joint_rate_witness, Some(endpoint([1, 2])));
    }
    #[test]
    fn same_data_sharp_exclusion_relaxation_keeps_partial_closed_band() {
        let q = report([[4, 1], [3, 1], [17, 8], [97, 64]], [1, 8], BAND, ZERO);
        assert!(q.joint_rate_set.is_empty());
        assert!(q.joint_rate_witness.is_none());
        assert_eq!(q.endpoint_sides, ["above", "above"]);
        assert_eq!(parts(&q.independent_rate_set), [(true, true)]);
        assert_eq!(q.independent_rate_set[0].lower, endpoint([9, 16]));
        assert_eq!(q.independent_rate_set[0].upper, endpoint([3, 4]));
    }
    #[test]
    fn exact_openness_single_binary64_neighbors_and_no_epsilon() {
        let y = |b| [[0, 1], [0, 1], [0, 1], b];
        for b in [[37, 224], [2975592610941221, 18014398509481984]] {
            let q = report(y(b), [1, 8], BAND, ZERO);
            assert_eq!(q.endpoint_sides, ["above", "above"]);
            assert!(q.joint_rate_set.is_empty());
        }
        let q = report(y([5951185221882441, 36028797018963968]), [1, 8], BAND, ZERO);
        assert_eq!(q.endpoint_sides, ["above", "compatible"]);
        assert_eq!(parts(&q.joint_rate_set), [(false, true)]);
        assert_eq!(q.joint_rate_set[0].upper, endpoint([3, 4]));
    }
    #[test]
    fn tangent_hole_double_root_splits_without_erasing_point_topology() {
        let y = [[0, 1], [0, 1], [-5, 9], [-2, 9]];
        let q = report(y, [1, 1], BAND, ZERO);
        assert_eq!(parts(&q.joint_rate_set), [(true, false), (false, true)]);
        assert_eq!(q.joint_rate_set[0].lower, endpoint([1, 4]));
        assert_eq!(q.joint_rate_set[0].upper, endpoint([1, 2]));
        assert_eq!(q.joint_rate_set[1].lower, endpoint([1, 2]));
        assert_eq!(q.joint_rate_set[1].upper, endpoint([3, 4]));
        assert_eq!(q.endpoint_sides, ["compatible", "compatible"]);
        let q = report(y, [1, 1], [[1, 2]; 2], ZERO);
        assert!(q.joint_rate_set.is_empty());
        assert_eq!(parts(&q.independent_rate_set), [(true, true)]);
        let q = report([[0, 1], [0, 1], [-5, 9], [-191, 900]], [1, 1], BAND, ZERO);
        assert_eq!(parts(&q.joint_rate_set), [(true, false), (false, true)]);
        assert_ne!(q.joint_rate_set[0].upper, q.joint_rate_set[1].lower);
    }
    #[test]
    fn zero_curvature_zero_amplitude_constant_and_in_band_gauge() {
        for y in [[[4, 1]; 4], [[8, 1], [6, 1], [4, 1], [2, 1]]] {
            let q = report(y, integral(0), BAND, ZERO);
            assert_eq!(q.joint_rate_set, q.independent_rate_set);
            assert_eq!(parts(&q.joint_rate_set), [(true, true)]);
            assert_eq!(q.joint_rate_set[0].lower, endpoint([1, 4]));
            assert_eq!(q.joint_rate_set[0].upper, endpoint([3, 4]));
        }
        let q = report([[3, 1], [2, 1], [3, 2], [5, 4]], [0, 1], BAND, ZERO);
        assert_eq!(parts(&q.joint_rate_set), [(true, true)]);
        assert_eq!(q.joint_rate_set[0].lower, endpoint([1, 2]));
        assert_eq!(q.joint_rate_set[0].upper, endpoint([1, 2]));
    }
    #[test]
    fn shifted_signed_error_boxes_affine_gauge_and_clock_scale() {
        // Signed point boxes can each exclude zero. Recenter every report
        // and both of its error limits by the same amount: no decision changes.
        let y = [[3, 1], [4, 1], [7, 1], [10, 1]];
        let e = [
            [[1, 8], [3, 8]],
            [[-1, 2], [1, 16]],
            [[-2, 1], [-1, 1]],
            [[0, 1], [1, 5]],
        ];
        let q = report(y, [1, 1], BAND, e);
        let center = [-50, 18, 10, -4];
        let translate = |f: Fraction, k: i64| [f[0] + k * f[1], f[1]];
        let ys = std::array::from_fn(|i| translate(y[i], center[i] + 3 * (i as i64) - 17));
        let es =
            std::array::from_fn(|i| [translate(e[i][0], center[i]), translate(e[i][1], center[i])]);
        let scaled =
            audit_equal_step_one_pole([[11, 2], [15, 2], [19, 2], [23, 2]], [1, 4], BAND, ys, es)
                .unwrap()
                .unwrap();
        assert_eq!(q, scaled);
    }
    #[test]
    fn two_poles_can_pass_or_fail_declared_one_pole_not_memory() {
        let plus = report([[2, 1], [1, 1], [5, 8], [7, 16]], [0, 1], BAND, ZERO);
        assert_eq!(plus.joint_rate_set[0].lower, endpoint([3, 10]));
        assert_eq!(plus.joint_rate_set[0].upper, endpoint([3, 10]));
        let minus_y = [[-6, 1], [-11, 2], [-35, 8], [-107, 32]];
        let q = report(minus_y, [1, 8], BAND, [[[-19, 800], [19, 800]]; 4]);
        assert!(q.joint_rate_set.is_empty());
    }
    #[test]
    fn surd_compare_is_exact_across_different_fields_and_representations() {
        let a = Rate::root(n(0), 1, n(2));
        let b = Rate::root(n(0), 1, n(3));
        let c = Rate::root(n(3), -1, n(2));
        let d = Rate::root(n(3), -1, n(3));
        let e = Rate::root(n(0), 1, read([8, 4]).unwrap());
        let cand = [d, a.clone(), e, c, b];
        for i in 0..cand.len() {
            for j in 0..cand.len() {
                let eq = (i == 1 || i == 2) && (j == 1 || j == 2);
                assert_eq!(
                    cand[i].compare(&cand[j]),
                    if eq { Equal } else { i.cmp(&j) }
                );
            }
        }
        assert_eq!(Rate::root(n(2), -1, n(9)).encode(), endpoint([-1, 1]));
    }
    #[test]
    fn malformed_inputs_and_no_assumed_equal_clock() {
        assert!(
            audit_equal_step_one_pole([[1, 1]; 4], [0, 0], BAND, [[0, 0]; 4], ZERO)
                .unwrap()
                .is_none()
        );
        assert!(has_equal_step([[0, 1], [1, 3], [2, 3], [1, 1]]).unwrap());
        assert!(!has_equal_step([[0, 1], [1, 3], [2, 3], [999, 1000]]).unwrap());
        for band in [[[0, 1], [3, 4]], [[1, 2], [1, 1]], [[3, 4], [1, 4]]] {
            assert!(audit_equal_step_one_pole(T, [1, 1], band, [[0, 1]; 4], ZERO).is_err());
        }
        for m in [[-1, 1], [1, 0], [1, -2]] {
            assert!(audit_equal_step_one_pole(T, m, BAND, [[0, 1]; 4], ZERO).is_err());
        }
        let mut e = ZERO;
        e[3] = [[1, 3], [1, 4]];
        assert!(audit_equal_step_one_pole(T, [1, 1], BAND, [[0, 1]; 4], e).is_err());
    }
}
