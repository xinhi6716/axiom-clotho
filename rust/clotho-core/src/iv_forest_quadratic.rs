//! Exact real quadratic field for a nuisance parameter with a square-root
//! solution. All input coefficients are rational. Field arithmetic and order
//! never consult a float. The final binary64 readout is directed on each side.
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering::{self, Equal, Greater, Less};

#[derive(Clone, Debug)]
pub(crate) struct QuadField {
    d: Rat,
    // None means d is positive and not a square in Q. In particular,
    // rational non-dyadic roots are collapsed BEFORE inverting a norm.
    rational_root: Option<Rat>,
}

impl QuadField {
    pub(crate) fn new(d: Rat) -> Result<Self, String> {
        if d.sign() == Less {
            return Err("quadratic radicand must be nonnegative".into());
        }
        let rational_root = d.sqrt_exact();
        Ok(Self { d, rational_root })
    }

    pub(crate) fn rational(&self, a: Rat) -> Quad {
        Quad::constant(a)
    }

    pub(crate) fn element(&self, a: Rat, b: Rat) -> Quad {
        if b.sign() == Equal {
            return self.rational(a);
        }
        if let Some(r) = &self.rational_root {
            self.rational(a.add(&b.mul(r)))
        } else {
            Quad::coeffs(a, b, &self.d)
        }
    }

    pub(crate) fn sqrt(&self) -> Quad {
        self.element(Rat::from_i64(0), Rat::from_i64(1))
    }
}

/// A real value a+b*sqrt(d), where b!=0 implies positive, nonsquare d.
/// Rational values are shared across fields. Arithmetic is closed on a single
/// field. Comparison is defined for ALL such values, even unrelated fields.
#[derive(Clone, Debug)]
pub(crate) struct Quad {
    a: Rat,
    b: Rat,
    d: Rat,
}

fn sq(q: &Rat) -> Rat {
    q.mul(q)
}

fn sign_radical(a: &Rat, b: &Rat, d: &Rat) -> Ordering {
    let sa = a.sign();
    let sb = b.sign();
    if sb == Equal || d.sign() == Equal {
        return sa;
    }
    if sa == Equal || sa == sb {
        return sb;
    }
    // Only square after checking signs: opposite signs decide the direction.
    let magnitude = sq(a).cmp(&sq(b).mul(d));
    if sa == Greater { magnitude } else { magnitude.reverse() }
}

impl Quad {
    fn constant(a: Rat) -> Self {
        Self { a, b: Rat::from_i64(0), d: Rat::from_i64(0) }
    }

    fn coeffs(a: Rat, b: Rat, d: &Rat) -> Self {
        if b.sign() == Equal { Self::constant(a) } else { Self { a, b, d: d.clone() } }
    }

    /// Every rational embeds identically in each quadratic field.
    pub(crate) fn rational_like(&self, n: Rat) -> Self { Self::constant(n) }

    pub(crate) fn as_rational(&self) -> Option<&Rat> {
        (self.b.sign() == Equal).then_some(&self.a)
    }

    /// Return both radical coefficients in self's basis if both are nonzero.
    /// Different generators of the same field (sqrt(8), sqrt(2)) are accepted.
    fn common(&self, rhs: &Self) -> (Rat, Rat, Rat) {
        if self.b.sign() == Equal || self.d == rhs.d {
            return (rhs.d.clone(), self.b.clone(), rhs.b.clone());
        }
        if rhs.b.sign() == Equal {
            return (self.d.clone(), self.b.clone(), rhs.b.clone());
        }
        let scale = rhs.d.div(&self.d).sqrt_exact()
            .expect("arithmetic needs operands of a single quadratic field");
        (self.d.clone(), self.b.clone(), rhs.b.mul(&scale))
    }

    pub(crate) fn add(&self, rhs: &Self) -> Self {
        let (d, b, e) = self.common(rhs);
        Self::coeffs(self.a.add(&rhs.a), b.add(&e), &d)
    }

    pub(crate) fn sub(&self, rhs: &Self) -> Self {
        let (d, b, e) = self.common(rhs);
        Self::coeffs(self.a.sub(&rhs.a), b.sub(&e), &d)
    }

    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        let (d, b, e) = self.common(rhs);
        Self::coeffs(self.a.mul(&rhs.a).add(&b.mul(&e).mul(&d)),
                     self.a.mul(&e).add(&rhs.a.mul(&b)), &d)
    }

    pub(crate) fn div(&self, rhs: &Self) -> Self {
        if let Some(c) = rhs.as_rational() {
            return Self::coeffs(self.a.div(c), self.b.div(c), &self.d);
        }
        let (d, b, e) = self.common(rhs);
        // The denominator's radical is nonzero and d nonsquare, so its
        // norm cannot vanish. No approximate pole cutoff.
        let norm = sq(&rhs.a).sub(&sq(&e).mul(&d));
        Self::coeffs(self.a.mul(&rhs.a).sub(&b.mul(&e).mul(&d)).div(&norm),
                     b.mul(&rhs.a).sub(&self.a.mul(&e)).div(&norm), &d)
    }

    fn sign(&self) -> Ordering {
        sign_radical(&self.a, &self.b, &self.d)
    }

    fn cmp_rat(&self, q: &Rat) -> Ordering {
        sign_radical(&self.a.sub(q), &self.b, &self.d)
    }

    /// Tight directed outward binary64 readout. None denotes overflow on
    /// the corresponding side only. A floating estimate chooses a starting
    /// index, but exact rational comparisons certify every returned endpoint.
    pub(crate) fn bracket(&self) -> [Option<f64>; 2] {
        if let Some(q) = self.as_rational() {
            return q.bracket();
        }
        let negative = self.sign() == Less;
        let compare = |bits: u64| {
            let f = f64::from_bits(bits);
            let y = Rat::from_f64(if negative { -f } else { f });
            let ord = self.cmp_rat(&y);
            if negative { ord.reverse() } else { ord }
        };
        let max = f64::MAX.to_bits();
        let approximate = |q: &Rat| -> f64 {
            let [lo, hi] = q.bracket();
            lo.unwrap_or(hi.unwrap_or(0.))
        };
        // In cancellation/overflow/underflow even the sign or exponent of this
        // hint may be useless. Then a monotone binary search remains exact.
        let f = (approximate(&self.a) + approximate(&self.b) * approximate(&self.d).sqrt()).abs();
        let seed = if f.is_nan() { 0 } else { f.to_bits().min(max) };
        let mut lo = 0u64;
        let mut hi = max;
        let mut pair: Option<[Option<u64>; 2]> = None;
        match compare(seed) {
            Equal => pair = Some([Some(seed); 2]),
            Greater if seed == max => pair = Some([Some(max), None]),
            Greater => {
                let next = seed + 1;
                match compare(next) {
                    Less => pair = Some([Some(seed), Some(next)]),
                    Equal => pair = Some([Some(next); 2]),
                    Greater => lo = next,
                }
            }
            Less => {
                // Magnitude is nonnegative, so seed cannot be zero here.
                let prev = seed - 1;
                match compare(prev) {
                    Greater => pair = Some([Some(prev), Some(seed)]),
                    Equal => pair = Some([Some(prev); 2]),
                    Less => hi = prev,
                }
            }
        }
        let result = pair.unwrap_or_else(|| {
            if hi == max {
                match compare(max) {
                    Greater => return [Some(max), None],
                    Equal => return [Some(max); 2],
                    Less => {}
                }
            }
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                match compare(mid) {
                    Greater => lo = mid,
                    Less => hi = mid,
                    Equal => return [Some(mid); 2],
                }
            }
            [Some(lo), Some(hi)]
        }).map(|v| v.map(f64::from_bits));
        if negative {
            let flip = |x: f64| if x == 0. { 0. } else { -x };
            [result[1].map(flip), result[0].map(flip)]
        } else { result }
    }
}

impl Ord for Quad {
    fn cmp(&self, rhs: &Self) -> Ordering {
        let diff = self.a.sub(&rhs.a);
        if self.d == rhs.d {
            return sign_radical(&diff, &self.b.sub(&rhs.b), &self.d);
        }
        // Sign of A-B with A=diff+b*sqrt(d), B=e*sqrt(f).
        // Opposite signs settle the question without squaring. For like
        // signs, A²-B² is again in the FIRST field and exactly comparable.
        let sa = sign_radical(&diff, &self.b, &self.d);
        let sb = rhs.b.sign();
        if sb == Equal { return sa; }
        if sa != sb { return if sa == Greater || sb == Less { Greater } else { Less }; }
        let a = sq(&diff).add(&sq(&self.b).mul(&self.d)).sub(&sq(&rhs.b).mul(&rhs.d));
        let db = diff.mul(&self.b);
        let magnitude = sign_radical(&a, &db.add(&db), &self.d);
        if sa == Greater { magnitude } else { magnitude.reverse() }
    }
}
impl PartialOrd for Quad {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl PartialEq for Quad {
    fn eq(&self, other: &Self) -> bool { self.cmp(other) == Equal }
}
impl Eq for Quad {}

#[cfg(test)]
mod tests {
    use super::*;
    fn n(x: i64) -> Rat { Rat::from_i64(x) }
    fn r(x: i64, y: i64) -> Rat { n(x).div(&n(y)) }
    fn f(d: i64) -> QuadField { QuadField::new(n(d)).unwrap() }
    fn bits(q: &Quad) -> [Option<u64>; 2] { q.bracket().map(|p| p.map(f64::to_bits)) }

    #[test]
    fn exact_q_roots_collapse_even_if_not_binary64() {
        assert!(QuadField::new(n(-1)).is_err());
        for d in [n(0), n(1), n(4), r(1,9), r(25,49)] {
            let field = QuadField::new(d.clone()).unwrap();
            let z = field.sqrt();
            assert_eq!(z.as_rational().unwrap().mul(z.as_rational().unwrap()), d);
        }
        let f = QuadField::new(r(1,9)).unwrap();
        assert_eq!(f.sqrt().bracket(), r(1,3).bracket());
        // 1/3 + sqrt(1/9) has zero formal conjugate, but inverse is 3/2.
        let denominator = f.element(r(1,3), n(1));
        assert_eq!(f.rational(n(1)).div(&denominator).as_rational(), Some(&r(3,2)));
        assert_eq!(f.element(r(1,3), n(-1)).bracket(), [Some(0.);2]);
    }

    #[test]
    fn irrational_brackets_anchor_and_signed_conjugates() {
        let field = QuadField::new(r(3,8)).unwrap();
        assert_eq!(bits(&field.sqrt()), [Some(0x3fe3988e1409212e),Some(0x3fe3988e1409212f)]);
        let eta = field.element(r(2,5),r(-2,5));
        assert_eq!(bits(&eta), [Some(0x3fc3d8b64657cae8),Some(0x3fc3d8b64657cae9)]);
        assert_eq!(eta.mul(&eta), field.element(r(11,50),r(-8,25)));
        let root2 = f(2).element(n(1),n(-1));
        assert_eq!(bits(&root2), [Some(0xbfda827999fcef33),Some(0xbfda827999fcef32)]);
        let den = f(3).element(n(2),n(1));
        let inv = den.rational_like(n(1)).div(&den);
        assert_eq!(inv, f(3).element(n(2),n(-1)));
        assert_eq!(bits(&inv),[Some(0x3fd126145e9ecd56),Some(0x3fd126145e9ecd57)]);
    }

    #[test]
    fn arithmetic_identities_with_rational_and_irrational_operands() {
        let f = f(7);
        for a in -3..=3 { for b in -2..=2 {
            let x = f.element(r(a,3),r(b,5));
            for c in -2..=2 { for e in -2..=2 {
                let y = f.element(r(c,4),r(e,7));
                assert_eq!(x.add(&y).sub(&y),x);
                assert_eq!(x.mul(&y),y.mul(&x));
                if c != 0 || e != 0 {
                    assert_eq!(x.mul(&y).div(&y),x);
                }
            }}
        }}
    }

    #[test]
    fn cmp_respects_aliased_generators_and_unrelated_real_fields() {
        let two=f(2); let three=f(3); let eight=f(8);
        assert_eq!(eight.sqrt(),two.element(n(0),n(2)));
        assert_eq!(two.sqrt().add(&eight.sqrt()),two.element(n(0),n(3)));
        assert_eq!(eight.sqrt().div(&two.sqrt()).as_rational(),Some(&n(2)));
        let xs = [
            three.element(n(-2),n(-1)), // -3.732
            eight.element(n(0),n(-1)),  // -2.828
            two.element(n(1),n(-2)),    // -1.828
            three.element(n(-1),n(0)),  // -1
            two.element(n(1),n(-1)),    // -0.414
            eight.element(n(0),n(0)),
            three.element(n(2),n(-1)),  // 0.268
            two.element(n(-1),n(1)),    // 0.414
            three.element(n(-1),n(1)),  // 0.732
            two.rational(n(1)),
            two.sqrt(),
            three.sqrt(),
            eight.sqrt(),
            three.element(n(2),n(1)),
        ];
        for (i,x) in xs.iter().enumerate() {
            for (j,y) in xs.iter().enumerate() { assert_eq!(x.cmp(y),i.cmp(&j)); }
        }
    }

    #[test]
    fn tight_outward_endpoints_at_overflow_underflow_and_signed_zero() {
        let f=f(2);
        let tiny=Rat::from_f64(f64::from_bits(1));
        let max=Rat::from_f64(f64::MAX);
        let bmax=f64::MAX.to_bits(); let sign=1u64<<63;
        assert_eq!(bits(&f.element(max.clone(),tiny.clone())),[Some(bmax),None]);
        assert_eq!(bits(&f.element(n(0).sub(&max),n(0).sub(&tiny))),[None,Some(sign|bmax)]);
        assert_eq!(bits(&f.element(max.clone(),n(0).sub(&tiny))),[Some(bmax-1),Some(bmax)]);
        assert_eq!(bits(&f.element(n(0),tiny.clone())),[Some(1),Some(2)]);
        let half=tiny.div(&n(2));
        assert_eq!(bits(&f.element(n(0),half.clone())),[Some(0),Some(1)]);
        assert_eq!(bits(&f.element(n(0),n(0).sub(&half))),[Some(sign|1),Some(0)]);
        let one=1.0f64.to_bits();
        assert_eq!(bits(&f.element(n(1),tiny)),[Some(one),Some(one+1)]);
    }

    #[test]
    fn catastrophic_cancellation_uses_certified_neighbors_not_nearest_estimate() {
        // p²-2q²=1. Squaring the Pell unit repeatedly gives p,q whose
        // binary64 estimates cancel, but p-q*sqrt(2)=1/(p+q*sqrt(2))>0.
        let f=f(2); let mut p=n(3); let mut q=n(2);
        for _ in 0..5 {
            let v=p.mul(&q);
            let next=sq(&p).add(&n(2).mul(&sq(&q)));
            p=next; q=v.add(&v);
        }
        let z=f.element(p.clone(),n(0).sub(&q));
        let inv=f.rational(n(1)).div(&f.element(p.clone(),q.clone()));
        assert_eq!(z,inv);
        assert_eq!(z.sign(),Greater);
        let [low,high]=z.bracket().map(Option::unwrap);
        assert!(low>0.);
        assert_eq!(low.to_bits()+1,high.to_bits());
        // For k tiny positive, z ? k iff (p-k)² ? 2q².
        let sign_at=|k:f64| sq(&p.sub(&Rat::from_f64(k))).cmp(&sq(&q).mul(&n(2)));
        assert_eq!(sign_at(low),Greater);
        assert_eq!(sign_at(high),Less);
    }
}
