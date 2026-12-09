//! Distinct real operating points of a rational polynomial of degree at most
//! three on a closed interval. A root is a *rank* in a square-free polynomial,
//! not a floating-point estimate. This keeps tangencies, multiple operating
//! points within one display ulp, and exact ties across different equations.
//! The zero polynomial denotes an entire interval, not an empty root list.
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;
use std::sync::Arc;

type Poly = Vec<Rat>; // Ascending coefficients, no trailing zero.
fn n(x: i64) -> Rat { Rat::from_i64(x) }
fn trim(mut p: Poly) -> Poly {
    while p.last().map(Rat::sign) == Some(Ordering::Equal) { p.pop(); }
    p
}
fn eval(p: &[Rat], x: &Rat) -> Rat {
    p.iter().rev().fold(n(0), |y, c| y.mul(x).add(c))
}
fn derivative(p: &[Rat]) -> Poly {
    p.iter().enumerate().skip(1).map(|(k,c)| c.mul(&n(k as i64))).collect()
}
fn product(p: &[Rat], q: &[Rat]) -> Poly {
    if p.is_empty() || q.is_empty() { return vec![]; }
    let mut v = vec![n(0); p.len() + q.len() - 1];
    for (i,a) in p.iter().enumerate() {
        for (j,b) in q.iter().enumerate() { v[i+j] = v[i+j].add(&a.mul(b)); }
    }
    v
}
fn div_rem(mut p: Poly, q: &[Rat]) -> (Poly, Poly) {
    debug_assert!(!q.is_empty());
    if p.len() < q.len() { return (vec![], p); }
    let mut quotient = vec![n(0); p.len() - q.len() + 1];
    while p.len() >= q.len() {
        let shift = p.len() - q.len();
        let s = p.last().unwrap().div(q.last().unwrap());
        for (k,c) in q.iter().enumerate() { p[shift+k] = p[shift+k].sub(&s.mul(c)); }
        quotient[shift] = s;
        p = trim(p);
    }
    (quotient, p)
}
fn monic(p: Poly) -> Poly {
    let last = p.last().expect("monic polynomial must be nonzero");
    p.iter().map(|c| c.div(last)).collect()
}
// Normalize only by a positive factor; monic normalization here would reverse
// the sign of a negative-leading member and change its Sturm variations.
fn positive_normalize(p: Poly) -> Poly {
    let Some(last) = p.last() else { return p; };
    let scale = if last.sign() == Ordering::Less { n(0).sub(last) } else { last.clone() };
    p.iter().map(|c| c.div(&scale)).collect()
}
fn square_free(p: &[Rat]) -> Poly {
    let (mut a, mut b) = (p.to_vec(), derivative(p));
    while !b.is_empty() {
        let r = div_rem(a, &b).1;
        (a, b) = (b, r);
    }
    let (q,r) = div_rem(p.to_vec(), &a);
    debug_assert!(r.is_empty());
    monic(q)
}
fn signed_remainders(p: &[Rat], second: Poly) -> Vec<Poly> {
    let mut seq = vec![p.to_vec()];
    if !second.is_empty() {
        seq.push(positive_normalize(second));
        loop {
            let k = seq.len();
            let r = div_rem(seq[k-2].clone(), &seq[k-1]).1;
            if r.is_empty() { break; }
            seq.push(positive_normalize(r.iter().map(|c| n(0).sub(c)).collect()));
        }
    }
    seq
}
fn variations(signs: impl IntoIterator<Item=Ordering>) -> usize {
    let (mut v, mut previous) = (0, Ordering::Equal);
    for sign in signs {
        if sign == Ordering::Equal { continue; }
        v += usize::from(previous != Ordering::Equal && sign != previous);
        previous = sign;
    }
    v
}
fn infinity(seq: &[Poly], positive: bool) -> usize {
    variations(seq.iter().map(|p| {
        let sign = p.last().unwrap().sign();
        if !positive && p.len() % 2 == 0 { sign.reverse() } else { sign }
    }))
}

#[derive(Clone,Debug)]
struct Family {
    sturm: Vec<Poly>,
    d1: Poly,
    d2: Poly,
    neg: usize,
    count: usize,
}
impl Family {
    fn new(p: &[Rat]) -> Self {
        let sf = square_free(p);
        let d1 = derivative(&sf);
        let d2 = derivative(&d1);
        let sturm = signed_remainders(&sf, d1.clone());
        let neg = infinity(&sturm, false);
        let count = neg - infinity(&sturm, true);
        Self { sturm, d1, d2, neg, count }
    }
    fn p(&self) -> &[Rat] { &self.sturm[0] }
    // At an exact root the zero leading entry is omitted: ordinary square-free
    // Sturm variations are right-continuous, so 'le' really includes the point.
    fn compare_from_signs(&self, rank: usize, signs: &[Ordering]) -> Ordering {
        let le = self.neg - variations(signs.iter().copied());
        match (rank+1).cmp(&le) {
            Ordering::Equal if signs[0] != Ordering::Equal => Ordering::Less,
            other => other,
        }
    }
    fn compare_rat(&self, rank: usize, x: &Rat) -> Ordering {
        let signs: Vec<_> = self.sturm.iter().map(|p| eval(p,x).sign()).collect();
        self.compare_from_signs(rank, &signs)
    }
    // T(q) = sum_{p(t)=0, t real} sign(q(t)). The Cauchy index of p'q/p
    // yields this signed count even when q shares one or more roots with p.
    fn tarski(&self, q: &[Rat]) -> i32 {
        let second = div_rem(product(&self.d1,q), self.p()).1;
        let seq = signed_remainders(self.p(), second);
        infinity(&seq,false) as i32 - infinity(&seq,true) as i32
    }
    fn sign_at(&self, rank: usize, q: &[Rat]) -> Ordering {
        let r = div_rem(q.to_vec(), self.p()).1;
        if r.is_empty() { return Ordering::Equal; }
        if r.len() == 1 { return r[0].sign(); }
        let total = self.tarski(&r);
        if self.count == 1 { return total.cmp(&0); }
        let rd = product(&r, &self.d1);
        let alternating = self.tarski(&rd);
        let value = match self.count {
            // For a monic quadratic, signs of p' at the two roots are (-,+).
            2 => if rank == 0 { (total-alternating)/2 } else { (total+alternating)/2 },
            3 => {
                // Signs of p' are (+,-,+). The inflection = mean of the
                // three distinct roots, so p'' is negative at the first
                // and positive at the third. Its sign at the middle cancels.
                if rank == 1 { (total-alternating)/2 } else {
                    let outer_sum = (total+alternating)/2;
                    let outer_diff = (self.tarski(&product(&r,&self.d2)) +
                                      self.tarski(&product(&rd,&self.d2)))/2;
                    if rank == 0 { (outer_sum-outer_diff)/2 } else { (outer_sum+outer_diff)/2 }
                }
            }
            _ => unreachable!("rank belongs to a nonempty cubic real-root set"),
        };
        debug_assert!((-1..=1).contains(&value));
        value.cmp(&0)
    }
}

#[derive(Clone,Debug)]
pub(crate) struct Root {
    family: Arc<Family>,
    rank: usize, // among all distinct real roots, not just those in the window
    domain: [Rat;2],
    rational: Option<Rat>,
    multiplicity: usize,
}
impl Root {
    pub(crate) fn multiplicity(&self) -> usize { self.multiplicity }
    pub(crate) fn cmp_rat(&self, x: &Rat) -> Ordering {
        if let Some(r) = &self.rational { return r.cmp(x); }
        if x < &self.domain[0] { return Ordering::Greater; }
        if x > &self.domain[1] { return Ordering::Less; }
        self.family.compare_rat(self.rank, x)
    }
    /// No tolerance, precision escalation, or displayed-endpoint comparison.
    pub(crate) fn cmp_root(&self, other: &Root) -> Ordering {
        if self.family.p() == other.family.p() { return self.rank.cmp(&other.rank); }
        if let Some(r) = &other.rational { return self.cmp_rat(r); }
        if let Some(r) = &self.rational { return other.cmp_rat(r).reverse(); }
        if self.domain[1] < other.domain[0] { return Ordering::Less; }
        if self.domain[0] > other.domain[1] { return Ordering::Greater; }
        let signs: Vec<_> = self.family.sturm.iter().map(|p| other.family.sign_at(other.rank,p)).collect();
        self.family.compare_from_signs(self.rank, &signs)
    }
    /// The two tight directed binary64 bounds; equality certifies exact
    /// representability. Overflow on either side is None; never return infinity.
    pub(crate) fn bracket(&self) -> [Option<f64>;2] {
        if let Some(r) = &self.rational { return r.bracket(); }
        // A contiguous monotone finite-float index with only one signed zero.
        let max = f64::MAX.to_bits();
        let key = |x:f64| if x < 0.0 { max - (-x).to_bits() } else { max + x.abs().to_bits() };
        let val = |k:u64| if k < max { -f64::from_bits(max-k) } else { f64::from_bits(k-max) };
        let mut lo = self.domain[0].bracket()[0].map_or(0,key);
        let mut hi = self.domain[1].bracket()[1].map_or(2*max,key);
        match self.cmp_rat(&Rat::from_f64(val(lo))) {
            Ordering::Less => return [None,Some(val(lo))],
            Ordering::Equal => return [Some(val(lo));2],
            Ordering::Greater => {}
        }
        match self.cmp_rat(&Rat::from_f64(val(hi))) {
            Ordering::Greater => return [Some(val(hi)),None],
            Ordering::Equal => return [Some(val(hi));2],
            Ordering::Less => {}
        }
        while hi-lo>1 {
            let mid = lo+(hi-lo)/2;
            let x = val(mid);
            match self.cmp_rat(&Rat::from_f64(x)) {
                Ordering::Less => hi=mid,
                Ordering::Greater => lo=mid,
                Ordering::Equal => return [Some(x);2],
            }
        }
        [Some(val(lo)),Some(val(hi))]
    }
}

#[derive(Clone,Debug)]
pub(crate) enum Roots { All, Finite(Vec<Root>) }

/// Real roots with multiplicity, sorted and clipped to an inclusive rational
/// current window. Coefficients are [constant, linear, quadratic, cubic].
pub(crate) fn closed_roots(coeff: [Rat;4], lo: &Rat, hi: &Rat) -> Result<Roots,&'static str> {
    if lo > hi { return Err("reversed closed cubic-root domain"); }
    let p = trim(Vec::from(coeff));
    if p.is_empty() { return Ok(Roots::All); }
    if p.len() == 1 { return Ok(Roots::Finite(vec![])); }
    let family = Arc::new(Family::new(&p));
    let mut roots = vec![];
    for rank in 0..family.count {
        let left = family.compare_rat(rank,lo);
        let right = family.compare_rat(rank,hi);
        if left == Ordering::Less || right == Ordering::Greater { continue; }
        let rational = if left == Ordering::Equal { Some(lo.clone()) }
                       else if right == Ordering::Equal { Some(hi.clone()) }
                       else if family.p().len() == 2 { Some(n(0).sub(&family.p()[0])) }
                       else { None };
        let mut multiplicity = 1;
        if p.len() != family.p().len() {
            let mut deriv = derivative(&p);
            while family.sign_at(rank,&deriv) == Ordering::Equal {
                multiplicity += 1;
                deriv = derivative(&deriv);
            }
        }
        roots.push(Root { family: family.clone(), rank, domain: [lo.clone(),hi.clone()], rational, multiplicity });
    }
    Ok(Roots::Finite(roots))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering::{Equal,Greater,Less};
    fn ints(v:[i64;4]) -> [Rat;4] { v.map(n) }
    fn coeff(p:Poly) -> [Rat;4] { std::array::from_fn(|i|p.get(i).cloned().unwrap_or_else(||n(0))) }
    fn factor(r:&Rat) -> Poly { vec![n(0).sub(r),n(1)] }
    fn finite(c:[Rat;4],lo:&Rat,hi:&Rat) -> Vec<Root> {
        match closed_roots(c,lo,hi).unwrap() { Roots::Finite(z)=>z, Roots::All=>panic!("unexpected identity") }
    }

    #[test]
    fn domain_constants_and_rational_triple_root() {
        assert!(closed_roots(ints([0;4]), &n(2), &n(1)).is_err());
        assert!(matches!(closed_roots(ints([0;4]), &n(3), &n(3)), Ok(Roots::All)));
        assert!(finite(ints([1,0,0,0]), &n(-10), &n(10)).is_empty());
        assert!(finite(ints([1,0,1,0]), &n(-10), &n(10)).is_empty());
        let third=n(1).div(&n(3));
        // (3x-1)^3; changing the signs of all coefficients changes no roots.
        for sense in [-1,1] {
            let c=[-1,9,-27,27].map(|k|n(sense*k));
            let z=finite(c.clone(),&third,&third);
            assert_eq!(z.len(),1);
            assert_eq!(z[0].multiplicity(),3);
            assert_eq!(z[0].bracket(),third.bracket());
            assert_eq!(z[0].cmp_rat(&third),Equal);
            let broad=finite(c,&n(0),&n(1));
            assert_eq!(broad[0].cmp_root(&z[0]),Equal);
        }
    }

    #[test]
    fn closed_counts_distinct_ranks_and_multiplicities_match_factored_oracle() {
        let mut checks=0;
        for a in -3..=3 { for b in a..=3 { for c in b..=3 {
            let p=coeff(product(&product(&factor(&n(a)),&factor(&n(b))),&factor(&n(c))));
            for (l,h) in [(-3,3),(-2,1),(0,0),(1,3),(3,4),(4,5)] {
                let candidates=[a,b,c];
                let mut expect:Vec<_>=candidates.into_iter().filter(|r|l<=*r&&*r<=h).collect();
                expect.dedup();
                let z=finite(p.clone(),&n(l),&n(h));
                assert_eq!(z.len(),expect.len(),"{a} {b} {c}: {l} {h}");
                for (t,k) in z.iter().zip(expect) {
                    assert_eq!(t.cmp_rat(&n(k)),Equal);
                    assert_eq!(t.multiplicity(),candidates.iter().filter(|&&r|r==k).count());
                    for trial in -4..=4 { assert_eq!(t.cmp_rat(&n(trial)),k.cmp(&trial)); }
                }
                checks+=1;
            }
        }}}
        assert_eq!(checks,504);
    }

    #[test]
    fn exact_algebraic_comparisons_across_shared_factors() {
        let two=vec![n(-2),n(0),n(1)]; // x²-2
        let three=vec![n(-3),n(0),n(1)];
        let p=finite(coeff(product(&two,&factor(&n(-1)))), &n(-4),&n(4)); // -sqrt2,-1,sqrt2
        let q=finite(coeff(product(&two,&factor(&n(3)))), &n(-4),&n(4)); // -sqrt2,sqrt2,3
        let r=finite(coeff(product(&three,&factor(&n(0)))), &n(-4),&n(4)); // -sqrt3,0,sqrt3
        let doubled=finite(ints([-2,5,-4,1]), &n(-4),&n(4)); // (x-1)^2(x-2)
        let linear=finite(ints([-1,1,0,0]), &n(-4),&n(4));
        assert_eq!(doubled[0].cmp_root(&linear[0]),Equal);
        assert_eq!(doubled[0].multiplicity(),2);
        let ranked: Vec<_>=vec![(&r[0],0),(&p[0],1),(&q[0],1),(&p[1],2),(&r[1],3),
                               (&doubled[0],4),(&p[2],5),(&q[1],5),(&r[2],6),(&doubled[1],7),(&q[2],8)];
        for &(u,i) in &ranked { for &(v,j) in &ranked { assert_eq!(u.cmp_root(v),i.cmp(&j)); } }
    }

    #[test]
    fn nonrational_roots_in_one_binary64_gap_are_not_equal() {
        let one=n(1);
        let e=Rat::from_f64(2f64.powi(-65));
        let near=|k:i64| finite([one.sub(&n(k).mul(&e).mul(&e)),n(-2),one.clone(),n(0)], &one,&n(2));
        let (a,b)=(near(2),near(3));
        assert_eq!((a.len(),b.len()),(1,1));
        let bracket=[Some(1.),Some(f64::from_bits(1f64.to_bits()+1))];
        assert_eq!(a[0].bracket(),bracket);
        assert_eq!(b[0].bracket(),bracket);
        assert_eq!(a[0].cmp_root(&b[0]),Less);
        assert_eq!(b[0].cmp_root(&a[0]),Greater);
        assert_eq!(a[0].cmp_rat(&one),Greater);
        assert_eq!(a[0].cmp_rat(&one.add(&e.mul(&n(3)).div(&n(2)))),Less);
    }

    #[test]
    fn unrepresentable_and_overflowing_roots_use_directed_brackets() {
        let positive=finite(ints([-2,0,0,1]), &n(1),&n(2));
        let negative=finite(ints([2,0,0,1]), &n(-2),&n(-1));
        let [Some(a),Some(b)]=positive[0].bracket() else {panic!()};
        assert_eq!(a.to_bits()+1,b.to_bits());
        assert!(eval(&ints([-2,0,0,1]),&Rat::from_f64(a)).sign()==Less);
        assert!(eval(&ints([-2,0,0,1]),&Rat::from_f64(b)).sign()==Greater);
        assert_eq!(negative[0].bracket(),[Some(-b),Some(-a)]);

        // Rational domains may extend beyond f64 even if input records do not.
        // x³ has an irrational cube-root after taking ±2*M³ as its target.
        let m=Rat::from_f64(f64::MAX);
        let m2=m.mul(&n(2));
        let huge=m.mul(&m).mul(&m).mul(&n(2));
        let r=finite([n(0).sub(&huge),n(0),n(0),n(1)],&m,&m2);
        assert_eq!(r[0].bracket(),[Some(f64::MAX),None]);
        let r=finite([huge,n(0),n(0),n(1)],&n(0).sub(&m2),&n(0).sub(&m));
        assert_eq!(r[0].bracket(),[None,Some(-f64::MAX)]);
        let sub=Rat::from_f64(f64::from_bits(1));
        let small=sub.mul(&sub).mul(&sub).div(&n(2));
        let r=finite([n(0).sub(&small),n(0),n(0),n(1)],&n(0),&sub);
        assert_eq!(r[0].bracket(),[Some(0.),Some(f64::from_bits(1))]);
    }

    #[test]
    fn sign_determination_at_each_root_including_vanishing_derivatives() {
        for vals in [[-2,0,2],[-1,2,7],[-8,-3,5]] {
            let p=product(&product(&factor(&n(vals[0])),&factor(&n(vals[1]))),&factor(&n(vals[2])));
            let f=Family::new(&p);
            for a in -2..=2 { for b in -2..=2 { for c in -1..=1 {
                let q=trim(vec![n(a),n(b),n(c)]);
                for (k,&v) in vals.iter().enumerate() {
                    assert_eq!(f.sign_at(k,&q),eval(&q,&n(v)).sign());
                }
            }}}
        }
    }
}
