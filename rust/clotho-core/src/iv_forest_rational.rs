//! Exact signed rational algebra for de-embedding hard conductance bounds.
//! Binary64 observations are dyadic inputs, not approximate solver parameters.
//! Store a reduced integer fraction, including after midpoint subdivision.
use crate::iv_affine_coupon_projection::Z;
use std::cmp::Ordering;

fn uint(n: u128) -> Z { Z::new(false, vec![n as u64, (n >> 64) as u64]) }
fn zero(z: &Z) -> bool { z.magnitude_words().is_empty() }
fn one(z: &Z) -> bool { z.magnitude_words() == [1] }
fn neg(z: &Z) -> bool { z.cmp(&Z::default()) == Ordering::Less }
fn abs(z: &Z) -> Z { if neg(z) { z.negated() } else { z.clone() } }
fn small(z: &Z) -> Option<u128> {
    match z.magnitude_words() {
        [] => Some(0),
        [a] => Some(u128::from(*a)),
        [a,b] => Some(u128::from(*a) | (u128::from(*b) << 64)),
        _ => None,
    }
}
fn bits(z: &Z) -> usize {
    let w = z.magnitude_words();
    w.last().map_or(0, |hi| 64 * w.len() - hi.leading_zeros() as usize)
}
fn tz(z: &Z) -> usize {
    z.magnitude_words().iter().enumerate().find(|(_, w)| **w != 0)
        .map(|(i, w)| 64*i + w.trailing_zeros() as usize).expect("zero has no trailing-one bit")
}
fn shift_left(z: &Z, n: usize) -> Z {
    if n == 0 || zero(z) { return z.clone(); }
    let (w, r) = (n / 64, n % 64);
    let mut v = vec![0u64; w + z.magnitude_words().len() + usize::from(r != 0)];
    for (j, &x) in z.magnitude_words().iter().enumerate() {
        v[w+j] |= x << r;
        if r != 0 { v[w+j+1] |= x >> (64-r); }
    }
    Z::new(neg(z), v)
}
fn shift_right(z: &Z, n: usize) -> Z {
    if n == 0 || zero(z) { return z.clone(); }
    let (w,r) = (n / 64, n % 64);
    let a = z.magnitude_words();
    if w >= a.len() { return Z::default(); }
    let v = (w..a.len()).map(|i| {
        let x = a[i] >> r;
        if r != 0 && i+1 < a.len() { x | (a[i+1] << (64-r)) } else { x }
    }).collect();
    Z::new(neg(z),v)
}

// Euclidean division on positive magnitudes. The large branch consumes one
// quotient bit per iteration; nothing iterates once per unit of the dividend.
fn divrem(n: &Z, d: &Z) -> (Z,Z) {
    debug_assert!(!neg(n) && !neg(d) && !zero(d));
    if one(d) { return (n.clone(),Z::default()); }
    if let (Some(n),Some(d)) = (small(n),small(d)) { return (uint(n/d),uint(n%d)); }
    if n.cmp(d) == Ordering::Less { return (Z::default(),n.clone()); }
    let shift = bits(n)-bits(d);
    let mut q = vec![0; shift/64+1];
    let mut rem = n.clone();
    let mut part = shift_left(d,shift);
    for k in (0..=shift).rev() {
        if rem.cmp(&part) != Ordering::Less {
            q[k/64] |= 1u64 << (k%64);
            rem=rem.sub(&part);
            if zero(&rem) { break; }
        }
        if k != 0 { part=shift_right(&part,1); }
    }
    (Z::new(false,q),rem)
}

fn odd_gcd(a: &Z, b: &Z) -> Z {
    // Common powers of two have already been removed by the caller.
    let mut x = shift_right(&abs(a),tz(a));
    let mut y = shift_right(b,tz(b));
    loop {
        if one(&x) || one(&y) { return uint(1); }
        if let (Some(mut a),Some(mut b)) = (small(&x),small(&y)) {
            while b != 0 { (a,b)=(b,a%b); }
            return uint(a);
        }
        match x.cmp(&y) {
            Ordering::Equal => return x,
            Ordering::Less => std::mem::swap(&mut x,&mut y),
            Ordering::Greater => {}
        }
        x=x.sub(&y);
        x=shift_right(&x,tz(&x));
    }
}
fn divide_exact(n: &Z, g: &Z) -> Z {
    let (q,r) = divrem(&abs(n),g);
    debug_assert!(zero(&r));
    if neg(n) { q.negated() } else { q }
}

// Exact square root only. Strip powers of two first, so binary64
// extremes do not trigger general multiprecision iteration for powers of two.
// Integer Newton descends from an upper bound and stops at floor(sqrt(n)).
fn exact_root(n: &Z) -> Option<Z> {
    if neg(n) { return None; }
    if zero(n) { return Some(n.clone()); }
    let k = tz(n);
    if k % 2 != 0 { return None; }
    let odd = shift_right(n, k);
    if odd.magnitude_words()[0] & 7 != 1 { return None; }
    if one(&odd) { return Some(shift_left(&uint(1), k / 2)); }
    let mut x = shift_left(&uint(1), (bits(&odd) + 1) / 2);
    loop {
        let (q, _) = divrem(&odd, &x);
        let next = shift_right(&x.add(&q), 1);
        if next.cmp(&x) != Ordering::Less {
            return (x.mul(&x).cmp(&odd) == Ordering::Equal)
                .then(|| shift_left(&x, k / 2));
        }
        x = next;
    }
}

#[derive(Clone,Debug)]
pub(crate) struct Rat { n: Z, d: Z }

impl Rat {
    fn normalized(mut n: Z, mut d: Z) -> Self {
        assert!(!zero(&d),"zero rational denominator");
        if zero(&n) { return Self{n,d:uint(1)}; }
        if neg(&d) { n=n.negated(); d=d.negated(); }
        if !one(&d) {
            let s=tz(&n).min(tz(&d));
            if s!=0 { n=shift_right(&n,s); d=shift_right(&d,s); }
            if !one(&d) && !one(&n) {
                let g=odd_gcd(&n,&d);
                if !one(&g) { n=divide_exact(&n,&g); d=divide_exact(&d,&g); }
            }
        }
        Self{n,d}
    }

    pub(crate) fn from_i64(a: i64) -> Self {
        let n=uint(u128::from(a.unsigned_abs()));
        Self{n:if a<0 {n.negated()} else {n},d:uint(1)}
    }

    /// Every finite IEEE binary64 input, including subnormals and either zero.
    pub(crate) fn from_f64(a: f64) -> Self {
        assert!(a.is_finite(),"nonfinite rational input");
        let b=a.to_bits();
        let e=((b>>52)&2047) as i32;
        let m=(b&((1u64<<52)-1)) | (u64::from(e!=0)<<52);
        if m==0 { return Self::from_i64(0); }
        let trailing=m.trailing_zeros();
        let e=(if e==0 {-1074} else {e-1075}) + trailing as i32;
        let n=uint(u128::from(m>>trailing));
        let n=if b>>63!=0 {n.negated()} else {n};
        if e>=0 { Self{n:shift_left(&n,e as usize), d:uint(1)} }
        else { Self{n,d:shift_left(&uint(1),(-e) as usize)} }
    }

    fn plus(&self, b: &Self, subtract: bool) -> Self {
        if zero(&b.n) { return self.clone(); }
        let bn=if subtract { b.n.negated() } else { b.n.clone() };
        if zero(&self.n) {return Self{n:bn,d:b.d.clone()};}
        if self.d.cmp(&b.d)==Ordering::Equal {
            return Self::normalized(self.n.add(&bn),self.d.clone());
        }
        Self::normalized(self.n.mul(&b.d).add(&bn.mul(&self.d)),self.d.mul(&b.d))
    }
    pub(crate) fn add(&self,b:&Self)->Self {self.plus(b,false)}
    pub(crate) fn sub(&self,b:&Self)->Self {self.plus(b,true)}
    pub(crate) fn mul(&self,b:&Self)->Self {
        Self::normalized(self.n.mul(&b.n),self.d.mul(&b.d))
    }
    pub(crate) fn div(&self,b:&Self)->Self {
        assert!(!zero(&b.n),"division by zero rational");
        Self::normalized(self.n.mul(&b.d),self.d.mul(&b.n))
    }

    pub(crate) fn sign(&self) -> Ordering { self.n.cmp(&Z::default()) }

    /// Nonnegative rational square root, iff the fraction is a perfect
    /// square in Q. The stored numerator and denominator are coprime.
    pub(crate) fn sqrt_exact(&self) -> Option<Self> {
        Some(Self { n: exact_root(&self.n)?, d: exact_root(&self.d)? })
    }

    /// Exact adjacent binary64 endpoints. None means outward overflow on
    /// that side only. Unlike a nearest float, equal endpoints prove exact
    /// representability. Zero is canonicalized to +0.
    pub(crate) fn bracket(&self)->[Option<f64>;2] {
        if zero(&self.n) { return [Some(0.0);2]; }
        let n=abs(&self.n);
        let den=&self.d;
        let mut k=bits(&n) as i64-bits(den) as i64;
        let c=if k>=0 { n.cmp(&shift_left(den,k as usize)) }
              else { shift_left(&n,(-k) as usize).cmp(den) };
        if c==Ordering::Less { k-=1; }
        let plus=if k>1023 {
            [Some(f64::MAX),None]
        } else if k< -1074 {
            [Some(0.0),Some(f64::from_bits(1))]
        } else {
            let e=(k-52).max(-1074);
            let (q,r)=if e<0 { divrem(&shift_left(&n,(-e) as usize),den) }
                      else { divrem(&n,&shift_left(den,e as usize)) };
            let m=small(&q).expect("binary64 significand fits u64") as u64;
            let b=if k< -1022 {m} else { (((k+1023) as u64)<<52) | (m-(1u64<<52)) };
            let lo=f64::from_bits(b);
            if zero(&r) {[Some(lo);2]}
            else if lo==f64::MAX {[Some(lo),None]}
            else {[Some(lo),Some(f64::from_bits(b+1))]}
        };
        if neg(&self.n) {
            let minus=|x:f64| if x==0.0 {0.0} else {-x};
            [plus[1].map(minus),plus[0].map(minus)]
        } else { plus }
    }
}

impl Ord for Rat {
    fn cmp(&self,b:&Self)->Ordering {
        if self.d.cmp(&b.d)==Ordering::Equal { self.n.cmp(&b.n) }
        else {self.n.mul(&b.d).cmp(&b.n.mul(&self.d))}
    }
}
impl PartialOrd for Rat { fn partial_cmp(&self,b:&Self)->Option<Ordering>{Some(self.cmp(b))} }
impl PartialEq for Rat { fn eq(&self,b:&Self)->bool{self.n.cmp(&b.n)==Ordering::Equal&&self.d.cmp(&b.d)==Ordering::Equal} }
impl Eq for Rat {}

#[cfg(test)]
mod tests {
    use super::*;
    fn f(x:f64)->Rat { Rat::from_f64(x) }
    fn q(x:i64,y:i64)->Rat { Rat::from_i64(x).div(&Rat::from_i64(y)) }
    #[test]
    fn both_signs_including_subnormal_high_bits_round_trip() {
        let mut bits=vec![0,1,2,3,6,1<<51,(1<<52)-1,1<<52,(1<<52)+1,
            1.0f64.to_bits()-1,1.0f64.to_bits(),1.0f64.to_bits()+1,f64::MAX.to_bits()];
        let mut rng=0xa74c_f01e_2398_651d_u64;
        for _ in 0..256 {
            rng^=rng<<13; rng^=rng>>7; rng^=rng<<17;
            bits.push(rng%(f64::MAX.to_bits()+1));
        }
        for b in bits {
            for sign in [0,1u64<<63] {
                let x=f64::from_bits(b|sign);
                assert_eq!(f(x).bracket(),[Some(x);2],"{x:?}");
            }
        }
        assert_eq!(f(f64::from_bits(1<<51)).mul(&Rat::from_i64(2)),f(f64::MIN_POSITIVE));
        assert_eq!(Rat::from_i64(i64::MIN),f(-2.0_f64.powi(63)));
    }

    #[test]
    fn shared_rational_factors_cancel_before_future_subdivision() {
        // 2^257 - 1 is odd and spans several machine words.
        let two=f(2.); let big=f(2.0f64.powi(257)).sub(&f(1.));
        let a=big.mul(&q(-35,18)); let b=big.mul(&q(21,30));
        let c=a.div(&b);
        assert_eq!(c,q(-25,9));
        assert_eq!(small(&c.n),Some(25));
        assert_eq!(small(&c.d),Some(9));
        let mut lo=Rat::from_i64(0);
        let hi=q(1,3);
        for depth in 1..=128 {
            lo=lo.add(&hi).div(&two);
            assert_eq!(lo.add(&hi.sub(&lo)),hi);
            assert!(bits(&lo.d)<=depth+2);
        }
        let sub=q(1,3).sub(&q(2,6));
        assert!(zero(&sub.n) && one(&sub.d));
    }

    #[test]
    fn brackets_compare_to_integer_reference_not_rounded_operands() {
        // All of |n/d| here are in [1/41,43]; the exact reference cross
        // products of the 53-bit significand and d fit in u128.
        for n in 1_u64..=43 {for d in 1_u64..=41 {
            let r=q(n as i64,d as i64);
            let [lo,hi]=r.bracket().map(Option::unwrap);
            let compare=|x:f64| {
                let b=x.to_bits();
                let m=(b&((1<<52)-1))|(1<<52);
                let e=1075-(b>>52);
                (u128::from(m)*u128::from(d)).cmp(&(u128::from(n)<<e))
            };
            if lo==hi { assert_eq!(compare(lo),Ordering::Equal); }
            else {
                assert_eq!(lo.to_bits()+1,hi.to_bits());
                assert_eq!(compare(lo),Ordering::Less);
                assert_eq!(compare(hi),Ordering::Greater);
            }
            assert_eq!(q(-(n as i64),d as i64).bracket(),[Some(-hi),Some(-lo)]);
        }}
    }

    #[test]
    fn rational_square_test_is_exact_across_integer_limbs() {
        for a in 0..20 { for b in 1..20 {
            let x = q(a,b);
            assert_eq!(x.mul(&x).sqrt_exact(), Some(x));
        }}
        assert_eq!(q(1,9).sqrt_exact(), Some(q(1,3)));
        for x in [q(-1,9), q(3,8), q(1,17), q(17,9)] {
            assert_eq!(x.sqrt_exact(), None);
        }
        let x = f(2.0f64.powi(180)).add(&q(17,9));
        let sq = x.mul(&x);
        assert_eq!(sq.sqrt_exact(), Some(x));
        assert_eq!(sq.add(&q(1,81)).sqrt_exact(), None);
        let tiny = f(f64::from_bits(1));
        assert_eq!(tiny.mul(&tiny).sqrt_exact(), Some(tiny));
    }

    #[test]
    fn both_sides_of_binary64_range_and_near_pole_are_distinct() {
        let sub=f(f64::from_bits(1));
        let half=sub.div(&f(2.));
        assert_eq!(half.bracket(),[Some(0.),Some(f64::from_bits(1))]);
        assert_eq!(f(0.).sub(&half).bracket(),[Some(-f64::from_bits(1)),Some(0.)]);
        assert_eq!(sub.sub(&half).add(&half),sub);
        let max=f(f64::MAX);
        let over=max.add(&sub);
        assert_eq!(over.bracket(),[Some(f64::MAX),None]);
        assert_eq!(f(0.).sub(&over).bracket(),[None,Some(-f64::MAX)]);
        let below=max.sub(&sub);
        assert_eq!(below.bracket(),[Some(f64::from_bits(f64::MAX.to_bits()-1)),Some(f64::MAX)]);
        let prev=f(f64::from_bits(1.0f64.to_bits()-1));
        let huge=prev.div(&f(1.).sub(&prev));
        assert_eq!(huge,Rat::from_i64((1i64<<53)-1));
        assert_eq!(huge.div(&f(1.).add(&huge)),prev);
        assert_eq!(f(1.).div(&sub).bracket(),[Some(f64::MAX),None]);
    }
}
