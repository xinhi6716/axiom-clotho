//! Compatibility of a signed perimeter coefficient with a constant printed-edge
//! offset: b = a * delta. For a rectangle with uniform current density, offsetting
//! every side by delta gives (w+2 delta)(h+2 delta)=A+delta P+4 delta^2.
//! These checks use the area and perimeter coefficients only; even compatibility
//! at every supplied bias does not identify the mechanism or validate the intercept.
//! Inputs are independent closed real intervals with finite binary64 endpoints.
//! Correlated coefficient or metrology errors may make the inferred support too wide.

use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetInterval {
    pub lo: f64,
    pub hi: f64,
}

impl OffsetInterval {
    fn valid(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetConstraint {
    /// Current per unit area; e.g. A/µm².
    pub area: OffsetInterval,
    /// Current per unit perimeter; e.g. A/µm, with delta in µm.
    pub perimeter: OffsetInterval,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetCheck {
    /// An outward-rounded enclosure of the full product; None at a lower/upper
    /// endpoint denotes overflow toward negative/positive infinity respectively.
    pub product_lo: Option<f64>,
    pub product_hi: Option<f64>,
    /// None iff the two closed real sets are disjoint (compared exactly); when
    /// present the finite reported endpoints enclose their exact intersection.
    pub overlap: Option<OffsetInterval>,
}

// Finite binary64 product without a rounded intermediate. A product of two
// significands takes at most 106 bits, even when its f64 result is 0 or infinity.
#[derive(Clone, Copy)]
struct Product {
    negative: bool,
    bits: u128,
    exponent: i32,
    nearest: f64,
}

fn decompose(x: f64) -> (u64, i32) {
    let b = x.to_bits();
    let e = ((b >> 52) & 2047) as i32;
    let m = b & ((1_u64 << 52) - 1);
    if e == 0 { (m, -1074) } else { (m | (1_u64 << 52), e - 1075) }
}

fn product(x: f64, y: f64) -> Product {
    let (mx, ex) = decompose(x);
    let (my, ey) = decompose(y);
    let bits = u128::from(mx) * u128::from(my);
    Product {
        negative: bits != 0 && x.is_sign_negative() != y.is_sign_negative(),
        bits,
        exponent: ex + ey,
        nearest: x * y,
    }
}

impl Product {
    fn cmp(self, b: Self) -> Ordering {
        if self.negative != b.negative {
            return if self.negative { Ordering::Less } else { Ordering::Greater };
        }
        let magnitude = if self.bits == 0 || b.bits == 0 {
            self.bits.cmp(&b.bits)
        } else {
            // Compare leading-bit positions first. If equal, left-align the
            // two significands, retaining every bit and never shifting by 128.
            let l = self.bits.leading_zeros();
            let r = b.bits.leading_zeros();
            (self.exponent - l as i32).cmp(&(b.exponent - r as i32))
                .then_with(|| (self.bits << l).cmp(&(b.bits << r)))
        };
        if self.negative { magnitude.reverse() } else { magnitude }
    }

    fn outward(self, above: bool) -> Option<f64> {
        let f = self.nearest;
        if !f.is_finite() {
            return match (self.negative, above) {
                (true, true) => Some(-f64::MAX),
                (false, false) => Some(f64::MAX),
                _ => None,
            };
        }
        let rel = product(f, 1.).cmp(self);
        if (above && rel != Ordering::Less) || (!above && rel != Ordering::Greater) {
            return Some(if f == 0. { 0. } else { f });
        }
        let next = if f == 0. {
            if above { f64::from_bits(1) } else { -f64::from_bits(1) }
        } else if above == (f > 0.) {
            f64::from_bits(f.to_bits() + 1)
        } else {
            f64::from_bits(f.to_bits() - 1)
        };
        next.is_finite().then_some(next)
    }
}

/// Evaluate the full rectangle [a]×[delta], not only the two same-index
/// products. No division by an area coefficient (possibly zero) is required.
pub fn audit_offset(c: OffsetConstraint, delta: OffsetInterval) -> Result<OffsetCheck, String> {
    if !c.area.valid() || !c.perimeter.valid() || !delta.valid() {
        return Err("Expected finite ordered area, perimeter and offset intervals".into());
    }
    let mut lo = product(c.area.lo, delta.lo);
    let mut hi = lo;
    for a in [c.area.lo, c.area.hi] {
        for d in [delta.lo, delta.hi] {
            let x = product(a, d);
            if x.cmp(lo).is_lt() { lo = x; }
            if x.cmp(hi).is_gt() { hi = x; }
        }
    }
    let b_lo = product(c.perimeter.lo, 1.);
    let b_hi = product(c.perimeter.hi, 1.);
    let left = if lo.cmp(b_lo).is_lt() { b_lo } else { lo };
    let right = if hi.cmp(b_hi).is_gt() { b_hi } else { hi };
    let overlap = if left.cmp(right).is_gt() { None } else {
        // The intersection lies inside the finite perimeter interval.
        Some(OffsetInterval {
            lo: left.outward(false).ok_or("Nonfinite lower intersection")?,
            hi: right.outward(true).ok_or("Nonfinite upper intersection")?,
        })
    };
    Ok(OffsetCheck { product_lo: lo.outward(false), product_hi: hi.outward(true), overlap })
}

/// An exact closed-support endpoint. The ratio is descriptive; do not round
/// its quotient before testing for overlap. Denominators are strictly positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetRatio {
    pub numerator: f64,
    pub denominator: f64,
}

impl OffsetRatio {
    fn new(n: f64, d: f64) -> Self {
        if n == 0. { return Self { numerator: 0., denominator: 1. }; }
        if d < 0. { Self { numerator: -n, denominator: -d } }
        else { Self { numerator: n, denominator: d } }
    }

    fn cmp(self, b: Self) -> Ordering {
        product(self.numerator, b.denominator).cmp(product(b.numerator, self.denominator))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetRange {
    pub lo: OffsetRatio,
    pub hi: OffsetRatio,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedOffset {
    /// The union of these two closed ranges is the allowed shared offset.
    /// Zero may be in both; a gap between them is real and must not be filled.
    pub nonpositive: Option<OffsetRange>,
    pub nonnegative: Option<OffsetRange>,
}

// Intersect with k*delta <= rhs. Zero slope is an ordinary constant inequality;
// nonzero slopes introduce symbolic ratio bounds whose order is decided exactly.
fn tighten(range: &mut OffsetRange, k: f64, rhs: f64) -> bool {
    if k == 0. { return rhs >= 0.; }
    let bound = OffsetRatio::new(rhs, k);
    if k > 0. && bound.cmp(range.hi).is_lt() { range.hi = bound; }
    if k < 0. && bound.cmp(range.lo).is_gt() { range.lo = bound; }
    !range.lo.cmp(range.hi).is_gt()
}

fn side(rows: &[OffsetConstraint], d: OffsetInterval, positive: bool) -> Option<OffsetRange> {
    let (l, h) = if positive { (d.lo.max(0.), d.hi) } else { (d.lo, d.hi.min(0.)) };
    if l > h { return None; }
    let mut range = OffsetRange { lo: OffsetRatio::new(l, 1.), hi: OffsetRatio::new(h, 1.) };
    for c in rows {
        let (a, b) = if positive { (c.area.lo, c.area.hi) } else { (c.area.hi, c.area.lo) };
        // [a*delta,b*delta] intersects [b_lo,b_hi], with the order of
        // area endpoints reversed on the nonpositive half-line.
        if !tighten(&mut range, a, c.perimeter.hi) || !tighten(&mut range, -b, -c.perimeter.lo) {
            return None;
        }
    }
    Some(range)
}

/// Each bias can have its own a and b within its supplied independent box,
/// but the fabricated offset delta must be the same real number for every
/// bias. Exact rational endpoints; linear time, constant additional storage.
/// Compatibility is an existential parameter check, not a confidence interval.
pub fn shared_offset(rows: &[OffsetConstraint], delta: OffsetInterval) -> Result<SharedOffset, String> {
    if rows.is_empty() || !delta.valid() || rows.iter().any(|r| !r.area.valid() || !r.perimeter.valid()) {
        return Err("Expected at least one valid coefficient box and a finite offset interval".into());
    }
    Ok(SharedOffset { nonpositive: side(rows, delta, false), nonnegative: side(rows, delta, true) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iv(lo:f64,hi:f64)->OffsetInterval { OffsetInterval{lo,hi} }
    fn row(a:f64,b:f64,x:f64,y:f64)->OffsetConstraint { OffsetConstraint{area:iv(a,b),perimeter:iv(x,y)} }
    fn same(a: OffsetRatio, n:f64,d:f64){assert_eq!(a.cmp(OffsetRatio::new(n,d)),Ordering::Equal);}

    #[test]
    fn checks_all_signed_corners_and_includes_touching_boundaries() {
        let o = audit_offset(row(-3.,2.,6.,8.),iv(-2.,4.)).unwrap();
        assert_eq!((o.product_lo,o.product_hi,o.overlap),(Some(-12.),Some(8.),Some(iv(6.,8.))));
        let touch = audit_offset(row(-3.,2.,8.,8.),iv(-2.,4.)).unwrap();
        assert_eq!(touch.overlap,Some(iv(8.,8.)));
        let miss = audit_offset(row(-3.,2.,9.,9.),iv(-2.,4.)).unwrap();
        assert_eq!(miss.overlap,None);
    }

    #[test]
    fn exact_comparison_rejects_hidden_ulp_gap_and_nonzero_underflow() {
        let p = f64::from_bits(1.0f64.to_bits()+1);
        let rounded = p*p;
        // (1+2^-52)^2 = 1+2^-51+2^-104. Nearest multiplication rounds DOWN.
        let o = audit_offset(row(p,p,rounded,rounded),iv(p,p)).unwrap();
        assert_eq!(o.overlap,None);
        assert_eq!(o.product_lo,Some(rounded));
        assert_eq!(o.product_hi,Some(f64::from_bits(rounded.to_bits()+1)));
        let tiny = f64::from_bits(1);
        let o = audit_offset(row(tiny,tiny,0.,0.),iv(tiny,tiny)).unwrap();
        assert_eq!((o.product_lo,o.product_hi,o.overlap),(Some(0.),Some(tiny),None));
        let o = audit_offset(row(-tiny,-tiny,0.,0.),iv(tiny,tiny)).unwrap();
        assert_eq!((o.product_lo,o.product_hi,o.overlap),(Some(-tiny),Some(0.),None));
    }

    #[test]
    fn true_overflow_does_not_become_a_false_equal_to_max() {
        let o = audit_offset(row(f64::MAX,f64::MAX,f64::MAX,f64::MAX),iv(2.,2.)).unwrap();
        assert_eq!((o.product_lo,o.product_hi,o.overlap),(Some(f64::MAX),None,None));
        let o = audit_offset(row(-f64::MAX,-f64::MAX,-f64::MAX,-f64::MAX),iv(2.,2.)).unwrap();
        assert_eq!((o.product_lo,o.product_hi,o.overlap),(None,Some(-f64::MAX),None));
    }

    #[test]
    fn globally_constant_offset_can_fail_despite_each_bias_passing() {
        let c0=row(2.,2.,1.,1.);
        let c1=row(4.,4.,3.,3.);
        let d=iv(0.,1.);
        assert!(audit_offset(c0,d).unwrap().overlap.is_some());
        assert!(audit_offset(c1,d).unwrap().overlap.is_some());
        let s=shared_offset(&[c0,c1],d).unwrap();
        assert!(s.nonpositive.is_none() && s.nonnegative.is_none());
        let s=shared_offset(&[c0,row(-8.,-8.,-4.,-4.)],d).unwrap();
        let r=s.nonnegative.unwrap(); same(r.lo,1.,2.); same(r.hi,1.,2.);
    }

    #[test]
    fn signed_area_box_can_leave_two_disjoint_offset_components() {
        let s=shared_offset(&[row(-2.,2.,1.,2.)],iv(-3.,3.)).unwrap();
        let n=s.nonpositive.unwrap();let p=s.nonnegative.unwrap();
        same(n.lo,-3.,1.);same(n.hi,-1.,2.);same(p.lo,1.,2.);same(p.hi,3.,1.);
        let s=shared_offset(&[row(-0.,0.,0.,0.)],iv(-3.,3.)).unwrap();
        same(s.nonpositive.unwrap().lo,-3.,1.);
        same(s.nonnegative.unwrap().hi,3.,1.);
        let impossible=shared_offset(&[row(0.,0.,1.,2.)],iv(-3.,3.)).unwrap();
        assert!(impossible.nonpositive.is_none() && impossible.nonnegative.is_none());
    }

    #[test]
    fn single_bias_closed_form_and_two_sided_solver_agree_on_small_box_grid() {
        let mut n=0;
        for a0 in -2..=2 { for a1 in a0..=2 { for b0 in -2..=2 { for b1 in b0..=2 {
            for d0 in -2..=2 { for d1 in d0..=2 {
                let c=row(a0 as f64,a1 as f64,b0 as f64,b1 as f64);
                let d=iv(d0 as f64,d1 as f64);
                let s=shared_offset(&[c],d).unwrap();
                assert_eq!(s.nonpositive.is_some() || s.nonnegative.is_some(),
                    audit_offset(c,d).unwrap().overlap.is_some());
                n+=1;
            }}
        }}}}
        assert_eq!(n,3375);
    }

    #[test]
    fn invalid_boxes_and_empty_multi_bias_requests_are_errors() {
        let z=row(0.,0.,0.,0.);
        assert!(shared_offset(&[],iv(0.,1.)).is_err());
        for c in [row(2.,1.,0.,1.),row(0.,f64::INFINITY,0.,1.),row(0.,1.,f64::NAN,1.)] {
            assert!(audit_offset(c,iv(-1.,1.)).is_err());
            assert!(shared_offset(&[c],iv(-1.,1.)).is_err());
        }
        assert!(audit_offset(z,iv(1.,-1.)).is_err());
    }
}
