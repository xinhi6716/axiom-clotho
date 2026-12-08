//! Exact positive ratio endpoints for a single shared binary64 scale.
use std::cmp::Ordering;

/// Represents the real quotient of two positive finite binary64 operands,
/// without ever rounding the quotient to a binary64 value.
#[derive(Clone, Copy, Debug)]
pub struct ScaleRatio {
    numerator: f64,
    denominator: f64,
}

impl ScaleRatio {
    pub fn new(n: f64, d: f64) -> Result<Self, String> {
        if !n.is_finite() || n <= 0.0 || !d.is_finite() || d <= 0.0 {
            return Err("Scale ratio requires two finite, strictly positive operands".into());
        }
        Ok(Self { numerator: n, denominator: d })
    }

    pub fn numerator(self) -> f64 { self.numerator }
    pub fn denominator(self) -> f64 { self.denominator }
}

fn dyadic(x: f64) -> (u64, i32) {
    let raw = x.to_bits();
    let exponent = ((raw >> 52) & 0x7ff) as i32;
    let fraction = raw & ((1 << 52) - 1);
    if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1 << 52), exponent - 1075)
    }
}

// Each operand has at most 53 significand bits. Align the high bit of
// the at-most-106-bit product at bit 127; adjust its exponent by the
// opposite shift. Lexicographic order now equals real numerical order.
fn normalized_product(a: f64, b: f64) -> (i32, u128) {
    let (m, e) = dyadic(a);
    let (n, f) = dyadic(b);
    let p = u128::from(m) * u128::from(n);
    let shift = p.leading_zeros();
    (e + f - shift as i32, p << shift)
}

impl Ord for ScaleRatio {
    fn cmp(&self, other: &Self) -> Ordering {
        normalized_product(self.numerator, other.denominator)
            .cmp(&normalized_product(other.numerator, self.denominator))
    }
}

impl PartialOrd for ScaleRatio {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}

impl PartialEq for ScaleRatio {
    fn eq(&self, other: &Self) -> bool { self.cmp(other) == Ordering::Equal }
}

impl Eq for ScaleRatio {}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(n: f64, d: f64) -> ScaleRatio { ScaleRatio::new(n, d).unwrap() }

    #[test]
    fn validates_and_preserves_operands() {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, -1.0] {
            assert!(ScaleRatio::new(x, 1.0).is_err());
            assert!(ScaleRatio::new(1.0, x).is_err());
        }
        let v = r(4.0, f64::from_bits(1));
        assert_eq!(v.numerator().to_bits(), 4.0f64.to_bits());
        assert_eq!(v.denominator().to_bits(), 1);
    }

    #[test]
    fn equivalent_ratios_across_normal_subnormal_and_maximal_magnitude() {
        let q = f64::from_bits(1);
        assert_eq!(r(2.0, 4.0), r(q, 2.0*q));
        assert_eq!(r(2.0, 4.0), r(f64::MAX/2.0, f64::MAX));
        assert_eq!(r(3.0, 9.0), r(4.0, 12.0));
        assert_eq!(r(q, q).partial_cmp(&r(f64::MAX, f64::MAX)), Some(Ordering::Equal));
    }

    #[test]
    fn orders_even_when_floating_products_overflow_or_underflow() {
        let q = f64::from_bits(1);
        assert!(r(f64::MAX, f64::MAX/2.0) > r(f64::MAX/2.0, f64::MAX));
        assert!(r(q, 2.0*q) < r(2.0*q, 3.0*q));
        assert!(r(f64::MAX, q) > r(f64::MAX/2.0, q));
        assert!(r(q, f64::MAX) < r(q, f64::MAX/2.0));
    }

    #[test]
    fn resolves_one_integer_bit_in_near_equal_cross_products() {
        let a = (1u64 << 52) as f64;
        assert_eq!((a+1.0)/a, (a+2.0)/(a+1.0));
        // (a+1)^2 - a(a+2) = 1, atop a 105-bit cross product.
        assert!(r(a+1.0, a) > r(a+2.0, a+1.0));
        assert!(r(a, a+1.0) < r(a+1.0, a+2.0));
    }
}
