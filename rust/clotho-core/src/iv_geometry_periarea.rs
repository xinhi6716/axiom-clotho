//! Two-anchor, same-sign I(D) = s D (a + b D), a,b >= 0.
//!
//! At one aligned voltage/branch knot this is an optional shape hypothesis:
//! magnitudes at two training diameters determine one mixture. It does not
//! identify where physical current flows. An incompatible pair is not clipped.

/// Positive number represented as m * 2^e, 1 <= m < 2. Fit coefficients and
/// intermediates need a wider exponent than f64 even for finite predictions.
#[derive(Copy, Clone, Debug, PartialEq)]
struct Scaled { m: f64, e: i32 }

fn unpack(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let field = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1_u64 << 52) - 1);
    if field == 0 { (fraction, -1074) } else { ((1_u64 << 52) | fraction, field - 1075) }
}

impl Scaled {
    // Each operation below supplies a mantissa in [0.5, 4).
    fn norm(m: f64, e: i32) -> Self {
        if m >= 2. { Self { m: m * 0.5, e: e + 1 } }
        else if m < 1. { Self { m: m * 2., e: e - 1 } }
        else { Self { m, e } }
    }
    fn new(x: f64) -> Self {
        let (m, e) = unpack(x);
        let top = 63 - m.leading_zeros() as i32;
        Self::norm(m as f64 * 2.0_f64.powi(-top), e + top)
    }
    fn mul(self, other: Self) -> Self { Self::norm(self.m * other.m, self.e + other.e) }
    fn div(self, other: Self) -> Self { Self::norm(self.m / other.m, self.e - other.e) }
    fn plus(self, other: Self) -> Self {
        let (a,b) = if self.e < other.e { (other,self) } else { (self,other) };
        let gap = a.e - b.e;
        if gap > 54 { a } else { Self::norm(a.m + b.m * 2.0_f64.powi(-gap), a.e) }
    }
    fn as_f64(self) -> Option<f64> {
        // Do not form 2^1024 or an unrepresentable 2^-1075 scale. A mantissa
        // strictly over one at e=-1075 rounds to the least subnormal.
        match self.e {
            -1075 if self.m > 1.0 => Some(f64::from_bits(1)),
            -1074..=-1023 => Some(self.m * f64::from_bits(1_u64 << (self.e + 1074))),
            -1022..=1023 => Some(self.m * f64::from_bits(((self.e + 1023) as u64) << 52)),
            _ => None,
        }
    }
}

// Three binary64 significands give at most 159 bits. The exact product lies
// between 2^-3222 and 2^3072. Align products on that fixed binary grid before
// subtracting. This preserves the cone membership sign even one ULP from an
// edge, unlike subtracting rounded ratios/logarithms or binary64 powers.
const ORIGIN: i32 = -3222;
const WORDS: usize = 99;
fn product(x: f64, y: f64, z: f64) -> [u64; WORDS] {
    let (a,e1) = unpack(x);
    let (b,e2) = unpack(y);
    let (c,e3) = unpack(z);
    let ab = u128::from(a) * u128::from(b);
    let low = (ab as u64 as u128) * u128::from(c);
    let high = (ab >> 64) * u128::from(c) + (low >> 64);
    let digits = [low as u64, high as u64, (high >> 64) as u64];
    let bit = (e1 + e2 + e3 - ORIGIN) as usize;
    let (j,k) = (bit / 64, bit % 64);
    let mut out = [0; WORDS];
    for (i, digit) in digits.into_iter().enumerate() {
        out[j+i] |= digit << k;
        if k != 0 && j+i+1 < WORDS { out[j+i+1] |= digit >> (64-k); }
    }
    out
}

/// None means a negative difference; Some(None) means exactly zero. Round
/// only after establishing the sign and cancelling leading bits exactly.
fn difference(x: &[u64;WORDS], y: &[u64;WORDS]) -> Option<Option<Scaled>> {
    let mut words = [0;WORDS];
    let mut borrow = false;
    for i in 0..WORDS {
        let (partial, b1) = x[i].overflowing_sub(y[i]);
        let (v, b2) = partial.overflowing_sub(u64::from(borrow));
        words[i] = v;
        borrow = b1 || b2;
    }
    if borrow { return None; }
    let Some(j) = words.iter().rposition(|v| *v != 0) else { return Some(None); };
    let top = 63 - words[j].leading_zeros() as i32;
    let mut leading = words[j] as f64 * 2.0_f64.powi(-top);
    if j > 0 { leading += words[j-1] as f64 * 2.0_f64.powi(-64-top); }
    Some(Some(Scaled::norm(leading, ORIGIN + 64*j as i32 + top)))
}

fn sum(a: Option<Scaled>, b: Option<Scaled>) -> Option<Scaled> {
    match (a,b) { (Some(x),Some(y)) => Some(x.plus(y)), _ => a.or(b) }
}

/// Fitted aggregate prediction coefficients. No individual device or target
/// rows are stored. Separate nonnegative shares preserve tiny components even
/// when subtracting the other component from one would return zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerimeterArea {
    reference_diameter: f64,
    reference_current: f64,
    perimeter: Option<Scaled>,
    area: Option<Scaled>,
}

/// Fit two ordered, positive nominal diameters at an exactly aligned knot.
/// Nonfinite inputs / invalid diameters are errors. Inconsistent signs, a
/// single zero, or a magnitude ratio outside [H/L,(H/L)^2] return Ok(None).
/// Two zeros give the unique all-zero curve. Cone boundaries are included.
pub fn fit_perimeter_area(
    low_d: f64, low_i: f64, high_d: f64, high_i: f64,
) -> Result<Option<PerimeterArea>, String> {
    if !low_d.is_finite() || low_d <= 0. || !high_d.is_finite() || high_d <= low_d
        || !low_i.is_finite() || !high_i.is_finite() {
        return Err("Expected positive, strictly ordered finite diameters and finite signed currents".into());
    }
    let mut fit = PerimeterArea { reference_diameter: high_d, reference_current: high_i,
        perimeter: None, area: None };
    if low_i == 0. && high_i == 0. {
        fit.reference_current = 0.;
        return Ok(Some(fit));
    }
    if low_i == 0. || high_i == 0. || low_i.is_sign_negative() != high_i.is_sign_negative() {
        return Ok(None);
    }
    // At H, the linear and quadratic contributions have common denominator
    // |I_H| L (H-L). Their numerators telescope to that denominator.
    let mid = product(low_i.abs(), high_d, high_d);
    let Some(p) = difference(&mid, &product(high_i.abs(), low_d, low_d)) else { return Ok(None); };
    let Some(q) = difference(&product(high_i.abs(), low_d, high_d), &mid) else { return Ok(None); };
    let total = sum(p,q).ok_or("Unresolved positive mixture normalization")?;
    fit.perimeter = p.map(|x| x.div(total));
    fit.area = q.map(|x| x.div(total));
    Ok(Some(fit))
}

/// Evaluate high-current * [perimeter_share * r + area_share * r^2],
/// r = query_diameter / high_diameter. No target values are used. A finite
/// nonzero prediction too large to represent, or rounded to zero, is an error.
pub fn predict_perimeter_area(fit: &PerimeterArea, diameter: f64) -> Result<f64, String> {
    if !diameter.is_finite() || diameter <= 0. { return Err("Invalid query diameter".into()); }
    if diameter == fit.reference_diameter || fit.reference_current == 0. { return Ok(fit.reference_current); }
    let r = Scaled::new(diameter).div(Scaled::new(fit.reference_diameter));
    let scaled = sum(fit.perimeter.map(|p| p.mul(r)), fit.area.map(|q| q.mul(r).mul(r)))
        .ok_or("Missing fitted geometry contributions")?;
    let result = scaled.mul(Scaled::new(fit.reference_current.abs())).as_f64()
        .ok_or("Nonzero perimeter-area prediction overflows or underflows to zero")?;
    Ok(result.copysign(fit.reference_current))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fitted(l:f64,u:f64,h:f64,v:f64) -> PerimeterArea { fit_perimeter_area(l,u,h,v).unwrap().unwrap() }
    fn close(x:f64,y:f64) { assert!((x/y - 1.).abs() <= 1.8e-15, "{x} versus {y}"); }

    #[test]
    fn recovers_both_anchors_interpolation_and_extrapolation_in_both_signs() {
        for s in [-1.,1.] {
            for (a,b) in [(1.,0.),(0.,1.),(1.,3.),(250.,0.25)] {
                let truth = |d:f64| s*d*(a+b*d);
                let fit = fitted(2.,truth(2.),8.,truth(8.));
                for d in [0.5,2.,4.,6.,8.,32.] { close(predict_perimeter_area(&fit,d).unwrap(),truth(d)); }
            }
        }
    }

    #[test]
    fn rejects_outside_each_cone_facet_to_one_ulp() {
        let l=3.; let h=6.;
        for (v,want) in [(f64::from_bits(6f64.to_bits()-1),false),(6.,true),
                          (12.,true),(f64::from_bits(12f64.to_bits()+1),false)] {
            for s in [-1.,1.] { assert_eq!(fit_perimeter_area(l,3.*s,h,v*s).unwrap().is_some(),want); }
        }
        let n=(1_u64<<52) as f64;
        // Rounded (n+2)/(n+1) equals (n+1)/n, but true cross-products differ by one.
        assert_eq!((n+2.)/(n+1.),(n+1.)/n);
        assert!(fit_perimeter_area(n,n+1.,n+1.,n+2.).unwrap().is_none());
        assert!(fit_perimeter_area(n+1.,n,n+2.,n+1.).unwrap().is_some());
    }

    #[test]
    fn zero_and_invalid_inputs_are_not_extrapolated_or_clipped() {
        let zero = fitted(1.,0.,2.,-0.);
        assert_eq!(predict_perimeter_area(&zero,f64::MAX).unwrap().to_bits(),0);
        for (u,v) in [(1.,0.),(-0.,1.),(1.,-3.),(-1.,3.)] {
            assert!(fit_perimeter_area(1.,u,2.,v).unwrap().is_none());
        }
        for (l,h,u,v) in [(0.,2.,0.,0.),(1.,1.,1.,4.),(2.,1.,0.,0.),(1.,2.,f64::NAN,0.),
                           (1.,f64::INFINITY,1.,1.),(1.,2.,1.,f64::NEG_INFINITY)] {
            assert!(fit_perimeter_area(l,u,h,v).is_err());
        }
        for d in [0.,-1.,f64::NAN,f64::INFINITY] { assert!(predict_perimeter_area(&zero,d).is_err()); }
    }

    #[test]
    fn extreme_scales_avoid_premature_overflow_or_underflow() {
        let tiny=f64::from_bits(1);
        for (l,h) in [(tiny,f64::MAX),(tiny,tiny*2.),(f64::MAX/2.,f64::MAX)] {
            let m=fitted(l,-l,h,-h);
            for d in [tiny,l,1.,h] { close(predict_perimeter_area(&m,d).unwrap(),-d); }
        }
        let large=2.0_f64.powi(480);
        let small=2.0_f64.powi(-480);
        // Squared anchors are finite, but individual triple products overflow/underflow normally.
        let sq=fitted(small,small*small,large,large*large);
        close(predict_perimeter_area(&sq,1.).unwrap(),1.);
        assert!(predict_perimeter_area(&sq,tiny).is_err());
        assert!(predict_perimeter_area(&sq,f64::MAX).is_err());
    }

    #[test]
    fn encoded_tiny_shares_still_contribute_at_extreme_finite_query() {
        let fit = fitted(2.0_f64.powi(-500),2.0_f64.powi(-1000),2.0_f64.powi(500),2.0_f64.powi(501));
        close(predict_perimeter_area(&fit,2.0_f64.powi(-500)).unwrap(),2.0_f64.powi(-1000));
        close(predict_perimeter_area(&fit,1.).unwrap(),3.*2.0_f64.powi(-500));
    }
}
