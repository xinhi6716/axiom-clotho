//! Outer current contrast for a paired coupon read within one frozen cell.
//! A common additive current offset cancels from the read difference; the
//! current bounds and any differential measurement residue do not cancel.

use std::cmp::Ordering;

/// Closed nuisance bounds specified before seeing either read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContrastNuisance {
    /// One shared, dimensionless gain; both endpoints must be finite and > 0.
    pub gain: [f64; 2],
    /// Additive error on the difference, in measured amperes, after gain.
    /// Supply the whole differential uncertainty, not the tolerance of one
    /// read. For two independent per-read errors in [-e,+e], use [-2e,2e].
    /// None on a wing means no certified bound on that side.
    pub residue_a: [Option<f64>; 2],
}

fn valid([lo, hi]: [Option<f64>; 2]) -> bool {
    lo.map_or(true, f64::is_finite)
        && hi.map_or(true, f64::is_finite)
        && !matches!((lo, hi), (Some(x), Some(y)) if x > y)
}

/// Evaluate `g * (I_active - I_reference) + differential_residue` in amperes.
/// The inputs must refer to the same parameter cell, orientation and read
/// convention; do not subtract convex hulls pooled across different cells.
/// This is the tight outward binary64 enclosure of the supplied input box.
/// Dependencies not represented by those intervals can make it conservative.
///
/// No bound on a *common additive meter offset* is needed. This is not a
/// correction for an independent offset, lead resistance, or drift. Such
/// effects belong in the per-read forward model or a justified differential
/// error bound. Exact ties stay closed; None on an input wing propagates
/// only to the corresponding output wing. Finite overflow uses MAX on the
/// representable side and None on the side with no finite enclosure.
pub fn coupon_contrast(
    active_a: [Option<f64>; 2],
    reference_a: [Option<f64>; 2],
    nuisance: ContrastNuisance,
) -> Result<[Option<f64>; 2], String> {
    let [glo, ghi] = nuisance.gain;
    if !(glo.is_finite() && ghi.is_finite() && glo > 0.0 && glo <= ghi) {
        return Err("contrast gain must be finite, ordered and strictly positive".into());
    }
    if !(valid(active_a) && valid(reference_a) && valid(nuisance.residue_a)) {
        return Err("contrast current and residue wings must be finite when supplied and ordered".into());
    }

    let wing = |k: usize| {
        let (x, y, z) = (active_a[k]?, reference_a[1-k]?, nuisance.residue_a[k]?);
        // g is strictly positive. x-y need not fit in a float for this sign test.
        let upper = k == 1;
        let g = if (x >= y) == upper { ghi } else { glo };
        endpoint(g, x, y, z, upper)
    };
    Ok([wing(0), wing(1)])
}

// Products of two finite binary64 numbers lie on the 2^-2148 lattice.
// The magnitude of either signed subtotal of gx - gy + z is < 2^2050:
// 66 limbs cover exponents -2148..=2075, including all carries. No
// intermediate difference, product or sum is rounded to binary64.
const BASE: i32 = -2148;
type Limbs = [u64; 66];
const FRAC: u64 = (1u64 << 52) - 1;

fn parts(x: f64) -> (bool, u64, i32) {
    let b = x.to_bits();
    let e = ((b >> 52) & 2047) as i32;
    let m = (b & FRAC) | (u64::from(e != 0) << 52);
    (b >> 63 != 0, m, e.max(1) - 1075)
}

fn add_word(dst: &mut Limbs, mut i: usize, mut x: u64) {
    while x != 0 {
        let (s, c) = dst[i].overflowing_add(x);
        dst[i] = s;
        x = u64::from(c);
        i += 1;
    }
}

fn add_term(dst: &mut Limbs, mant: u128, exp: i32) {
    let shift = (exp - BASE) as usize;
    let (i, r) = (shift / 64, shift % 64);
    let (a, b) = (mant as u64, (mant >> 64) as u64);
    if r == 0 {
        add_word(dst, i, a);
        add_word(dst, i + 1, b);
    } else {
        add_word(dst, i, a << r);
        add_word(dst, i + 1, (a >> (64-r)) | (b << r));
        add_word(dst, i + 2, b >> (64-r));
    }
}

fn endpoint(g: f64, x: f64, y: f64, z: f64, upper: bool) -> Option<f64> {
    // This also preserves a singleton zero contrast under arbitrarily large
    // common gain without needing to form g*x.
    if x == y {
        return Some(if z == 0.0 { 0.0 } else { z });
    }
    let (_, gm, ge) = parts(g);
    let mut pos: Limbs = [0; 66];
    let mut neg: Limbs = [0; 66];
    for (v, subtract) in [(x,false),(y,true)] {
        let (sign, m, e) = parts(v);
        let dst = if sign ^ subtract { &mut neg } else { &mut pos };
        add_term(dst, u128::from(gm) * u128::from(m), ge + e);
    }
    let (sign, m, e) = parts(z);
    add_term(if sign { &mut neg } else { &mut pos }, u128::from(m), e);
    let sign = match pos.iter().rev().cmp(neg.iter().rev()) {
        Ordering::Equal => return Some(0.0),
        Ordering::Less => {
            std::mem::swap(&mut pos, &mut neg);
            true
        }
        Ordering::Greater => false,
    };
    let mut borrow = false;
    for (a, &b) in pos.iter_mut().zip(&neg) {
        let (s, c1) = a.overflowing_sub(b);
        let (s, c2) = s.overflowing_sub(u64::from(borrow));
        *a = s;
        borrow = c1 || c2;
    }
    debug_assert!(!borrow);
    let toward_larger_mag = upper != sign;
    let u = round_magnitude(&pos, toward_larger_mag)?;
    Some(if sign && u != 0.0 { -u } else { u })
}

// Called with nonzero magnitude. Extract the floor significand and a sticky
// bit; advance iff an outward upper wing really needs the adjacent float.
fn round_magnitude(v: &Limbs, up: bool) -> Option<f64> {
    let i = v.iter().rposition(|&w| w != 0).unwrap();
    let e = BASE + (i * 64 + 63 - v[i].leading_zeros() as usize) as i32;
    if e > 1023 {
        return (!up).then_some(f64::MAX);
    }
    let shift = ((e - 52).max(-1074) - BASE) as usize;
    let (i, r) = (shift / 64, shift % 64);
    let q = (v[i] >> r) | if r == 0 { 0 } else { v[i+1] << (64-r) };
    let sticky = v[..i].iter().any(|&w| w != 0) || (v[i] & ((1u64 << r) - 1)) != 0;
    let bits = if e < -1022 {
        q
    } else {
        (((e + 1023) as u64) << 52) | (q & FRAC)
    };
    let rounded = f64::from_bits(bits + u64::from(up && sticky));
    rounded.is_finite().then_some(rounded)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(v: f64) -> [Option<f64>; 2] { [Some(v); 2] }
    fn band(l: f64, h: f64) -> [Option<f64>; 2] { [Some(l), Some(h)] }
    fn n(g: [f64; 2], r: [Option<f64>; 2]) -> ContrastNuisance {
        ContrastNuisance { gain:g, residue_a:r }
    }

    #[test]
    fn common_is_not_independent() {
        let nuisance = n([0.5, 2.0], band(-0.25,0.25));
        assert_eq!(coupon_contrast(p(100.), p(99.), nuisance).unwrap(), band(0.25,2.25));
        assert_eq!(coupon_contrast(p(-99.),p(-100.),nuisance).unwrap(),band(0.25,2.25));
        assert_eq!(coupon_contrast(p(8.), p(8.), nuisance).unwrap(),band(-0.25,0.25));
        assert_eq!(coupon_contrast(band(7.,9.),band(7.,9.),nuisance).unwrap(),band(-4.25,4.25));
    }

    #[test]
    fn missing_is_directional_and_all_inputs_are_validated() {
        let r = n([1.,2.], [None,Some(3.)]);
        assert_eq!(coupon_contrast([None,Some(5.)],band(2.,3.),r).unwrap(),[None,Some(9.)]);
        assert_eq!(coupon_contrast(p(3.),[None,Some(4.)],n([1.,3.],p(0.))).unwrap(),[Some(-3.),None]);
        assert_eq!(coupon_contrast([None,None],p(0.),n([1.,3.],p(0.))).unwrap(),[None,None]);
        for g in [[0.,1.],[-1.,1.],[2.,1.],[1.,f64::INFINITY],[f64::NAN,1.]] {
            assert!(coupon_contrast([None,None],p(0.),n(g,p(0.))).is_err());
        }
        for v in [p(f64::NAN), [None,Some(f64::INFINITY)],band(2.,1.)] {
            assert!(coupon_contrast(v,[None,None],r).is_err());
            assert!(coupon_contrast([None,None],v,r).is_err());
            assert!(coupon_contrast([None,None],p(0.),n([1.,1.],v)).is_err());
        }
    }

    #[test]
    fn cancellation_overflow_and_underflow_are_tight() {
        let max = f64::MAX;
        let tiny = f64::from_bits(1);
        let point = |g,x,y,z| coupon_contrast(p(x),p(y),n([g;2],p(z))).unwrap();
        assert_eq!(point(0.5,max,-max,0.),p(max));
        assert_eq!(point(2.,max,0.,-max),p(max));
        assert_eq!(point(max,max,max,tiny),p(tiny));
        assert_eq!(point(2.,max,0.,max),[Some(max),None]);
        assert_eq!(point(1.,max,-tiny,0.),[Some(max),None]);
        assert_eq!(point(1.,-max,tiny,0.),[None,Some(-max)]);
        assert_eq!(point(tiny,tiny,0.,0.),band(0.,tiny));
        assert_eq!(point(tiny,0.,tiny,0.),band(-tiny,0.));
        assert_eq!(point(0.5,tiny,0.,1.),band(1.,f64::from_bits(1f64.to_bits()+1)));
        assert_eq!(point(0.5,0.,tiny,1.),band(f64::from_bits(1f64.to_bits()-1),1.));
        let mn = f64::MIN_POSITIVE;
        assert_eq!(point(0.5,tiny,0.,f64::from_bits(mn.to_bits()-1)),band(f64::from_bits(mn.to_bits()-1),mn));
        assert_eq!(point(1.,-0.,0.,-0.).map(|x|x.unwrap().to_bits()), [0,0]);
    }

    #[test]
    fn brute_dyadic_corner_oracle() {
        // Integer fixed-point reference, independent of threshold/gain choice.
        // x,y have unit 1/4 A, g is in eighths, z in units 1/32 A.
        let boxes = [(-8,-3),(-5,2),(-3,-3),(-2,3),(0,0),(0,6),(1,1),(2,7),(6,11)];
        let gains = [(1,1),(1,3),(2,8),(3,4),(5,12),(8,8)];
        let residues = [(-7,-2),(-4,4),(0,0),(2,5)];
        for &(a,b) in &boxes { for &(c,d) in &boxes { for &(g,h) in &gains { for &(r,s) in &residues {
            let mut lo = i32::MAX;
            let mut hi = i32::MIN;
            for x in [a,b] { for y in [c,d] { for k in [g,h] { for z in [r,s] {
                let value = k*(x-y)+z;
                lo = lo.min(value); hi = hi.max(value);
            }}}}
            let result = coupon_contrast(band(a as f64/4.,b as f64/4.),band(c as f64/4.,d as f64/4.),
                n([g as f64/8.,h as f64/8.],band(r as f64/32.,s as f64/32.))).unwrap();
            assert_eq!(result,band(lo as f64/32.,hi as f64/32.));
        }}}}
    }
}
