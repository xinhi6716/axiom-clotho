//! Signed, three-corner prediction under an additive area/perimeter law.
//! Cell order is (low,low), (low,high), (high,low), (high,high). A prediction
//! tests this structural hypothesis; matching it cannot identify an edge current.

use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FactorialPrediction {
    /// The single omitted cell, indexed in row-major order.
    pub held_cell: usize,
    /// Nearest binary64 to the exact signed contrast (ties to even).
    pub center_a: f64,
    /// Smallest binary64 at least the sum of supplied absolute error bounds
    /// plus the absolute rounding error of the nominal center. Thus the real
    /// interval center_a ± radius_a encloses all compatible additive outcomes.
    /// It is not a confidence interval. Round endpoints outward if rendering.
    pub radius_a: f64,
}

// With 2^-1074 as the unit, a finite binary64 has at most 2098 bits.
// 33 limbs suffice for three same-sign inputs and the final rounding residual.
#[derive(Clone)]
struct Units([u64; 33]);

impl Units {
    fn zero() -> Self { Self([0; 33]) }

    fn add_word(&mut self, mut i: usize, mut x: u64) {
        while x != 0 {
            let (limb, carry) = self.0[i].overflowing_add(x);
            self.0[i] = limb;
            x = carry as u64;
            i += 1;
        }
    }

    fn add_abs_float(&mut self, x: f64) {
        let bits = x.abs().to_bits();
        let exp = (bits >> 52) as usize;
        let significand = (bits & ((1u64 << 52) - 1)) | (u64::from(exp != 0) << 52);
        let shift = exp.saturating_sub(1);
        let (i, k) = (shift / 64, shift % 64);
        self.add_word(i, significand << k);
        if k != 0 { self.add_word(i + 1, significand >> (64-k)); }
    }

    fn cmp(&self, other: &Self) -> Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }

    fn abs_diff(mut self, mut other:Self) -> Self {
        if self.cmp(&other) == Ordering::Less { std::mem::swap(&mut self, &mut other); }
        let mut borrow = false;
        for (a,b) in self.0.iter_mut().zip(other.0) {
            let (d, b1) = a.overflowing_sub(b);
            let (d, b2) = d.overflowing_sub(u64::from(borrow));
            *a = d;
            borrow = b1 || b2;
        }
        debug_assert!(!borrow);
        self
    }

    fn round(&self, upward:bool) -> Result<f64,String> {
        let i = match self.0.iter().rposition(|x| *x != 0) { None => return Ok(0.), Some(i) => i };
        let top = i * 64 + 63 - self.0[i].leading_zeros() as usize;
        if top > 2097 { return Err("Factorial estimate exceeds finite binary64 range".into()); }
        let shift = top.saturating_sub(52);
        let (i, k) = (shift / 64, shift % 64);
        let sig = (self.0[i] >> k) | if k == 0 { 0 } else { self.0[i+1] << (64-k) };
        let floor = ((shift as u64) << 52) + sig;
        let bump = if shift == 0 { false } else {
            let bit = shift - 1;
            let idx = bit / 64;
            let mask = 1_u64 << (bit % 64);
            let half = self.0[idx] & mask != 0;
            let sticky = self.0[idx] & (mask-1) != 0 || self.0[..idx].iter().any(|&v|v!=0);
            if upward { half || sticky } else { half && (sticky || floor & 1 != 0) }
        };
        let value = f64::from_bits(floor + u64::from(bump));
        if value.is_finite() { Ok(value) } else { Err("Factorial estimate rounds outside finite binary64 range".into()) }
    }
}

/// Fit only three supplied, aligned corner currents; no held response, geometry
/// fabrication claim or target-derived correction is needed. For an omitted
/// corner h, the prediction is the sum of its two neighbors minus its diagonal
/// opposite. Each given absolute error is a deterministic bound, not an SD.
/// Arithmetic accounts for the full sign and exponent range of finite inputs.
pub fn predict_held_factorial_corner(
    currents:[Option<f64>;4], errors:[Option<f64>;4],
) -> Result<FactorialPrediction,String> {
    let mut missing = None;
    for i in 0..4 {
        match (currents[i],errors[i]) {
            (None,None) if missing.is_none() => missing=Some(i),
            (Some(current),Some(error)) if current.is_finite() && error.is_finite() && error>=0. => (),
            _ => return Err("Need exactly three finite current/error pairs and one omitted corner".into()),
        }
    }
    let held_cell = missing.ok_or("A held corner must not contain a training response")?;
    let mut pos=Units::zero();
    let mut neg=Units::zero();
    let mut uncertainty=Units::zero();
    for i in 0..4 {
        if let (Some(y),Some(e)) = (currents[i],errors[i]) {
            // The diagonally opposite cell is the only subtracted observation.
            let subtract=(i ^ held_cell)==3;
            if y.is_sign_negative() ^ subtract { neg.add_abs_float(y); } else { pos.add_abs_float(y); }
            uncertainty.add_abs_float(e);
        }
    }
    let sign = pos.cmp(&neg);
    let exact = pos.abs_diff(neg);
    let magnitude = exact.round(false)?;
    let center_a = if sign == Ordering::Less { -magnitude } else { magnitude };
    let mut rounded=Units::zero();
    rounded.add_abs_float(magnitude);
    let displacement=exact.abs_diff(rounded);
    for (i,v) in displacement.0.into_iter().enumerate() { uncertainty.add_word(i,v); }
    let radius_a=uncertainty.round(true)?;
    Ok(FactorialPrediction{held_cell,center_a,radius_a})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(all:[f64;4], errors:[f64;4], h:usize)->Result<FactorialPrediction,String>{
        let mut c=all.map(Some); let mut e=errors.map(Some);
        c[h]=None; e[h]=None;
        predict_held_factorial_corner(c,e)
    }

    #[test]
    fn each_corner_predicts_signed_values_including_zero() {
        let truth=[-1., 0., 3., 4.];
        let errs=[0.125,0.25,0.5,1.0];
        for h in 0..4 {
            let p=held(truth,errs,h).unwrap();
            assert_eq!(p,FactorialPrediction{held_cell:h,center_a:truth[h],radius_a:1.875-errs[h]});
        }
    }

    #[test]
    fn avoids_overflow_and_recovers_the_full_cancellation_residue() {
        let m=f64::MAX;let tiny=f64::from_bits(1);
        assert_eq!(held([m,m,m,0.],[0.;4],3).unwrap().center_a,m);
        for sign in [-1.,1.] {
            let p=held([sign*m,sign*tiny,sign*m,0.],[0.;4],3).unwrap();
            assert_eq!(p.center_a,sign*tiny); assert_eq!(p.radius_a,0.);
        }
        assert!(held([-m,m,m,0.],[0.;4],3).is_err());
        assert!(held([0.;4],[m,m,0.,0.],3).is_err());
    }

    #[test]
    fn rounds_center_once_and_preserves_its_displacement_in_radius() {
        let half=2f64.powi(-53);
        let tiny=f64::from_bits(1);
        let low=held([0.,1.,half,0.],[0.;4],3).unwrap();
        assert_eq!((low.center_a,low.radius_a),(1.,half));
        let hi=held([0.,f64::from_bits(1.0f64.to_bits()+1),half,0.],[0.;4],3).unwrap();
        assert_eq!(hi.center_a,f64::from_bits(1.0f64.to_bits()+2));
        assert_eq!(hi.radius_a,half);
        let bigger=held([0.,1.,half,0.],[tiny,0.,0.,0.],3).unwrap();
        assert_eq!(bigger.radius_a.to_bits(),half.to_bits()+1); // do not lose tiny
    }

    #[test]
    fn triangle_bounds_are_sharp_at_attainable_error_signs() {
        let mid=[5.,-2.,16.,9.]; let errs=[0.5,1.,2.,4.];
        for h in 0..4 {
            let p=held(mid,errs,h).unwrap();
            let mut attained=(false,false);
            for bits in 0..16 {
                let mut real=mid;
                for i in 0..4 {real[i]+=if bits & (1<<i)==0 {-errs[i]}else{errs[i]};}
                let y=held(real,[0.;4],h).unwrap().center_a;
                assert!((y-p.center_a).abs()<=p.radius_a);
                attained.0 |= y==p.center_a-p.radius_a; attained.1 |= y==p.center_a+p.radius_a;
            }
            assert_eq!(attained,(true,true));
        }
    }

    #[test]
    fn no_fabricated_unknowns_or_labels_and_no_nonfinite_error() {
        let mut c=[Some(1.);4]; let mut e=[Some(0.);4];
        assert!(predict_held_factorial_corner(c,e).is_err());
        c[0]=None; assert!(predict_held_factorial_corner(c,e).is_err());
        e[0]=None;
        for bad in [f64::NAN,f64::INFINITY,-0.1] {
            let mut b=e;b[2]=Some(bad);assert!(predict_held_factorial_corner(c,b).is_err());
        }
        c[1]=None;e[1]=None;assert!(predict_held_factorial_corner(c,e).is_err());
    }
}
