//! Certified current contrast for a two-port A/B crossover.
//!
//! Each port must see both coupons: (A on P1, B on P1) and (A on P2, B on P2)
//! with the same positive current-gain convention within each pair. A fixed
//! additive bias may be different on the two ports: it cancels *within* its
//! own pair. This does not cancel port-specific drift, changing bias, contact
//! effects or read disturbance. Acquisition order, wiring and these physical
//! assumptions must be bound to evidence by the caller.

use crate::iv_offset_coupon_contrast::{coupon_contrast, ContrastNuisance};

/// Current wings are [lower, upper] in amperes; None means no bound on that
/// side, never a zero reading. The dimensionless gain is shared by the two
/// reads on this port, not necessarily by the other port.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortCouponBand {
    pub active_a: [Option<f64>; 2],
    pub reference_a: [Option<f64>; 2],
    pub gain: [f64; 2],
}

fn valid_wings(w: [Option<f64>; 2]) -> bool {
    w.iter().flatten().all(|v| v.is_finite())
        && !matches!(w, [Some(lo), Some(hi)] if lo > hi)
}

/// Tight outward binary64 range of
/// `(g1*(A1-B1) + g2*(A2-B2))/2 + residue_a` over the declared input box.
/// Inputs for different ports, read-current intervals and the final residue
/// range are allowed to vary independently. `residue_a` is an additive error
/// *on the average* in amperes; it is not divided by two again. Dependencies
/// not declared in this box can make the result conservative for the device.
///
/// Lower and upper wings propagate missing bounds separately. An exact result
/// outside finite binary64 is enclosed by MAX on the representable side and
/// None on the other. An input endpoint actually equal to infinity or NaN is
/// an error, even if some other bound is absent.
pub fn port_crossover_contrast(
    ports: [PortCouponBand; 2],
    residue_a: [Option<f64>; 2],
) -> Result<[Option<f64>; 2], String> {
    // On two identical boxes the extrema of their average are precisely the
    // single-port extrema, even when the ports are independent.
    if ports[0] == ports[1] {
        let p = ports[0];
        return coupon_contrast(p.active_a, p.reference_a, ContrastNuisance { gain: p.gain, residue_a });
    }
    if !valid_wings(residue_a) {
        return Err("crossover residue wings must be finite when supplied and ordered".into());
    }
    for (i, p) in ports.iter().enumerate() {
        let [lo, hi] = p.gain;
        if !(lo > 0.0 && lo <= hi && hi.is_finite()) {
            return Err(format!("crossover port {} gain must be finite, ordered and strictly positive", i+1));
        }
        if !valid_wings(p.active_a) || !valid_wings(p.reference_a) {
            return Err(format!("crossover port {} current wings must be finite when supplied and ordered", i+1));
        }
    }
    let wing = |k: usize| {
        let z = residue_a[k]?;
        let upper = k == 1;
        let mut sum = Lattice::new();
        for p in ports {
            // Monotone in A, antitone in B. Compare the values to choose a
            // gain corner; materializing A-B could overflow before halving.
            let (a, b) = (p.active_a[k]?, p.reference_a[1-k]?);
            let g = if (a >= b) == upper { p.gain[1] } else { p.gain[0] };
            if a != b {
                sum.half_product(g, a, false);
                sum.half_product(g, b, true);
            }
        }
        let (negative, m, e) = parts(z);
        sum.add(u128::from(m), e, negative);
        sum.outward(upper)
    };
    Ok([wing(0), wing(1)])
}

// Each of four half-products of two finite binary64 values lies on the
// 2^-2149 lattice and has magnitude <2^2047. With one finite residual,
// |sum| <2^2050. 66 base-2^64 digits cover -2149 through +2074.
const BASE: i32 = -2149;
const WORDS: usize = 66;
const FRAC: u64 = (1_u64 << 52)-1;

fn parts(x: f64) -> (bool, u64, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let mant = (bits & FRAC) | (u64::from(exp != 0) << 52);
    (bits >> 63 != 0, mant, exp.max(1)-1075)
}

// Each of at most five terms contributes at most two chunks to a given digit;
// i128 leaves room for all signed additions before a single carry pass.
struct Lattice([i128; WORDS]);

impl Lattice {
    fn new() -> Self { Self([0; WORDS]) }

    fn half_product(&mut self, g: f64, x: f64, subtract: bool) {
        let (_, gm, ge) = parts(g);
        let (negative, xm, xe) = parts(x);
        self.add(u128::from(gm) * u128::from(xm), ge+xe-1, subtract ^ negative);
    }

    fn add(&mut self, mant: u128, exp: i32, negative: bool) {
        let shift = (exp-BASE) as usize;
        let sign = if negative { -1_i128 } else { 1 };
        for (j, word) in [mant as u64, (mant >> 64) as u64].into_iter().enumerate() {
            let i = shift / 64 + j;
            let chunk = u128::from(word) << (shift % 64);
            self.0[i] += sign * (chunk as u64 as i128);
            self.0[i+1] += sign * ((chunk >> 64) as i128);
        }
    }

    fn outward(self, upper: bool) -> Option<f64> {
        let mut mag = [0_u64; WORDS];
        let mut carry = 0_i128;
        for (word, coeff) in mag.iter_mut().zip(self.0) {
            let s = coeff + carry;
            *word = s as u64;
            carry = s >> 64;
        }
        debug_assert!(carry == 0 || carry == -1);
        let negative = carry < 0;
        if negative {
            let mut one = true;
            for word in &mut mag {
                let (v, c) = (!*word).overflowing_add(u64::from(one));
                *word = v;
                one = c;
            }
        }
        let Some(last) = mag.iter().rposition(|&w| w != 0) else { return Some(0.0); };
        let e = BASE + (64*last + 63 - mag[last].leading_zeros() as usize) as i32;
        let increase_magnitude = upper != negative;
        let magnitude = if e > 1023 {
            (!increase_magnitude).then_some(f64::MAX)?
        } else {
            // Keep a binary64 significand. Only advance if at least one of
            // the discarded bits is nonzero; exactly representable ties stay.
            let shift = ((e-52).max(-1074)-BASE) as usize;
            let (i,r) = (shift/64,shift%64);
            let q = (mag[i] >> r) | if r == 0 { 0 } else { mag[i+1] << (64-r) };
            let sticky = mag[..i].iter().any(|&w| w != 0)
                || mag[i] & ((1_u64 << r)-1) != 0;
            let bits = if e < -1022 { q } else { (((e+1023) as u64) << 52) | (q & FRAC) };
            let out = f64::from_bits(bits + u64::from(increase_magnitude && sticky));
            out.is_finite().then_some(out)?
        };
        Some(if negative && magnitude != 0.0 { -magnitude } else { magnitude })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(x: f64) -> [Option<f64>;2] { [Some(x);2] }
    fn w(lo:f64, hi:f64) -> [Option<f64>;2] { [Some(lo),Some(hi)] }
    fn port(a:f64,b:f64,g:f64) -> PortCouponBand {
        PortCouponBand { active_a:p(a), reference_a:p(b), gain:[g;2] }
    }
    fn pts(left:(f64,f64,f64), right:(f64,f64,f64), z:f64) -> [Option<f64>;2] {
        port_crossover_contrast([port(left.0,left.1,left.2),port(right.0,right.1,right.2)], p(z)).unwrap()
    }

    #[test]
    fn pair_offsets_cancel_individually_and_residue_is_post_average() {
        let ordinary = [port(100.,90.,1.),port(-300.,-304.,0.5)];
        let offset = [port(2148.,2138.,1.),port(-4396.,-4400.,0.5)];
        assert_eq!(port_crossover_contrast(ordinary,p(0.)).unwrap(),p(6.));
        for pair in [ordinary, offset, [offset[1],offset[0]]] {
            assert_eq!(port_crossover_contrast(pair,w(-1.,3.)).unwrap(),w(5.,9.));
        }
        // A shift on just one arm of port 2 is not a common path bias.
        assert_eq!(pts((100.,90.,1.),(-296.,-304.,0.5),0.),p(7.));
    }

    #[test]
    fn gain_is_shared_per_pair_not_across_ports_or_independent_between_reads() {
        let p1 = PortCouponBand {active_a:w(10.,12.),reference_a:w(8.,9.),gain:[1.,3.]};
        let p2 = PortCouponBand {active_a:w(-3.,-2.),reference_a:w(1.,2.),gain:[0.5,2.]};
        assert_eq!(port_crossover_contrast([p1,p2],w(0.25,0.75)).unwrap(),w(-4.25,6.));
        let wide=PortCouponBand {active_a:w(7.,9.),reference_a:w(7.,9.),gain:[1.,3.]};
        assert_eq!(port_crossover_contrast([wide,wide],p(0.)).unwrap(),w(-6.,6.));
    }

    #[test]
    fn missing_and_invalid_inputs_are_not_silently_omitted() {
        let base = [port(5.,2.,2.),port(1.,3.,1.)];
        for index in 0..10 {
            let mut q=base;
            let mut z=p(0.);
            let side=index%2;
            let target=match index/2 {
                0 => &mut q[0].active_a, 1 => &mut q[0].reference_a,
                2 => &mut q[1].active_a, 3 => &mut q[1].reference_a, _ => &mut z
            };
            target[side]=None;
            let mut expected=p(2.);
            expected[if matches!(index/2,1|3) {1-side} else {side}]=None;
            assert_eq!(port_crossover_contrast(q,z).unwrap(),expected);
        }
        for bad in [[0.,1.],[-1.,1.],[2.,1.],[1.,f64::INFINITY],[f64::NAN,1.]] {
            for i in 0..2 {
                let mut q=base; q[i].gain=bad;
                assert!(port_crossover_contrast(q,[None,None]).is_err());
            }
        }
        for bad in [p(f64::NAN), [None,Some(f64::INFINITY)],w(2.,1.)] {
            for i in 0..2 {
                for is_ref in [false,true] {
                    let mut q=base;
                    if is_ref { q[i].reference_a=bad; } else { q[i].active_a=bad; }
                    assert!(port_crossover_contrast(q,[None,None]).is_err());
                }
            }
            assert!(port_crossover_contrast(base,bad).is_err());
        }
    }

    #[test]
    fn opposite_overrange_port_contrasts_can_cancel_exactly() {
        let m=f64::MAX;
        let t=f64::from_bits(1);
        for g in [2.,m] {
            for z in [-m,-1.,-t,0.,t,1.,m] {
                assert_eq!(pts((m,-m,g),(-m,m,g),z),p(z));
            }
        }
        assert_eq!(pts((m,0.,2.),(0.,0.,1.),0.),p(m));
        assert_eq!(pts((-m,0.,2.),(0.,0.,1.),0.),p(-m));
        assert_eq!(pts((m,0.,2.),(t,0.,1.),0.),[Some(m),None]);
        assert_eq!(pts((-m,0.,2.),(-t,0.,1.),0.),[None,Some(-m)]);
        assert_eq!(pts((m,-m,m),(m,0.,m),0.),[Some(m),None]);
        assert_eq!(pts((-m,m,m),(-m,0.,m),0.),[None,Some(-m)]);
    }

    #[test]
    fn tiny_half_products_survive_large_operands_as_a_sticky_bit() {
        let t=f64::from_bits(1);
        let unity=(0.,0.,1.);
        assert_eq!(pts((t,0.,1.),unity,0.),w(0.,t));
        assert_eq!(pts((0.,t,1.),unity,0.),w(-t,0.));
        let next=f64::from_bits(1f64.to_bits()+1);
        let prev=f64::from_bits(1f64.to_bits()-1);
        assert_eq!(pts((t,0.,t),unity,1.),w(1.,next));
        assert_eq!(pts((0.,t,t),unity,1.),w(prev,1.));
        assert_eq!(pts((t,0.,t),unity,-1.),w(-1.,-prev));
        assert_eq!(pts((0.,t,t),unity,-1.),w(-next,-1.));
        let mn=f64::MIN_POSITIVE;
        let sub=f64::from_bits(mn.to_bits()-1);
        assert_eq!(pts((t,0.,t),unity,sub),w(sub,mn));
        assert_eq!(pts((0.,t,t),unity,mn),w(sub,mn));
        assert_eq!(pts((-0.,0.,2.),unity,-0.).map(|v|v.unwrap().to_bits()),[0,0]);
    }

    #[test]
    fn exhaustive_small_independent_integer_corners() {
        // Unit of A/B = 1/4 A, g = 1/8, residue = 1/64 A. Enumerate all
        // 2^7 signed corners without using the implementation's monotonicity.
        let boxes=[[-9,-5],[-3,2],[0,0],[2,7]];
        let gains=[[1,3],[4,4],[4,11]];
        let residuals=[[-4,3],[0,0],[2,9]];
        let make=|a:[i32;2],b:[i32;2],g:[i32;2]| PortCouponBand {
            active_a:a.map(|v|Some(v as f64/4.)), reference_a:b.map(|v|Some(v as f64/4.)),
            gain:g.map(|v|v as f64/8.),
        };
        let mut domains=vec![];
        for a in boxes { for b in boxes { for g in gains { domains.push((a,b,g)); }}}
        for &(a,b,g) in &domains { for &(c,d,h) in &domains { for z in residuals {
            let mut lo=i32::MAX;
            let mut hi=i32::MIN;
            for mask in 0_usize..128 {
                let bit=|s:usize| (mask>>s)&1;
                let exact=g[bit(0)]*(a[bit(1)]-b[bit(2)])
                    +h[bit(3)]*(c[bit(4)]-d[bit(5)])+z[bit(6)];
                lo=lo.min(exact); hi=hi.max(exact);
            }
            let result=port_crossover_contrast([make(a,b,g),make(c,d,h)],z.map(|v|Some(v as f64/64.))).unwrap();
            assert_eq!(result,w(lo as f64/64.,hi as f64/64.));
        }}}
    }
}
