//! Project four bounded, single-port readings onto the ABBA contrast under a shared
//! affine-in-time nuisance. Times need not be equally spaced. This is an exact
//! feasibility calculation for the stated reading boxes and model, not evidence
//! for the model, a bound on another port, or a stochastic confidence interval.
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AffineCouponStatus {
    Projected,
    Contradiction,
    MissingReadings,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AffineCouponProjection {
    pub status: AffineCouponStatus,
    /// Directed binary64 enclosure of the closed feasible current contrast.
    /// Outer None: no claim. An inner None denotes -infinity on the lower
    /// side or +infinity on the upper side, solely due to output range.
    pub contrast_a: Option<[Option<f64>; 2]>,
    /// Zero-based positions of absent raw readings, in acquisition order.
    pub missing_ordinals: Vec<usize>,
}

// Every finite binary64 is an integer times 2^-1074. Keeping signed lattice
// integers makes comparisons exact even when differences overflow or products
// underflow binary64. Inputs are fixed at four rows; no external bigint needed.
#[derive(Clone, Debug, Default)]
pub(crate) struct Z {
    neg: bool,
    words: Vec<u64>,
}

impl Z {
    /// Construct from little-endian magnitude limbs, canonicalizing zero and sign.
    pub(crate) fn new(neg: bool, mut words: Vec<u64>) -> Self {
        while words.last() == Some(&0) {
            words.pop();
        }
        Self { neg: neg && !words.is_empty(), words }
    }

    /// Canonical little-endian unsigned magnitude, including the empty zero.
    pub(crate) fn magnitude_words(&self) -> &[u64] { &self.words }

    pub(crate) fn lattice(x: f64) -> Self {
        debug_assert!(x.is_finite());
        let bits = x.to_bits();
        let e = (bits >> 52) & 0x7ff;
        let m = (bits & ((1_u64 << 52) - 1)) | (u64::from(e != 0) << 52);
        if m == 0 { return Self::default(); }
        let shift = e.saturating_sub(1) as usize;
        let (idx, off) = (shift / 64, shift % 64);
        let mut w = vec![0; idx + 1];
        w[idx] = m << off;
        if off != 0 { w.push(m >> (64-off)); }
        Self::new(bits >> 63 != 0, w)
    }

    fn abs_cmp(&self, o: &Self) -> Ordering {
        self.words.len().cmp(&o.words.len()).then_with(|| self.words.iter().rev().cmp(o.words.iter().rev()))
    }
    pub(crate) fn cmp(&self, o: &Self) -> Ordering {
        match (self.neg, o.neg) {
            (true, true) => o.abs_cmp(self),
            (false, false) => self.abs_cmp(o),
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
        }
    }
    pub(crate) fn negated(&self) -> Self {
        let mut a = self.clone();
        if !a.words.is_empty() { a.neg = !a.neg; }
        a
    }
    fn sign_mul(&self, k: i8) -> Self {
        match k { -1 => self.negated(), 0 => Self::default(), 1 => self.clone(), _ => unreachable!() }
    }
    fn word(&self, i: usize) -> u64 { self.words.get(i).copied().unwrap_or(0) }
    pub(crate) fn add(&self, o: &Self) -> Self {
        if self.neg == o.neg {
            let n = self.words.len().max(o.words.len());
            let mut w = Vec::with_capacity(n+1);
            let mut c = 0_u128;
            for i in 0..n {
                c += u128::from(self.word(i)) + u128::from(o.word(i));
                w.push(c as u64);
                c >>= 64;
            }
            if c != 0 { w.push(c as u64); }
            Self::new(self.neg, w)
        } else {
            let (a, b) = if self.abs_cmp(o) == Ordering::Less { (o,self) } else { (self,o) };
            let mut w = Vec::with_capacity(a.words.len());
            let mut borrow = false;
            for i in 0..a.words.len() {
                let (d,p) = a.word(i).overflowing_sub(b.word(i));
                let (d,q) = d.overflowing_sub(u64::from(borrow));
                w.push(d);
                borrow = p || q;
            }
            debug_assert!(!borrow);
            Self::new(a.neg, w)
        }
    }
    pub(crate) fn sub(&self, o: &Self) -> Self { self.add(&o.negated()) }
    pub(crate) fn mul(&self, o: &Self) -> Self {
        if self.words.is_empty() || o.words.is_empty() { return Self::default(); }
        let mut w = vec![0; self.words.len()+o.words.len()];
        for (i,&a) in self.words.iter().enumerate() {
            if a == 0 { continue; }
            let mut c = 0_u128;
            for (j,&b) in o.words.iter().enumerate() {
                c += u128::from(a)*u128::from(b) + u128::from(w[i+j]);
                w[i+j] = c as u64;
                c >>= 64;
            }
            w[i+o.words.len()] = c as u64;
        }
        Self::new(self.neg != o.neg,w)
    }
}

#[derive(Clone)]
struct Ratio { n: Z, den: Z } // Positive denominator; ratio is in current-lattice units.
impl Ratio {
    fn cmp(&self, other: &Self) -> Ordering {
        self.n.mul(&other.den).cmp(&other.n.mul(&self.den))
    }
    fn outward(&self, lower: bool) -> Option<f64> {
        // Positive finite encodings are ordered by their integer bits. Find
        // the floor magnitude exactly; round outward once, only on return.
        const MAX: u64 = 0x7fef_ffff_ffff_ffff;
        let compare = |bits| Z::lattice(f64::from_bits(bits)).mul(&self.den).abs_cmp(&self.n);
        let (mut l, mut r) = (0,MAX);
        while l < r {
            let mid = l + (r-l)/2 + (r-l)%2;
            if compare(mid) == Ordering::Greater { r = mid-1; } else { l=mid; }
        }
        let round_abs_up = lower == self.n.neg;
        let bits = if round_abs_up && compare(l) != Ordering::Equal {
            if l == MAX { return None; }
            l+1
        } else { l };
        let mag = f64::from_bits(bits);
        Some(if self.n.neg && bits != 0 { -mag } else { mag })
    }
}

/// Convert an exact lattice quotient to a current/voltage binary64 bound.
/// Requires a positive integer denominator; the quotient is measured in
/// units of 2^-1074. A dimensionless result r must instead be encoded with
/// numerator r*den*Z::lattice(1.0).
pub(crate) fn outward_ratio(n: &Z, den: &Z, lower: bool) -> Option<f64> {
    debug_assert!(!den.neg && !den.words.is_empty());
    Ratio { n: n.clone(), den: den.clone() }.outward(lower)
}

fn no_claim(status: AffineCouponStatus, missing_ordinals: Vec<usize>) -> AffineCouponProjection {
    AffineCouponProjection { status, contrast_a: None, missing_ordinals }
}

/// Project `y_i = b + s*t_i + d*x_i`, `x=[1,0,0,1]`, given independently
/// bounded raw readings. No slope, intercept or center time is supplied.
/// Each time must be finite and strictly later than the previous time; each
/// present reading is a finite closed [lo,hi] in amperes. A missing row is
/// reported, never substituted. Invalid present inputs remain errors.
pub fn project_affine_coupon(
    times: [f64;4],
    readings_a: [Option<[f64;2]>;4],
) -> Result<AffineCouponProjection, String> {
    if !times.iter().all(|x| x.is_finite()) || times.windows(2).any(|t| t[0] >= t[1]) {
        return Err("actual times must be finite and strictly increasing".into());
    }
    let mut missing = Vec::new();
    for (i, r) in readings_a.iter().enumerate() {
        match r {
            None => missing.push(i),
            Some([l,h]) if !l.is_finite() || !h.is_finite() || l > h =>
                return Err(format!("invalid reading bounds at ordinal {i}")),
            _ => {}
        }
    }
    if !missing.is_empty() { return Ok(no_claim(AffineCouponStatus::MissingReadings,missing)); }

    let t = times.map(Z::lattice);
    let y = readings_a.map(|r| r.expect("validated complete").map(Z::lattice));
    let x = [1_i8,0,0,1];
    struct Pair { dt: Z, dx: i8, lo: Z, hi: Z }
    let mut pairs = Vec::with_capacity(6);
    for i in 0..4 {
        for j in i+1..4 {
            pairs.push(Pair { dt: t[j].sub(&t[i]), dx: x[j]-x[i],
                lo: y[j][0].sub(&y[i][1]), hi: y[j][1].sub(&y[i][0]) });
        }
    }
    // At fixed (s,d), the four allowed intercept intervals have common
    // intersection iff every two overlap. Therefore the six pairs give
    // lo_ij <= s*dt_ij + d*dx_ij <= hi_ij. Since dt_ij>0, eliminating
    // s is equivalent to requiring each slope lower <= each slope upper.
    // All 36 affine halfspaces in d are both necessary and sufficient.
    let (mut lower,mut upper): (Option<Ratio>, Option<Ratio>) = (None,None);
    for p in &pairs {
        for q in &pairs {
            let a = p.dt.sign_mul(q.dx).sub(&q.dt.sign_mul(p.dx));
            let b = q.hi.mul(&p.dt).sub(&p.lo.mul(&q.dt)); // a*d <= b.
            if a.words.is_empty() {
                if b.neg { return Ok(no_claim(AffineCouponStatus::Contradiction,vec![])); }
            } else if a.neg {
                let r = Ratio { n: b.negated(), den: a.negated() };
                if lower.as_ref().map_or(true, |k| r.cmp(k) == Ordering::Greater) { lower=Some(r); }
            } else {
                let r = Ratio { n: b, den: a };
                if upper.as_ref().map_or(true, |k| r.cmp(k) == Ordering::Less) { upper=Some(r); }
            }
        }
    }
    // Finite bands on distinct-time rows of both arms bound b, s, and d.
    let lo = lower.ok_or("internal: missing finite lower contrast bound")?;
    let hi = upper.ok_or("internal: missing finite upper contrast bound")?;
    if lo.cmp(&hi) == Ordering::Greater {
        return Ok(no_claim(AffineCouponStatus::Contradiction,vec![]));
    }
    Ok(AffineCouponProjection { status: AffineCouponStatus::Projected,
        contrast_a: Some([lo.outward(true),hi.outward(false)]), missing_ordinals: vec![] })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn points(v: [f64;4]) -> [Option<[f64;2]>;4] { v.map(|v| Some([v;2])) }
    fn band(t: [f64;4], y: [Option<[f64;2]>;4]) -> [Option<f64>;2] {
        let p = project_affine_coupon(t,y).unwrap();
        assert_eq!(p.status,AffineCouponStatus::Projected);
        p.contrast_a.unwrap()
    }

    #[test]
    fn unequal_times_exact_negative_contrast() {
        assert_eq!(band([2.,4.,7.,10.],points([2.,11.,17.,18.])),[Some(-5.);2]);
    }
    #[test]
    fn equal_naive_contrast_can_hide_impossible_closure() {
        let t = [0.,1.,2.,3.];
        let v: [f64;4] = [0.,0.,1.,1.];
        for r in [0.,0.125] {
            let p = project_affine_coupon(t,v.map(|z| Some([z-r,z+r]))).unwrap();
            assert_eq!((p.status,p.contrast_a),(AffineCouponStatus::Contradiction,None));
        }
        // At a radius of exactly 1/4 the constraints touch in a single point.
        assert_eq!(band(t,v.map(|z| Some([z-0.25,z+0.25]))),[Some(0.);2]);
    }
    #[test]
    fn closed_nonpoint_box_and_monotonicity() {
        let t = [0.,1.,2.,3.];
        let y = [Some([-2.,4.]),Some([1.,3.]),Some([1.,3.]),Some([-2.,4.])];
        assert_eq!(band(t,y), [Some(-5.),Some(3.)]);
        let mut widened = y;
        widened[0]=Some([-3.,5.]);
        let w=band(t,widened);
        assert!(w[0].unwrap()<=-5. && w[1].unwrap()>=3.);
    }
    #[test]
    fn fractional_point_is_enclosed_by_adjacent_binary64s() {
        let lo=4./3.;
        let hi=f64::from_bits(f64::to_bits(lo)+1);
        let t = [0.,1.,4.,6.];
        assert_eq!(band(t,points([1.,0.,1.,3.])),[Some(lo),Some(hi)]);
        assert_eq!(band(t,points([-1.,0.,-1.,-3.])),[Some(-hi),Some(-lo)]);
    }
    #[test]
    fn finite_inputs_need_neither_finite_differences_nor_finite_output_sides() {
        let m=f64::MAX;
        let q=f64::from_bits(1);
        let t=[-m,-q,q,m];
        assert_eq!(band(t,points([0.;4])),[Some(0.);2]);
        assert_eq!(band(t,points([m,-m,-m,m])),[Some(m),None]);
        assert_eq!(band(t,points([-m,m,m,-m])),[None,Some(-m)]);
        assert_eq!(band([0.,q,2.*q,3.*q],points([q,0.,0.,q])),[Some(q);2]);
        assert_eq!(band([0.,1.,4.,6.],points([q,0.,q,3.*q])),[Some(q),Some(2.*q)]);
    }
    #[test]
    fn missing_and_invalid_inputs_cannot_certify_anything() {
        let t=[0.,1.,2.,3.];
        let y=[None,Some([-0.,0.]),None,Some([1.,2.])];
        assert_eq!(project_affine_coupon(t,y).unwrap(),no_claim(AffineCouponStatus::MissingReadings,vec![0,2]));
        for wrong in [[1.,0.],[0.,f64::INFINITY],[f64::NAN,0.]] {
            let mut bad=y;
            bad[3]=Some(wrong);
            assert!(project_affine_coupon(t,bad).is_err());
        }
        for bad in [[0.,1.,1.,3.],[1.,0.,2.,3.],[0.,1.,2.,f64::NAN],[0.,1.,2.,f64::INFINITY]] {
            assert!(project_affine_coupon(bad,y).is_err());
        }
    }
    // Independent primal oracle on small integer boxes: a bounded nonempty
    // 3-D feasible polytope has a vertex with three linearly independent active
    // reading faces. Any independent triple consists of two distinct-time faces
    // from one arm and a single face from the other. Evaluate all 32 candidates.
    fn vertex_oracle(t: [i64; 4], bounds: [[i64; 2]; 4]) -> Option<[(i64, i64); 2]> {
        let mut out: Option<[(i64, i64); 2]> = None;
        for (p, q, others) in [(0, 3, [1, 2]), (1, 2, [0, 3])] {
            let den = t[q] - t[p];
            for vp in bounds[p] {
                for vq in bounds[q] {
                    let sn = vq - vp;
                    let same = vp * den - sn * t[p];
                    for k in others {
                        for vk in bounds[k] {
                            let other = vk * den - sn * t[k];
                            let (a, b) = if p == 0 { (same, other) } else { (other, same) };
                            if (0..4).all(|i| {
                                let y = (if i == 0 || i == 3 { a } else { b }) + sn * t[i];
                                bounds[i][0] * den <= y && y <= bounds[i][1] * den
                            }) {
                                let n = a - b;
                                let ends = out.get_or_insert([(n, den); 2]);
                                if n * ends[0].1 < ends[0].0 * den { ends[0] = (n, den); }
                                if n * ends[1].1 > ends[1].0 * den { ends[1] = (n, den); }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    // The oracle's inputs are small signed integers, so the nearest f64 has
    // a negative base-two exponent and its exact rational fits in i128.
    fn outward_small((n, den): (i64, i64), lower: bool) -> f64 {
        if n == 0 { return 0.0; }
        let near = n as f64 / den as f64;
        let bits = near.to_bits();
        let mag = i128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
        let minus_exp = 1075 - ((bits >> 52) & 0x7ff) as u32;
        let lhs = i128::from(n.signum()) * mag * i128::from(den);
        let rhs = i128::from(n) << minus_exp;
        if (lower && lhs > rhs) || (!lower && lhs < rhs) {
            f64::from_bits(if lower == (near < 0.0) { bits + 1 } else { bits - 1 })
        } else {
            near
        }
    }

    #[test]
    fn independent_primal_vertex_oracle_on_1024_small_integer_boxes() {
        let mut state = 0x8ab1_4772_609e_30db_u64;
        let mut draw = |limit: i64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % limit as u64) as i64
        };
        let (mut feasible, mut empty) = (0, 0);
        for fixture in 0..1024 {
            let mut t = [-4 + draw(9); 4];
            for i in 1..4 { t[i] = t[i-1] + 1 + draw(6); }
            let (b, s, d) = (draw(11)-5, draw(5)-2, draw(11)-5);
            let mut bounds = [[0; 2]; 4];
            for i in 0..4 {
                let center = if fixture % 2 == 0 {
                    b + s*t[i] + if i == 0 || i == 3 { d } else { 0 }
                } else {
                    draw(21)-10
                };
                bounds[i] = [center-draw(4), center+draw(4)];
            }
            let expected = vertex_oracle(t, bounds);
            let actual = project_affine_coupon(
                t.map(|v| v as f64), bounds.map(|r| Some(r.map(|v| v as f64))),
            ).unwrap();
            if let Some([lo, hi]) = expected {
                feasible += 1;
                assert_eq!(actual.status, AffineCouponStatus::Projected, "fixture {fixture}");
                assert_eq!(actual.contrast_a, Some([Some(outward_small(lo, true)),
                    Some(outward_small(hi, false))]), "fixture {fixture}");
            } else {
                empty += 1;
                assert_eq!(actual.status, AffineCouponStatus::Contradiction, "fixture {fixture}");
                assert_eq!(actual.contrast_a, None);
            }
        }
        assert!(feasible >= 512 && empty >= 128);
    }
}
