//! Forecast an unobserved three-branch terminal conductance from three possibly
//! unequal corrected single readings and ONE designated AB training pair.
//!
//! This is a conditional passive-network calculation: branch conductances are
//! positive, a single unchanged nonnegative series resistance precedes ideal
//! parallel addition, and the supplied finite closed boxes contain the readings.
//! A shared lead is a working hypothesis, not an identified microscopic mechanism.
//! No AC, BC, or triple observation is accepted by the fit. No raw trace, epsilon,
//! fitted gain, outcome-dependent sign flip, or average of duplicate arms is used.
use crate::iv_affine_coupon_projection::Z;
use std::cmp::Ordering;
use std::cmp::Ordering::{Equal, Greater, Less};

type Band = [Option<f64>; 2];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HeterogeneousLeadStatus {
    Projected,
    MissingReadings,
    NonpositiveConductance,
    PairNotAboveSingles,
    PairAboveAdditive,
    ThirdBranchPole,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HeterogeneousLeadForecast {
    pub status: HeterogeneousLeadStatus,
    /// All bounds use directed binary64 rounding. Outer None = no prediction.
    /// Inner None = that side overflows binary64, not a missing reading.
    pub resistance_ohm: Option<[Option<f64>; 2]>,
    /// Sharp (before outward rounding) given independent training input boxes.
    pub triple_s: Option<[Option<f64>; 2]>,
    /// R=0 benchmark A+B+C; this is not used to fit the shared-lead model.
    pub additive_s: Option<[Option<f64>; 2]>,
    /// Conservative predictions, not additional fit equations. Their marginal
    /// boxes need not be sharp or simultaneously attainable with each other.
    pub pair_ac_s: Option<[Option<f64>; 2]>,
    pub pair_bc_s: Option<[Option<f64>; 2]>,
    /// Missing ordinals: 0=A, 1=B, 2=C, 3=AB.
    pub missing_ordinals: Vec<usize>,
}

impl HeterogeneousLeadForecast {
    fn hold(status: HeterogeneousLeadStatus, missing_ordinals: Vec<usize>) -> Self {
        Self {status, resistance_ohm: None, triple_s: None, additive_s: None,
              pair_ac_s: None, pair_bc_s: None, missing_ordinals}
    }
}

// Exact dyadics n*2^e. Extract a small odd mantissa from binary64 rather
// than padding ordinary laboratory readings with ~1074 leading binary places.
// The signed arbitrary-length integer implementation is shared with the ABBA
// feasibility solver. There are no comparisons against rounded square roots.
#[derive(Clone, Debug)]
struct D { n: Z, e: i32 }
fn small(n: u64) -> Z {
    debug_assert!(n < 1 << 53);
    // For binary64 encodings below 2^53 the 2^-1074 lattice integer is
    // exactly the bit-pattern integer (subnormal + first normal binade).
    Z::lattice(f64::from_bits(n))
}
fn shl(z: &Z, shift: i32) -> Z {
    debug_assert!(shift >= 0);
    if shift == 0 { return z.clone(); }
    if shift <= 52 { return z.mul(&small(1 << shift)); }
    let mut k = shift as u32;
    let mut x = z.clone();
    let mut t = small(2);
    while k != 0 {
        if k & 1 != 0 { x = x.mul(&t); }
        k >>= 1;
        if k != 0 { t = t.mul(&t); }
    }
    x
}
impl D {
    fn from(x: f64) -> Self {
        debug_assert!(x.is_finite() && x >= 0.);
        let bits = x.to_bits();
        let field = ((bits >> 52) & 0x7ff) as i32;
        let m = (bits & ((1 << 52) - 1)) | ((u64::from(field != 0)) << 52);
        if m == 0 { return Self { n: Z::default(), e: 0 }; }
        let t = m.trailing_zeros() as i32;
        let e = if field == 0 { -1074 } else { field - 1075 };
        Self { n: small(m >> t), e: e + t }
    }
    fn sign(&self) -> Ordering { self.n.cmp(&Z::default()) }
    fn neg(&self) -> Self { Self { n: self.n.negated(), e: self.e } }
    fn mul(&self, b: &Self) -> Self { Self { n: self.n.mul(&b.n), e: self.e + b.e } }
    fn twice(&self) -> Self { Self { n: self.n.clone(), e: self.e + 1 } }
    fn add(&self, b: &Self) -> Self {
        if self.sign() == Equal { return b.clone(); }
        if b.sign() == Equal { return self.clone(); }
        let e = self.e.min(b.e);
        Self { n: shl(&self.n,self.e-e).add(&shl(&b.n,b.e-e)), e }
    }
    fn sub(&self, b: &Self) -> Self { self.add(&b.neg()) }
    fn cmp(&self, b: &Self) -> Ordering {
        if self.e == b.e { self.n.cmp(&b.n) } else { self.sub(b).sign() }
    }
}

// Round a known nonnegative real by exact signed comparisons against finite
// binary64 candidates. Floating estimates only seed the search; two exact
// comparisons certify adjacent answers. Exponential bracketing and bisection
// handle poor estimates, underflow, infinity, and exact representability.
fn enclose(guess: f64, cmp: impl Fn(f64) -> Ordering) -> Band {
    const LAST: u64 = 0x7fef_ffff_ffff_ffff; // f64::MAX, also const on MSRV 1.70.
    let at = |bits| cmp(f64::from_bits(bits));
    let point = |bits| [Some(f64::from_bits(bits)); 2];
    let g = if guess == f64::INFINITY { LAST } else if guess > 0. { guess.to_bits() } else { 0 };
    let (mut lo, mut hi);
    match at(g) {
        Equal => return point(g),
        Greater => {
            lo = g;
            let mut step = 1u64;
            loop {
                if lo == LAST { return [Some(f64::MAX),None]; }
                hi = g.saturating_add(step).min(LAST);
                match at(hi) { Equal => return point(hi), Less => break, Greater => lo = hi }
                step = step.saturating_mul(2);
            }
        }
        Less => {
            hi = g;
            let mut step = 1u64;
            loop {
                lo = g.saturating_sub(step);
                match at(lo) { Equal => return point(lo), Greater => break, Less => hi = lo }
                debug_assert!(lo != 0, "negative conditional output");
                step = step.saturating_mul(2);
            }
        }
    }
    while hi-lo > 1 {
        let m = lo+(hi-lo)/2;
        match at(m) { Equal => return point(m), Greater => lo=m, Less => hi=m }
    }
    [Some(f64::from_bits(lo)),Some(f64::from_bits(hi))]
}

#[derive(Clone, Debug)]
struct Fit {
    p: D, u: D, v: D, zero_resistance: bool, guess_r: f64,
}
impl Fit {
    fn new(a: f64, b: f64, p: f64) -> Self {
        let (ad,bd,pd) = (D::from(a),D::from(b),D::from(p));
        let u = ad.mul(&bd);
        let v = pd.sub(&ad).mul(&pd.sub(&bd));
        let zero_resistance = u.cmp(&v) == Equal;
        // The rationalized expression avoids subtracting nearly equal square
        // roots. Even a bad/overflowing seed cannot affect any certified bit.
        let (x,y) = (a/p,b/p);
        let guess_r = if zero_resistance { 0. } else {
            ((x+y-1.) / (x*y + (x*y*(1.-x)*(1.-y)).sqrt())) / p
        };
        Self { p: pd, u, v, zero_resistance, guess_r }
    }
    // Sign of x + y*s, s=sqrt(v/u)>0. Square ONLY opposite-sign positive
    // magnitudes and compare x²*u against y²*v. Safe also when s is rational.
    fn sign_of(&self, x: &D, y: &D) -> Ordering {
        if self.zero_resistance { return x.add(y).sign(); }
        let (sx,sy) = (x.sign(),y.sign());
        if sx == Equal { return sy; }
        if sy == Equal || sx == sy { return sx; }
        match x.mul(x).mul(&self.u).cmp(&y.mul(y).mul(&self.v)) {
            Less => sy, Equal => Equal, Greater => sx,
        }
    }
    fn resistance(&self) -> Band {
        if self.zero_resistance { return [Some(0.);2]; }
        let one = D::from(1.);
        let minus_one = one.neg();
        enclose(self.guess_r, |y| self.sign_of(&one.sub(&D::from(y).mul(&self.p)),&minus_one))
    }
    // Check R*c < 1 without first rounding R: c - p - c*s < 0.
    fn allows(&self, c: f64) -> bool {
        let c = D::from(c);
        self.sign_of(&c.sub(&self.p),&c.neg()) == Less
    }
    // H_R(x,y)=(x+y-2Rxy)/(1-R²xy). Both R*x and R*y strictly <1.
    // If s²=v/u and R=(1-s)/p, write H=(N0+N1*s)/(D0+D1*s).
    // The denominator u*p²*(1-R²xy) is positive. Each comparison to a
    // candidate target z therefore reduces to one exact signed radical.
    fn merged(&self, x: f64, y: f64) -> Band {
        let (xd,yd) = (D::from(x),D::from(y));
        let sum = xd.add(&yd);
        if self.zero_resistance {
            return enclose(x+y, |z| sum.cmp(&D::from(z)));
        }
        let xy = xd.mul(&yd);
        let twice_xy = xy.twice();
        let pu = self.p.mul(&self.u);
        let n0 = pu.mul(&self.p.mul(&sum).sub(&twice_xy));
        let n1 = pu.mul(&twice_xy);
        let d0 = pu.mul(&self.p).sub(&xy.mul(&self.u.add(&self.v)));
        let d1 = self.u.mul(&twice_xy);
        let (m,l) = (x.max(y),x.min(y));
        let rm = self.guess_r*m;
        let rl = self.guess_r*l;
        let gap = 1.-rm;
        let guess = m + l*gap*gap/(gap+rm*(1.-rl));
        enclose(guess, |z| {
            let z = D::from(z);
            self.sign_of(&n0.sub(&z.mul(&d0)),&n1.sub(&z.mul(&d1)))
        })
    }
}
/// A qualified two-branch point fit. Coordinates are finite positive terminal
/// conductances in siemens; the raw point values are interpreted as exact
/// binary64 numbers, not noisy measurements or centers of intervals.
#[derive(Clone, Debug)]
pub(crate) struct PairFit(Fit);

impl PairFit {
    pub(crate) fn new(a: f64, b: f64, p: f64) -> Result<Self, String> {
        if ![a, b, p].iter().all(|v| v.is_finite() && *v > 0.) {
            return Err("pair and singles require finite positive conductances".into());
        }
        if p <= a.max(b) {
            return Err("pair conductance must exceed both singles".into());
        }
        if D::from(p).cmp(&D::from(a).add(&D::from(b))) == Greater {
            return Err("pair conductance exceeds exact additive limit".into());
        }
        Ok(Self(Fit::new(a, b, p)))
    }

    /// Compare two unrounded shared resistances. Let s_i=sqrt(v_i/u_i)>0
    /// and R_i=(1-s_i)/p_i. For R_1 versus R_2, L=p1-p2+p2*s1 is
    /// p1*(1-p2*R_1). If L<=0, R_1 >= 1/p2 > R_2 (s2 strictly positive).
    /// Otherwise both sides of L versus p1*s2 are positive: square once,
    /// multiply by u1*u2, and reduce s1^2=v1/u1. The sign of the resulting
    /// A+B*s1 is the REVERSE of the resistance ordering. This works for
    /// ties between different measurements and roots in the same float bin.
    pub(crate) fn cmp_root(&self, other: &Self) -> Ordering {
        let (f, g) = (&self.0, &other.0);
        match (f.zero_resistance, g.zero_resistance) {
            (true, true) => return Equal,
            (true, false) => return Less,
            (false, true) => return Greater,
            _ => {}
        }
        let delta = f.p.sub(&g.p);
        if f.sign_of(&delta, &g.p) != Greater {
            return Greater;
        }
        // u1*u2*L^2 - u1*p1^2*v2 = A + B*s1.
        let a = g.u.mul(&f.u.mul(&delta.mul(&delta)).add(&f.v.mul(&g.p.mul(&g.p))))
            .sub(&f.u.mul(&g.v).mul(&f.p.mul(&f.p)));
        let b = f.u.mul(&g.u).mul(&delta).mul(&g.p).twice();
        f.sign_of(&a, &b).reverse()
    }

    // Sign of c0+c1*r+c2*r^2 for this exact r=(1-s)/p, s^2=v/u.
    // Multiply by positive u*p^2; only one radical sign remains. In
    // particular, two algebraic results in the same displayed binary64
    // bracket can still order strictly, even at a near-pole endpoint.
    fn quadratic_sign(&self, c0: &D, c1: &D, c2: &D) -> Ordering {
        let f = &self.0;
        if f.zero_resistance { return c0.sign(); }
        let pu = f.p.mul(&f.u);
        let c1pu = c1.mul(&pu);
        let a = c0.mul(&f.p).mul(&pu).add(&c1pu).add(&c2.mul(&f.u.add(&f.v)));
        let b = c1pu.add(&c2.mul(&f.u).twice()).neg();
        f.sign_of(&a, &b)
    }

    /// Exact comparison H_r(x,y) versus H_r(a,b), with the *same*
    /// resistance r for both merges. Do not compare displayed enclosures.
    pub(crate) fn cmp_merged(
        &self, x: f64, y: f64, a: f64, b: f64,
    ) -> Result<Ordering, String> {
        if ![x,y,a,b].iter().all(|&v| self.allows(v)) {
            return Err("merge comparison needs positive finite branches below the pole".into());
        }
        let (x,y,a,b) = (D::from(x),D::from(y),D::from(a),D::from(b));
        let (s,t,w,z) = (x.add(&y), a.add(&b), x.mul(&y), a.mul(&b));
        // (s-2rw)(1-r²z) - (t-2rz)(1-r²w).
        // Both denominators are positive and the cubic terms cancel.
        Ok(self.quadratic_sign(&s.sub(&t), &z.sub(&w).twice(), &t.mul(&w).sub(&s.mul(&z))))
    }

    /// Exact comparison H_r(x,y) versus any finite (not necessarily
    /// admissible as a branch) scalar z, again before display rounding.
    #[cfg(test)]
    fn cmp_merged_scalar(
        &self, x: f64, y: f64, z: f64,
    ) -> Result<Ordering, String> {
        if !self.allows(x) || !self.allows(y) || !z.is_finite() {
            return Err("merge comparison needs qualified branches and a finite target".into());
        }
        if z <= 0. { return Ok(Greater); }
        let (x,y,z) = (D::from(x),D::from(y),D::from(z));
        let xy = x.mul(&y);
        Ok(self.quadratic_sign(&x.add(&y).sub(&z), &xy.twice().neg(), &xy.mul(&z)))
    }

    /// Directed numerical enclosure, never a substitute for cmp_root.
    pub(crate) fn resistance(&self) -> [Option<f64>; 2] {
        self.0.resistance()
    }

    /// Exact strict de-embedding condition on a positive conductance.
    pub(crate) fn allows(&self, x: f64) -> bool {
        x.is_finite() && x > 0. && self.0.allows(x)
    }

    /// Combine terminals x and y at this shared resistance. A missing upper
    /// bound means the mathematical value exceeds binary64, not a pole.
    pub(crate) fn merged(&self, x: f64, y: f64) -> Result<[Option<f64>; 2], String> {
        if !self.allows(x) || !self.allows(y) {
            return Err("merge needs positive finite conductances strictly below the pole".into());
        }
        Ok(self.0.merged(x, y))
    }
}

/// Exact inverse image of a closed pair-conductance box at two fixed positive
/// singleton points. Both measured endpoints must individually qualify: no
/// midpoint substitution, out-of-domain clipping, or added tolerance.
/// The inferred resistance falls continuously and strictly with the pair
/// conductance, so its *lower* endpoint is fitted at the *upper* reading.
#[derive(Clone, Debug)]
pub(crate) struct PairFitBox {
    pub(crate) lo: PairFit,
    pub(crate) hi: PairFit,
    pub(crate) pair_s: [f64; 2],
}

impl PairFitBox {
    pub(crate) fn new(a: f64, b: f64, pair_s: [f64; 2]) -> Result<Self, String> {
        let [lower,upper] = pair_s;
        if lower > upper { return Err("pair conductance interval is reversed".into()); }
        let lo = PairFit::new(a, b, upper)?;
        let hi = if lower == upper { lo.clone() } else { PairFit::new(a, b, lower)? };
        Ok(Self {lo, hi, pair_s})
    }
}

fn outer(lo: Band, hi: Band) -> Option<Band> { Some([lo[0],hi[1]]) }

/// Fit from the singleton A, B, C boxes and the sole training pair AB=p, in
/// siemens. Supply signed, common-bias corrected conductances: the entire box
/// must be strictly positive; negative readings are not silently rectified.
/// Non-finite or reversed present boxes are errors, even if other rows are
/// absent. Missing or physically out-of-domain boxes give no prediction.
/// Requiring the full box to pass does not assert all its points are impossible
/// on a HOLD. The two extreme vertices give sharp R and ABC ranges; the AC
/// and BC single-target ranges conservatively release correlation with R.
pub fn forecast_heterogeneous_shared_lead(
    singles_s: [Option<[f64;2]>;3], pair_ab_s: Option<[f64;2]>,
) -> Result<HeterogeneousLeadForecast,String> {
    use HeterogeneousLeadStatus::*;
    let [a,b,c] = singles_s;
    let rows = [a,b,c,pair_ab_s];
    let mut missing = vec![];
    for (i, row) in rows.iter().enumerate() {
        match row {
            None => missing.push(i),
            Some([l,h]) if !l.is_finite() || !h.is_finite() || l > h =>
                return Err(format!("invalid conductance bounds at ordinal {i}")),
            _ => {}
        }
    }
    if !missing.is_empty() { return Ok(HeterogeneousLeadForecast::hold(MissingReadings,missing)); }
    let [a,b,c,p] = rows.map(Option::unwrap);
    let hold = |status| Ok(HeterogeneousLeadForecast::hold(status,vec![]));
    if [a,b,c,p].iter().any(|r| r[0] <= 0.) { return hold(NonpositiveConductance); }
    if p[0] <= a[1].max(b[1]) { return hold(PairNotAboveSingles); }
    if D::from(p[1]).cmp(&D::from(a[0]).add(&D::from(b[0]))) == Greater {
        return hold(PairAboveAdditive);
    }
    // s=sqrt((p/a-1)(p/b-1)); 0<s<=1. Each increase in A or B
    // increases R=(1-s)/p; increasing p decreases R. These vertices
    // supply the exact common R extrema, always with R*p=1-s<1.
    let rmax = Fit::new(a[1],b[1],p[0]);
    let rmin = Fit::new(a[0],b[0],p[1]);
    if !rmax.allows(c[1]) { return hold(ThirdBranchPole); }
    // H increases in each input and decreases in R: its x derivative is
    // (1-R*y)^2/(1-R²xy)^2 and R derivative is
    // -2xy(1-R*x)(1-R*y)/(1-R²xy)^2. Thus H(p,c) uses the SAME p as
    // the AB fit at both endpoints; both joint-box extremes are attainable.
    let triple_s = outer(rmax.merged(p[0],c[0]),rmin.merged(p[1],c[1]));
    // AC and BC have a competing monotonicity through the fitted R. Their
    // rectangular relaxation is conservative, not asserted sharp; no holdout
    // observation is consulted and both use only the SAME designated AB fit.
    let pair_ac_s = outer(rmax.merged(a[0],c[0]),rmin.merged(a[1],c[1]));
    let pair_bc_s = outer(rmax.merged(b[0],c[0]),rmin.merged(b[1],c[1]));
    let sum = |i:usize| {
        let total = D::from(a[i]).add(&D::from(b[i])).add(&D::from(c[i]));
        enclose(a[i]+b[i]+c[i], |z| total.cmp(&D::from(z)))
    };
    Ok(HeterogeneousLeadForecast {status:Projected, resistance_ohm:outer(rmin.resistance(),rmax.resistance()),
        triple_s, additive_s:outer(sum(0),sum(1)), pair_ac_s, pair_bc_s, missing_ordinals:vec![]})
}

#[cfg(test)]
mod tests {
    use super::*;
    use HeterogeneousLeadStatus::*;
    fn solve(a:[f64;2],b:[f64;2],c:[f64;2],p:[f64;2]) -> HeterogeneousLeadForecast {
        forecast_heterogeneous_shared_lead([Some(a),Some(b),Some(c)],Some(p)).unwrap()
    }
    fn pts(a:f64,b:f64,c:f64,p:f64) -> HeterogeneousLeadForecast {
        solve([a;2],[b;2],[c;2],[p;2])
    }
    fn bit_pair(n:u64) -> Option<Band> {
        Some([Some(f64::from_bits(n)),Some(f64::from_bits(n+1))])
    }
    fn inside(outer:Option<Band>, inner:Option<Band>) {
        let [ol,oh]=outer.unwrap().map(Option::unwrap);
        let [il,ih]=inner.unwrap().map(Option::unwrap);
        assert!(ol<=il && ih<=oh,"{outer:?} does not contain {inner:?}");
    }
    #[test]
    fn pair_box_reverses_qualified_endpoints_without_clipping_or_centering() {
        let z = PairFitBox::new(1.,1.,[1.25,2.]).unwrap();
        assert_eq!(z.pair_s,[1.25,2.]);
        assert_eq!(z.lo.resistance(),[Some(0.);2]);
        assert_eq!(z.hi.cmp_root(&PairFit::new(1.,1.,1.25).unwrap()),Equal);
        assert_eq!(z.lo.cmp_root(&z.hi),Less);
        assert_eq!(z.hi.cmp_merged_scalar(1.,1.,1.25).unwrap(),Equal);
        let point = PairFitBox::new(1.,2.,[2.5;2]).unwrap();
        assert_eq!(point.lo.cmp_root(&point.hi),Equal);
        for bad in [[1.,2.], [1.25,2.125], [2.,1.5], [f64::NAN,1.5],
                    [1.5,f64::INFINITY], [-0.,0.]] {
            assert!(PairFitBox::new(1.,1.,bad).is_err());
        }
        // Rounded singleton sum would falsely admit the upper endpoint.
        let a = 2f64.powi(52);
        assert!(PairFitBox::new(a,1.5,[a+1.,a+2.]).is_err());
    }

    #[test]
    fn one_root_orders_two_algebraic_merges_even_with_identical_displays() {
        let f = PairFit::new(1.,1.,1.5).unwrap(); // R=1/3
        let x2 = f64::from_bits(1f64.to_bits()+1);
        let y = f64::from_bits(3f64.to_bits()-1);
        assert_eq!(f.merged(1.,y).unwrap(), f.merged(x2,y).unwrap());
        assert_eq!(f.cmp_merged(1.,y,x2,y).unwrap(), Less);
        assert_eq!(f.cmp_merged(x2,y,1.,y).unwrap(), Greater);
        assert_eq!(f.cmp_merged_scalar(1.,y,y).unwrap(),Greater);
        assert_eq!(f.cmp_merged_scalar(1.,y,3.).unwrap(),Less);
        assert_eq!(f.cmp_merged_scalar(1.,1.,-1.).unwrap(),Greater);
        assert!(f.cmp_merged(1.,1.,0.,2.).is_err());
        assert!(f.cmp_merged(1.,3.,1.,2.).is_err());
        assert!(f.cmp_merged_scalar(1.,1.,f64::NAN).is_err());

        // Different pairs with exactly the same irrational root. At that
        // root both merges are precisely 10 S, at any power-of-two scale.
        for k in [2f64.powi(-900),1.,2f64.powi(900)] {
            let h = PairFit::new(4.*k,9.*k,10.*k).unwrap();
            assert_eq!(h.cmp_merged(4.*k,9.*k,6.*k,8.*k).unwrap(),Equal);
            assert_eq!(h.cmp_merged_scalar(6.*k,8.*k,10.*k).unwrap(),Equal);
        }
        // At R=0 exact sums can be different even when both overflow f64.
        let z = PairFit::new(1.,1.,2.).unwrap();
        assert_eq!(z.cmp_merged(f64::MAX,f64::MAX,f64::MAX,f64::MAX/2.).unwrap(),Greater);
        assert_eq!(z.cmp_merged_scalar(f64::MAX,1.,f64::MAX).unwrap(),Greater);
    }

    #[test]
    fn compare_merges_matches_direct_rational_circuit_for_varied_orderings() {
        let f = PairFit::new(2.,9.,10.).unwrap();  // exact R=1/30
        // Direct independent resistor combination: 30-x and 30-y are
        // proportional to the exclusive branch resistances.
        let g = |x:u64, y:u64| (900*(x+y)-60*x*y, 900-x*y);
        let opts = [(1,1),(2,9),(6,6),(5,17),(15,2),(1,24),(28,29)];
        for &(x,y) in &opts {
            let (nx,dx) = g(x,y);
            for &(a,b) in &opts {
                let (na,da) = g(a,b);
                assert_eq!(f.cmp_merged(x as f64,y as f64,a as f64,b as f64).unwrap(),
                           (nx*da).cmp(&(na*dx)));
            }
            for z in [0,1,5,10,13,22,30,60] {
                assert_eq!(f.cmp_merged_scalar(x as f64,y as f64,z as f64).unwrap(), nx.cmp(&(z*dx)));
            }
        }
    }
    #[test]
    fn point_roots_distinguish_exact_equalities_from_identical_rounded_ranges() {
        // Independent exact constructions: all four leads are 1/30 ohm,
        // though their pairs, and even the pair conductances, differ.
        let fits = [(2., 9., 10.), (6., 6., 10.), (10., 15., 18.), (10., 18., 20.)]
            .map(|(a,b,p)| PairFit::new(a,b,p).unwrap());
        for x in &fits { for y in &fits { assert_eq!(x.cmp_root(y), Equal); } }
        // Different singleton pairs with equal p and equal irrational
        // s=sqrt(1/6) also genuinely tie, not just the rational cases.
        let x = PairFit::new(4.,9.,10.).unwrap();
        let y = PairFit::new(6.,8.,10.).unwrap();
        assert_eq!((x.cmp_root(&y), y.cmp_root(&x)), (Equal,Equal));
        // At fixed b and p, R strictly increases with a. These adjacent a
        // points give different R but even the OUTWARD enclosures coincide.
        let b = f64::from_bits(2f64.to_bits()-1);
        let low = PairFit::new(1.,b,2.).unwrap();
        let high = PairFit::new(f64::from_bits(1f64.to_bits()+1),b,2.).unwrap();
        assert_eq!(low.resistance(), high.resistance());
        assert_eq!((low.cmp_root(&high), high.cmp_root(&low)), (Less,Greater));
    }

    #[test]
    fn point_comparator_respects_the_unsquared_sign_gate_and_exponent_limits() {
        // r=1/3; the comparison's other p=3 puts L exactly at zero.
        // For the last pair p=6 makes L<0: blindly squaring reverses
        // some such decisions. Zero roots and input permutations are included.
        let order = [(1.,2.,3.), (5.,5.,6.), (2.,2.,3.), (1.,1.,1.5)];
        for k in [2.0f64.powi(-900), 1., 2.0f64.powi(900)] {
            let roots = order.map(|(a,b,p)| PairFit::new(k*a,k*b,k*p).unwrap());
            for (i,x) in roots.iter().enumerate() {
                for (j,y) in roots.iter().enumerate() { assert_eq!(x.cmp_root(y), i.cmp(&j)); }
            }
        }
        // Two distinct true R both above f64::MAX. Still ordered exactly.
        let q = f64::from_bits(1);
        let x = PairFit::new(2.*q,2.*q,3.*q).unwrap();
        let y = PairFit::new(4.*q,4.*q,6.*q).unwrap();
        assert_eq!(x.resistance(), [Some(f64::MAX),None]);
        assert_eq!(x.resistance(), y.resistance());
        assert_eq!((x.cmp_root(&y), y.cmp_root(&x)), (Greater,Less));
    }

    #[test]
    fn point_pair_gate_and_merged_domain_are_certified_before_projection() {
        for (a,b,p) in [(0.,1.,1.), (1.,1.,1.), (1.,1.,3.), (f64::NAN,1.,1.5),
                         (1., f64::INFINITY, 2.), (1.,1.,-0.)] {
            assert!(PairFit::new(a,b,p).is_err());
        }
        let a = 2.0f64.powi(52);
        assert!(PairFit::new(a,1.5,a+2.).is_err());
        let x = PairFit::new(1.,1.,1.5).unwrap(); // exact R=1/3
        assert_eq!(x.merged(1.5,2.).unwrap(), [Some(2.25);2]);
        for bad in [-2., 0., 3., f64::INFINITY, f64::NAN] {
            assert!(!x.allows(bad));
            assert!(x.merged(bad,1.).is_err() && x.merged(1.,bad).is_err());
        }
        assert!(x.allows(f64::from_bits(3f64.to_bits()-1)));
        // Finite true answer beyond f64::MAX: not an invalid merge.
        let z=PairFit::new(0.25,0.25,0.5).unwrap();
        assert_eq!(z.merged(f64::MAX,f64::MAX).unwrap(), [Some(f64::MAX),None]);
    }
    #[test]
    fn exact_additive_boundary_is_not_a_positive_resistance_discovery() {
        let v = pts(0.5,0.25,0.125,0.75);
        assert_eq!(v.status,Projected);
        assert_eq!(v.resistance_ohm,Some([Some(0.);2]));
        assert_eq!(v.triple_s,Some([Some(0.875);2]));
        assert_eq!(v.additive_s,v.triple_s);
        assert_eq!(v.pair_ac_s,Some([Some(0.625);2]));
        assert_eq!(v.pair_bc_s,Some([Some(0.375);2]));
    }
    #[test]
    fn distinct_branches_irrational_fit_tightly_rounds_every_output() {
        // Independent 130-digit direct oracle: lift each observed singleton
        // as g/(1-Rg), add intrinsic branches, then reapply the common lead.
        let v=pts(1.,2.,0.5,2.5);
        assert_eq!(v.status,Projected);
        assert_eq!(v.resistance_ohm,bit_pair(0x3fc3d8b64657cae8));
        assert_eq!(v.triple_s,bit_pair(0x40058be5a94982f5));
        assert_eq!(v.pair_ac_s,bit_pair(0x3ff5c7efa0284f0f));
        assert_eq!(v.pair_bc_s,bit_pair(0x4001f3634d0dcb44));
        assert_eq!(v.additive_s,Some([Some(3.5);2]));
        let swapped=pts(2.,1.,0.5,2.5);
        assert_eq!((v.triple_s,v.resistance_ohm,v.pair_ac_s,v.pair_bc_s),
                   (swapped.triple_s,swapped.resistance_ohm,swapped.pair_bc_s,swapped.pair_ac_s));
    }
    #[test]
    fn pole_is_strict_even_when_float_resistance_would_round_down() {
        // Equal A=B=1, P=3/2 => R=1/3 exactly. Float(1/3)<1/3.
        let below=f64::from_bits(3f64.to_bits()-1);
        let at=pts(1.,1.,3.,1.5);
        let above=pts(1.,1.,f64::from_bits(3f64.to_bits()+1),1.5);
        assert_eq!((at.status,at.resistance_ohm,at.triple_s,at.pair_ac_s),
                   (ThirdBranchPole,None,None,None));
        assert_eq!(above.status,ThirdBranchPole);
        let v=pts(1.,1.,below,1.5);
        assert_eq!(v.status,Projected);
        assert_eq!(v.triple_s,Some([Some(below),Some(3.)]));
        assert_eq!(v.resistance_ohm,bit_pair(0x3fd5555555555555));
        let v=pts(1.,1.,2.,1.5);
        assert_eq!(v.triple_s,Some([Some(2.25);2]));
        assert_eq!(v.pair_ac_s,bit_pair(0x4001249249249249));
        assert_eq!(solve([1.;2],[1.;2],[2.,3.],[1.5;2]).status,ThirdBranchPole);
    }
    #[test]
    fn noisy_box_preserves_shared_p_and_attains_both_triple_extrema() {
        let [a,b,c,p]=[[0.9,1.05],[1.8,2.2],[0.45,0.55],[2.3,2.6]];
        let v=solve(a,b,c,p);
        assert_eq!(v.status,Projected);
        let lower=pts(a[1],b[1],c[0],p[0]);
        let upper=pts(a[0],b[0],c[1],p[1]);
        assert_eq!(v.triple_s,outer(lower.triple_s.unwrap(),upper.triple_s.unwrap()));
        assert_eq!(v.resistance_ohm,outer(upper.resistance_ohm.unwrap(),lower.resistance_ohm.unwrap()));
        let grid=|z:[f64;2]| [z[0],(z[0]+z[1])/2.,z[1]];
        for ai in grid(a) {for bi in grid(b) {for ci in grid(c) {for pi in grid(p) {
            let s=pts(ai,bi,ci,pi);
            inside(v.triple_s,s.triple_s); inside(v.resistance_ohm,s.resistance_ohm);
            inside(v.pair_ac_s,s.pair_ac_s); inside(v.pair_bc_s,s.pair_bc_s);
        }}}}
    }
    #[test]
    fn known_physical_network_closes_without_ever_using_holdout_pairs() {
        // R=1/2 ohm; intrinsic A/B/C=1,2,3 S, measured at common terminal.
        let bracket=|z:f64| [f64::from_bits(z.to_bits()-1),f64::from_bits(z.to_bits()+1)];
        let v=solve(bracket(2./3.),[1.;2],bracket(6./5.),bracket(6./5.));
        assert_eq!(v.status,Projected);
        let point=|x| Some([Some(x);2]);
        inside(v.resistance_ohm,point(0.5));
        inside(v.triple_s,point(1.5));
        // The original rational 4/3 and 10/7 must be contained, not just
        // a rounded-to-nearest value. The endpoints below enclose each.
        inside(v.pair_ac_s,bit_pair(0x3ff5555555555555));
        inside(v.pair_bc_s,bit_pair(0x3ff6db6db6db6db6));
    }
    #[test]
    fn conductance_scaling_gives_reciprocal_resistance_without_rescaling_errors() {
        let plain=pts(1.,2.,0.5,2.5);
        for k in [2.0f64.powi(-900),2.0f64.powi(-400),2.0f64.powi(600),2.0f64.powi(900)] {
            let v=pts(k,2.*k,0.5*k,2.5*k);
            let scale=|b:Option<Band>,m| b.map(|s| s.map(|side| side.map(|x| x*m)));
            assert_eq!(v.status,Projected);
            assert_eq!(v.resistance_ohm,scale(plain.resistance_ohm,1./k));
            assert_eq!(v.triple_s,scale(plain.triple_s,k));
            assert_eq!(v.additive_s,scale(plain.additive_s,k));
            assert_eq!(v.pair_ac_s,scale(plain.pair_ac_s,k));
            assert_eq!(v.pair_bc_s,scale(plain.pair_bc_s,k));
        }
    }
    #[test]
    fn subnormal_conductance_and_range_overflow_have_unambiguous_sides() {
        let q=f64::from_bits(1);
        let tiny=pts(2.*q,2.*q,q,3.*q); // R=1/(6q), ABC=36q/11.
        assert_eq!(tiny.status,Projected);
        assert_eq!(tiny.resistance_ohm,Some([Some(f64::MAX),None]));
        assert_eq!(tiny.triple_s,Some([Some(3.*q),Some(4.*q)]));
        assert_eq!(tiny.pair_ac_s,Some([Some(2.*q),Some(3.*q)]));
        assert_eq!(tiny.additive_s,Some([Some(5.*q);2]));
        let big=2.0f64.powi(1023);
        let huge=pts(big/2.,big/2.,big,big);
        assert_eq!(huge.status,Projected);
        assert_eq!(huge.resistance_ohm,Some([Some(0.);2]));
        assert_eq!(huge.triple_s,Some([Some(f64::MAX),None]));
        assert_eq!(huge.additive_s,huge.triple_s);
        assert_eq!(huge.pair_ac_s,Some([Some(1.5*big);2]));
    }
    #[test]
    fn whole_box_admission_is_exact_and_never_repairs_physical_signs() {
        assert_eq!(pts(-1.,1.,2.,1.5).status,NonpositiveConductance);
        assert_eq!(pts(1.,1.,-0.,1.5).status,NonpositiveConductance);
        assert_eq!(solve([0.,1.],[1.;2],[2.;2],[1.5;2]).status,NonpositiveConductance);
        assert_eq!(solve([1.,1.5],[1.;2],[1.;2],[1.5,1.8]).status,PairNotAboveSingles);
        assert_eq!(solve([1.,1.1],[1.,1.1],[0.1;2],[1.9,2.1]).status,PairAboveAdditive);
        let a=2.0f64.powi(52);
        // float(a+1.5)==a+2 would admit a point ABOVE the exact sum.
        assert_eq!(a+1.5,a+2.);
        assert_eq!(pts(a,1.5,1.,a+2.).status,PairAboveAdditive);
        let miss=forecast_heterogeneous_shared_lead([None,Some([1.;2]),None],None).unwrap();
        assert_eq!(miss.status,MissingReadings);
        assert_eq!(miss.missing_ordinals,vec![0,2,3]);
        assert_eq!((miss.resistance_ohm,miss.triple_s,miss.additive_s,miss.pair_ac_s,miss.pair_bc_s),
                   (None,None,None,None,None));
        for bad in [[2.,1.],[f64::NAN,1.],[1.,f64::INFINITY]] {
            assert!(forecast_heterogeneous_shared_lead([None,Some(bad),None],None).is_err());
        }
    }
}
