//! Sharp five-mask predictions at an unchanged, locally linear, grounded
//! passive reciprocal three-port. Three singleton and two equal-voltage pair
//! conductances are observed; every inactive port is open (zero current).
//! The last pair, triple, topology, and internal wiring are not inputs.
//!
//! With the common port first, Z = [[a,d,e],[d,b,t],[e,t,c]]. Known
//! rational d,e are the lower physical pair roots; t is free. Positive
//! definiteness, nonpositive off-diagonal entries of Y=Z^-1 and nonnegative
//! ground shunts Y*1 are necessary and sufficient: the effective network
//! with edges -Yij and ground shunts (Y*1)i realizes any feasible completion.
//! Their constraints on t are linear or concave quadratic superlevels. This
//! yields an exact interval, not a t-grid or an interpolation between trees.
//!
//! G_ABC=1^T Y 1 is continuous and nonincreasing there: dG/dt equals
//! -2(Y*1)_B(Y*1)_C. Its extrema may be limits at excluded singular t. A
//! flat response is attained even if an endpoint in t is excluded. A model
//! range under exact binary64 inputs is not a statistical confidence band.

use crate::iv_forest_quadratic::{Quad, QuadField};
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering::{Equal, Greater, Less};

const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FivePortStatus {
    Projected,
    /// An observed pair violates the exact local singleton bounds.
    IncompatiblePair,
    /// The observations force a singular (or nonpositive) known principal block.
    NotPositiveDefinite,
    /// At least one known mutual is irrational. This is an arithmetic HOLD.
    NonRationalMutual,
    /// Known rational blocks are admissible, but no passive completion exists.
    NoPassiveCompletion,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FivePortSupport {
    /// Directed neighboring binary64s around each exact endpoint. None
    /// inside a bracket denotes overflow on that side, not infinite support.
    pub lower: [Option<f64>; 2],
    pub upper: [Option<f64>; 2],
    /// These flags describe the exact endpoints, not their floating displays.
    pub lower_attained: bool,
    pub upper_attained: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FivePortForecast {
    pub status: FivePortStatus,
    /// AB=0, AC=1, BC=2. mutual_ohm is the open-circuit Z entry of this pair,
    /// NOT its pair conductance and NOT the resistance of an internal wire.
    pub missing_pair: usize,
    pub mutual_ohm: Option<FivePortSupport>,
    pub triple_s: Option<FivePortSupport>,
    // Keep exact endpoints private and independent of editable display fields.
    exact: Option<Box<FrozenFive>>,
}

/// Conditional on the frozen calibration and a newly observed missing pair.
/// If both supports are absent, no calibrated network matches the pair band.
/// A present support is sharp, including its exact endpoint attainment.
#[derive(Clone, Debug, PartialEq)]
pub struct FivePortPairCondition {
    /// Mutual impedance of the pair, not its resistance at tied voltage.
    pub mutual_ohm: Option<FivePortSupport>,
    pub conditional_triple_s: Option<FivePortSupport>,
}

/// Compatibility with the entire calibrated family. Separate marginal hits
/// do not imply that one circuit can give both held readings.
#[derive(Clone, Debug, PartialEq)]
pub struct FivePortJointScore {
    pub pair_intersects: bool,
    pub triple_intersects: bool,
    pub joint_intersects: bool,
    /// Uses the pair only; it is the same for every held triple band.
    pub conditional_triple_s: Option<FivePortSupport>,
}

#[derive(Clone, Debug, PartialEq)]
struct FrozenFive {
    b: Rat,
    c: Rat,
    feasible: Range,
    num: [Rat; 3],
    den: [Rat; 3],
    triple: Range,
}

fn observation(band: [f64; 2]) -> Result<[Rat; 2], String> {
    let [lo, hi] = band;
    if !(lo.is_finite() && hi.is_finite() && lo > 0. && lo <= hi) {
        return Err("held conductance band must be finite, positive, and ordered".into());
    }
    Ok([Rat::from_f64(lo), Rat::from_f64(hi)])
}

impl FrozenFive {
    // On the physical 0 <= t <= min(b,c), the tied-pair conductance
    // P(t)=(b+c-2t)/(bc-t²) strictly decreases through its attained domain:
    // P'=-2(b-t)(c-t)/(bc-t²)². If b=c, use the continuous extension at
    // t=b *only* to invert the full local range. The calibrated SPD family
    // already excludes that singular t, and the intersection retains this.
    fn restrict_pair(&self, [lo, hi]: [Rat; 2]) -> Result<Option<Range>, String> {
        let one = Rat::from_i64(1);
        let sb = one.div(&self.b);
        let sc = one.div(&self.c);
        let high = hi.min(sb.add(&sc));
        let low = lo.max(sb.max(sc));
        if low > high { return Ok(None); }
        // The minus square root is the unique passive branch. Clip to the
        // local conductance range BEFORE creating square roots: an observation
        // can bracket the whole feasible region even if its edges are outside.
        let inverse = |g: &Rat| -> Result<Quad, String> {
            let w = one.div(g);
            let rad = self.b.sub(&w).mul(&self.c.sub(&w));
            Ok(QuadField::new(rad)?.element(w, Rat::from_i64(-1)))
        };
        let mut t = self.feasible.clone();
        t.lower(inverse(&high)?, true);
        t.upper(inverse(&low)?, true);
        Ok(t.valid().then_some(t))
    }
}

impl FivePortForecast {
    /// Frozen, exact overlap with a closed, finite positive held ABC band in S.
    /// None means no forecast was projected (consult status); false is an
    /// actual disjointness result, including an excluded equality endpoint.
    pub fn intersects_triple(&self, band: [f64; 2]) -> Result<Option<bool>, String> {
        let o = observation(band)?;
        Ok(self.exact.as_ref().map(|f| f.triple.hits(&o)))
    }

    /// A label-free refinement: condition only on the previously missing pair,
    /// then predict ABC. The unconditioned forecast is not changed.
    /// Outer None: no forecast was issued. Both inner fields None: a valid
    /// issued family exists, but no member fits this pair observation.
    pub fn condition_pair_band(&self, missing_pair_s: [f64; 2])
        -> Result<Option<FivePortPairCondition>, String>
    {
        let band = observation(missing_pair_s)?;
        let Some(f) = &self.exact else { return Ok(None); };
        let t = f.restrict_pair(band)?;
        let triple = match &t {
            Some(r) => Some(terminal_range(r, &f.num, &f.den)?.view()),
            None => None,
        };
        Ok(Some(FivePortPairCondition {
            mutual_ohm: t.as_ref().map(Range::view), conditional_triple_s: triple,
        }))
    }

    /// Intersect a closed held (missing pair, ABC) rectangle with the frozen
    /// family, not with the Cartesian product of its two projections. The
    /// two readouts must be possible at the same exact t; it need not be a
    /// binary64 number. Does not refit the five calibration readings.
    pub fn score_held_pair_triple(&self, missing_pair_s: [f64; 2], triple_s: [f64; 2])
        -> Result<Option<FivePortJointScore>, String>
    {
        let pair = observation(missing_pair_s)?;
        let triple = observation(triple_s)?;
        let Some(f) = &self.exact else { return Ok(None); };
        let conditioned = match f.restrict_pair(pair)? {
            Some(t) => Some(terminal_range(&t, &f.num, &f.den)?),
            None => None,
        };
        Ok(Some(FivePortJointScore {
            pair_intersects: conditioned.is_some(),
            triple_intersects: f.triple.hits(&triple),
            joint_intersects: conditioned.as_ref().is_some_and(|r| r.hits(&triple)),
            conditional_triple_s: conditioned.as_ref().map(Range::view),
        }))
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Range {
    lo: Quad,
    hi: Quad,
    lc: bool,
    hc: bool,
}

impl Range {
    fn lower(&mut self, v: Quad, closed: bool) {
        match v.cmp(&self.lo) {
            Greater => { self.lo = v; self.lc = closed; }
            Equal => self.lc &= closed,
            Less => {}
        }
    }

    fn upper(&mut self, v: Quad, closed: bool) {
        match v.cmp(&self.hi) {
            Less => { self.hi = v; self.hc = closed; }
            Equal => self.hc &= closed,
            Greater => {}
        }
    }

    fn hits(&self, [lo, hi]: &[Rat; 2]) -> bool {
        let a = self.lo.rational_like(lo.clone());
        let b = self.lo.rational_like(hi.clone());
        (self.lo < b || self.lo == b && self.lc)
            && (self.hi > a || self.hi == a && self.hc)
    }

    fn valid(&self) -> bool {
        self.lo < self.hi || self.lo == self.hi && self.lc && self.hc
    }

    fn view(&self) -> FivePortSupport {
        FivePortSupport {
            lower: self.lo.bracket(),
            upper: self.hi.bracket(),
            lower_attained: self.lc,
            upper_attained: self.hc,
        }
    }
    // m*t + k >= 0: an identically zero constraint does not trim the domain.
    fn affine(&mut self, m: &Rat, k: &Rat) -> bool {
        match m.sign() {
            Equal => return k.sign() != Less && self.valid(),
            dir => {
                let root = self.lo.rational_like(Rat::from_i64(0).sub(k).div(m));
                if dir == Greater { self.lower(root, true); } else { self.upper(root, true); }
            }
        }
        self.valid()
    }
    // -h*t² + g*t + k >= 0 (strict=true: > 0); h positive.
    fn concave(&mut self, h: &Rat, g: &Rat, k: &Rat, strict: bool) -> bool {
        let center = g.div(&h.add(h));
        let rad = center.mul(&center).add(&k.div(h));
        if rad.sign() == Less || strict && rad.sign() == Equal { return false; }
        let f = QuadField::new(rad).expect("nonnegative discriminant");
        self.lower(f.element(center.clone(), Rat::from_i64(-1)), !strict);
        self.upper(f.element(center, Rat::from_i64(1)), !strict);
        self.valid()
    }
}

fn sq(x: &Rat) -> Rat { x.mul(x) }

/// Coefficients in ascending order.
fn value(poly: &[Rat; 3], t: &Quad) -> Quad {
    t.rational_like(poly[2].clone()).mul(t).add(&t.rational_like(poly[1].clone()))
        .mul(t).add(&t.rational_like(poly[0].clone()))
}
fn slope(poly: &[Rat; 3], t: &Quad) -> Quad {
    t.rational_like(poly[2].add(&poly[2])).mul(t).add(&t.rational_like(poly[1].clone()))
}

fn terminal(t: &Quad, num: &[Rat; 3], den: &[Rat; 3]) -> Result<Quad, String> {
    let zero = t.rational_like(Rat::from_i64(0));
    let n = value(num, t);
    let d = value(den, t);
    if d != zero { return Ok(n.div(&d)); }
    // On a feasible interior, shunts h=Y*1 >=0 satisfy Z*h=1. Z has
    // nonnegative entries, so h_i <= 1/Z_ii. Thus all-on G has a finite
    // limit, and N must vanish at this boundary too. The two known 2x2
    // minors are strictly positive, so the determinant roots are distinct.
    let dp = slope(den, t);
    if n != zero || dp == zero { return Err("inconsistent singular completion limit".into()); }
    Ok(slope(num,t).div(&dp))
}

// G(t) is continuous and nonincreasing. A nonconstant rational response
// cannot be flat on an open subinterval. Different endpoint radicals can be
// compared exactly; they are never combined in mixed-field arithmetic.
fn terminal_range(feasible: &Range, num: &[Rat; 3], den: &[Rat; 3]) -> Result<Range, String> {
    let lo = terminal(&feasible.hi, num, den)?;
    let hi = terminal(&feasible.lo, num, den)?;
    let flat = lo == hi;
    Ok(Range { lo, hi, lc: flat || feasible.hc, hc: flat || feasible.lc })
}

/// solos [A,B,C], pair slots [AB,AC,BC], conductances in siemens. Supply
/// exactly two pair observations. Inputs describe one open-boundary map at
/// one bias regime; no midpoint, tolerance or estimated root is substituted.
pub fn forecast_reciprocal_five_port(
    singles_s: [f64; 3],
    pairs_s: [Option<f64>; 3],
) -> Result<FivePortForecast, String> {
    if pairs_s.iter().filter(|p| p.is_none()).count() != 1 {
        return Err("five-mask input requires exactly two observed pairs".into());
    }
    if singles_s.iter().chain(pairs_s.iter().flatten()).any(|x| !x.is_finite() || *x <= 0.) {
        return Err("observed conductances must be finite and strictly positive".into());
    }
    let missing = pairs_s.iter().position(Option::is_none).unwrap();
    let undecided = |status| FivePortForecast {
        status, missing_pair: missing, mutual_ohm: None, triple_s: None, exact: None,
    };
    let one = Rat::from_i64(1);
    let zero = Rat::from_i64(0);
    let s = singles_s.map(Rat::from_f64);
    let p = pairs_s.map(|x| x.map(Rat::from_f64));
    let diag = s.clone().map(|v| one.div(&v));
    for (pair, (i,j)) in p.iter().zip(PAIRS) {
        if let Some(g) = pair {
            if g < &s[i] || g < &s[j] || g > &s[i].add(&s[j]) {
                return Ok(undecided(FivePortStatus::IncompatiblePair));
            }
        }
    }
    // A locally singular observed block refutes SPD even if another pair
    // would by itself require an irrational root.
    for (g, (i,j)) in p.iter().zip(PAIRS) {
        if g.as_ref() == Some(&s[i]) && s[i] == s[j] {
            return Ok(undecided(FivePortStatus::NotPositiveDefinite));
        }
    }
    let (bi, ci) = PAIRS[missing];
    let ai = 3-bi-ci;
    let (a,b,c) = (&diag[ai], &diag[bi], &diag[ci]);
    let known_mutual = |i:usize,j:usize| -> Option<Rat> {
        let index = PAIRS.iter().position(|&(k,l)| (i == k && j == l) || (i == l && j == k))?;
        let w = one.div(p[index].as_ref()?);
        let r = diag[i].sub(&w).mul(&diag[j].sub(&w)).sqrt_exact()?;
        Some(w.sub(&r))
    };
    let (Some(d),Some(e)) = (known_mutual(ai,bi),known_mutual(ai,ci)) else {
        return Ok(undecided(FivePortStatus::NonRationalMutual));
    };
    let ab = a.mul(b).sub(&sq(&d));
    let ac = a.mul(c).sub(&sq(&e));
    if ab <= zero || ac <= zero { return Ok(undecided(FivePortStatus::NotPositiveDefinite)); }
    let f = QuadField::new(zero.clone())?;
    let mut feasible = Range { lo:f.rational(zero.clone()), hi:f.rational(b.min(c).clone()), lc:true, hc:true };
    let de = d.mul(&e);
    let cd = c.mul(&d);
    let be = b.mul(&e);
    let de2 = de.add(&de);
    let bc = b.mul(c);
    let dk = c.mul(&ab).sub(&b.mul(&sq(&e)));
    let rg = d.add(&e);
    let rk = bc.sub(&cd).sub(&be);
    let r1k = ac.sub(&cd).add(&de);
    let r2k = ab.sub(&be).add(&de);
    // Off-diagonal adjugate signs, the two affine shunt constraints,
    // the first shunt's concave constraint, and the strict determinant.
    let ok = feasible.affine(a, &zero.sub(&de))
        && feasible.affine(&zero.sub(&e), &cd) && feasible.affine(&zero.sub(&d), &be)
        && feasible.affine(&e.sub(a), &r1k) && feasible.affine(&d.sub(a), &r2k)
        && feasible.concave(&one, &rg, &rk, false)
        && feasible.concave(a, &de2, &dk, true);
    if !ok { return Ok(undecided(FivePortStatus::NoPassiveCompletion)); }
    let den = [dk, de2, zero.sub(a)];
    let ng = rg.sub(a);
    let num = [rk.add(&r1k).add(&r2k), ng.add(&ng), Rat::from_i64(-1)];
    let triple = terminal_range(&feasible, &num, &den)?;
    Ok(FivePortForecast {
        status: FivePortStatus::Projected, missing_pair: missing,
        mutual_ohm: Some(feasible.view()), triple_s: Some(triple.view()),
        exact: Some(Box::new(FrozenFive {
            b: b.clone(), c: c.clone(), feasible, num, den, triple,
        })),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(s: [f64; 3], x: f64, y: f64) -> FivePortForecast {
        forecast_reciprocal_five_port(s, [Some(x), Some(y), None]).unwrap()
    }
    fn n(x: i64) -> Rat { Rat::from_i64(x) }
    fn frac(a: i64, b: i64) -> Rat { n(a).div(&n(b)) }
    fn exact(x: f64) -> [Option<f64>; 2] { [Some(x); 2] }

    #[test]
    fn open_singular_limit_closed_passive_edge_and_permutations() {
        // Two different forward circuits: (ground shunts 51,68,68; edges
        // 68/3,68/3,0 S) and (all shunts 170/3; all edges 170/9 S). They
        // give the SAME five given integers but ABC=187 and 170 S.
        for m in 0..3 {
            let mut p = [Some(136.); 3]; p[m] = None;
            let out = forecast_reciprocal_five_port([85.;3], p).unwrap();
            assert_eq!(out.status, FivePortStatus::Projected);
            assert_eq!(out.missing_pair, m);
            let t = out.mutual_ohm.unwrap();
            assert_eq!(t.lower, frac(1,1360).bracket());
            assert_eq!(t.upper, frac(1,85).bracket());
            assert!(t.lower_attained && !t.upper_attained);
            let z = out.triple_s.unwrap();
            assert_eq!(z.lower, exact(136.));
            assert_eq!(z.upper, exact(187.));
            assert!(!z.lower_attained && z.upper_attained);
        }
        let f = run([5.;3],8.,8.);
        // Exact general range is (8,11] S, not the narrower tree family.
        for (v,hit) in [(8.,false),(f64::from_bits(8_f64.to_bits()+1),true),
                         (10.5,true),(11.,true),(f64::from_bits(11_f64.to_bits()+1),false)] {
            assert_eq!(f.intersects_triple([v,v]).unwrap(),Some(hit));
        }
    }

    #[test]
    fn a_flat_all_on_response_is_attained_even_at_an_open_parameter_side() {
        // B and C reach ground only through A. t in [1,2) but G=1 throughout.
        let q = run([1.,0.5,0.5],1.,1.);
        assert_eq!(q.status, FivePortStatus::Projected);
        let t = q.mutual_ohm.unwrap();
        assert_eq!((t.lower,t.upper,t.lower_attained,t.upper_attained),(exact(1.),exact(2.),true,false));
        let z = q.triple_s.unwrap();
        assert_eq!((z.lower,z.upper,z.lower_attained,z.upper_attained),(exact(1.),exact(1.),true,true));
    }

    #[test]
    fn one_zero_edge_observation_can_force_a_unique_missing_mutual() {
        let q = run([3.;3],6.,4.);
        let t = q.mutual_ohm.unwrap();
        assert_eq!((t.lower,t.upper,t.lower_attained,t.upper_attained),(exact(0.),exact(0.),true,true));
        assert_eq!(q.triple_s.unwrap().lower,exact(7.));
    }

    #[test]
    fn active_quadratic_shunt_boundary_is_closed_and_not_rounded() {
        // Before scaling by 330 S: (a,b,c,d,e)=(3,1,2,1/2,3/2).
        // Nonnegative ground shunt at A requires t >= 1-sqrt(1/2);
        // nonpositive Y_AB independently forces t <= 2/3.
        let q=run([110.,330.,165.],360.,176.);
        let field=QuadField::new(frac(1,2)).unwrap();
        let t=field.element(n(1),n(-1));
        let tm=q.mutual_ohm.as_ref().unwrap();
        assert_eq!(tm.lower,t.div(&field.rational(n(330))).bracket());
        assert_eq!(tm.upper,frac(1,495).bracket());
        assert!(tm.lower_attained && tm.upper_attained);
        let output=q.triple_s.as_ref().unwrap();
        assert_eq!(output.lower,frac(2552,7).bracket());
        // Independent closed form at t=1-sqrt(1/2).
        let high=field.element(n(6),n(16)).div(&field.element(n(1),n(18))).mul(&field.rational(n(330)));
        assert_eq!(output.upper,high.bracket());
        assert!(output.lower_attained && output.upper_attained);
        let displayed=output.upper.map(Option::unwrap);
        assert!(displayed[0]<displayed[1]);
        assert_eq!(q.intersects_triple([displayed[1];2]).unwrap(),Some(false));
        assert_eq!(q.intersects_triple([displayed[0];2]).unwrap(),Some(true));
    }

    #[test]
    fn two_locally_valid_pairs_can_have_no_joint_passive_completion() {
        // Local blocks [[2,1],[1,1]] are positive definite. The first row
        // requires -(t-1)^2>=0, but t=1 is a singular full matrix.
        let q=run([0.5,1.,1.],1.,1.);
        assert_eq!(q.status,FivePortStatus::NoPassiveCompletion);
        assert!(q.mutual_ohm.is_none() && q.triple_s.is_none());
        assert_eq!(q.intersects_triple([1.,2.]).unwrap(),None);
    }

    #[test]
    fn certified_local_failures_precede_arithmetic_holds() {
        assert_eq!(run([1.,1.,2.],1.5,2.5).status,FivePortStatus::NonRationalMutual);
        assert_eq!(run([1.,1.,2.],1.,2.5).status,FivePortStatus::NotPositiveDefinite);
        assert_eq!(run([1.,1.,2.],2.5,2.5).status,FivePortStatus::IncompatiblePair);
        let big=2f64.powi(52);
        assert_eq!(run([big,1.5,1.],big+2.,big).status,FivePortStatus::IncompatiblePair);
    }

    #[test]
    fn nonpositive_and_malformed_cardinality_are_not_physical_rejections() {
        for p in [[None;3],[Some(1.),None,None],[Some(2.);3]] {
            assert!(forecast_reciprocal_five_port([1.;3],p).is_err());
        }
        for bad in [f64::NAN,f64::INFINITY,0.,-1.] {
            assert!(forecast_reciprocal_five_port([bad,1.,1.],[None,Some(2.),Some(2.)]).is_err());
            assert!(forecast_reciprocal_five_port([1.;3],[None,Some(bad),Some(2.)]).is_err());
        }
        let q=run([1.;3],2.,2.);
        for band in [[-1.,1.],[0.,0.],[1.,0.5],[1.,f64::INFINITY]] {
            assert!(q.intersects_triple(band).is_err());
        }
    }

    #[test]
    fn subnormal_and_finite_readouts_with_overflowing_endpoint() {
        let tiny=f64::from_bits(1);
        let small=run([tiny;3],2.*tiny,2.*tiny);
        assert_eq!(small.triple_s.as_ref().unwrap().lower,exact(2.*tiny));
        assert_eq!(small.triple_s.as_ref().unwrap().upper,exact(3.*tiny));
        assert_eq!(small.intersects_triple([2.*tiny;2]).unwrap(),Some(false));
        let high=run([f64::MAX/2.;3],f64::MAX,f64::MAX);
        assert_eq!(high.triple_s.as_ref().unwrap().lower,exact(f64::MAX));
        assert_eq!(high.triple_s.as_ref().unwrap().upper,[Some(f64::MAX),None]);
        assert_eq!(high.intersects_triple([f64::MAX;2]).unwrap(),Some(false));
    }

    #[test]
    fn same_five_can_reject_a_fictitious_held_pair_triple() {
        for omitted in 0..3 {
            let mut pairs = [Some(136.); 3];
            pairs[omitted] = None;
            let f = forecast_reciprocal_five_port([85.; 3], pairs).unwrap();
            let both = f.condition_pair_band([136., 160.]).unwrap().unwrap();
            let support = both.conditional_triple_s.unwrap();
            assert_eq!((support.lower, support.upper),(exact(170.),exact(187.)));
            assert!(support.lower_attained && support.upper_attained);
            for (pair, abc, joint) in [(160.,187.,true),(136.,170.,true),(160.,170.,false),(136.,187.,false)] {
                let test = f.score_held_pair_triple([pair;2],[abc;2]).unwrap().unwrap();
                assert!(test.pair_intersects && test.triple_intersects);
                assert_eq!(test.joint_intersects, joint);
                assert_eq!(test.conditional_triple_s,
                           f.condition_pair_band([pair;2]).unwrap().unwrap().conditional_triple_s);
            }
        }
    }

    #[test]
    fn all_parameter_intersections_preserve_singular_open_and_flat_limits() {
        let f = run([5.;3],8.,8.);
        // BC has open lower limit 5; inputs outside the entire local range
        // may bracket it. Never take sqrt of an out-of-domain band edge.
        let all = f.condition_pair_band([f64::from_bits(1), f64::MAX]).unwrap().unwrap();
        assert_eq!(all.conditional_triple_s, f.triple_s);
        assert_eq!(all.mutual_ohm, f.mutual_ohm);
        let edge = f.score_held_pair_triple([1.,5.],[8.,11.]).unwrap().unwrap();
        assert!(!edge.pair_intersects && edge.triple_intersects && !edge.joint_intersects);
        let near = f64::from_bits(5_f64.to_bits()+1);
        let hit = f.condition_pair_band([5.,near]).unwrap().unwrap().conditional_triple_s.unwrap();
        assert_eq!(hit.lower,exact(8.));
        assert!(!hit.lower_attained && hit.upper_attained);
        assert!(!f.score_held_pair_triple([5.,near],[8.;2]).unwrap().unwrap().joint_intersects);

        let flat = run([1.,0.5,0.5],1.,1.);
        // G=1 is attained for all t in [1,2), but the local BC limit
        // 1/2 at t=2 is still not attainable.
        let hs = flat.score_held_pair_triple([0.5, 0.625],[1.;2]).unwrap().unwrap();
        assert!(hs.joint_intersects);
        let point = hs.conditional_triple_s.unwrap();
        assert_eq!((point.lower,point.upper,point.lower_attained,point.upper_attained),
                   (exact(1.),exact(1.),true,true));
        assert!(!flat.score_held_pair_triple([0.125,0.5],[1.;2]).unwrap().unwrap().joint_intersects);
    }

    #[test]
    fn inverse_of_held_pair_can_lie_in_a_different_quadratic_field() {
        // Strictly inside the first-shunt boundary involving sqrt(2), a held
        // BC=375 fixes 330*t=(22-2*sqrt(21))/25. Independent substitution
        // in the full 3x3 cofactor ratio gives the following held ABC.
        let f = run([110.,330.,165.],360.,176.);
        let pred = f.condition_pair_band([375.;2]).unwrap().unwrap();
        let field = QuadField::new(n(21)).unwrap();
        let t = field.element(frac(22,8250),frac(-2,8250)).bracket();
        assert_eq!(pred.mutual_ohm.unwrap().lower,t);
        let value = field.element(frac(1575816,2957),frac(-99264,2957));
        let box_ = pred.conditional_triple_s.unwrap();
        assert_eq!(box_.lower, value.bracket());
        assert_eq!(box_.upper, value.bracket());
        assert!(box_.lower_attained && box_.upper_attained);
        let bracket = box_.lower.map(Option::unwrap);
        assert!(bracket[0] < bracket[1]);
        for x in bracket {
            let eval = f.score_held_pair_triple([375.;2],[x;2]).unwrap().unwrap();
            assert!(eval.pair_intersects && eval.triple_intersects && !eval.joint_intersects);
        }
        assert!(f.score_held_pair_triple([375.;2],bracket).unwrap().unwrap().joint_intersects);
    }

    #[test]
    fn a_measured_port_can_be_a_junction_at_attained_local_pair_floor() {
        // Transfer through common port A is zero. B(1 S), C(0.5 S)
        // can reach t=1 Ω without singularity: their attained local floor
        // is exactly 1 S. Together with the disconnected A this gives 3 S.
        let f=run([2.,1.,0.5],3.,2.5);
        let found=f.score_held_pair_triple([1.;2],[3.;2]).unwrap().unwrap();
        assert!(found.joint_intersects);
        assert_eq!(found.conditional_triple_s.unwrap().lower,exact(3.));
        // When the frozen family already forces one t, both held quantities
        // agree or disagree without creating a new feasible t interval.
        let single=run([3.;3],6.,4.);
        for (p,h,flags) in [(6.,7.,(true,true,true)),(5.,7.,(false,true,false)),
                            (6.,6.,(true,false,false)),(5.,6.,(false,false,false))] {
            let v=single.score_held_pair_triple([p;2],[h;2]).unwrap().unwrap();
            assert_eq!((v.pair_intersects,v.triple_intersects,v.joint_intersects),flags);
        }
    }

    #[test]
    fn empty_calibration_invalid_observations_and_edited_display_are_distinct() {
        for (s,x,y) in [([0.5,1.,1.],1.,1.),([1.,1.,2.],1.5,2.5)] {
            let f=run(s,x,y);
            assert!(f.condition_pair_band([1.,2.]).unwrap().is_none());
            assert!(f.score_held_pair_triple([1.,2.],[1.,2.]).unwrap().is_none());
            for bad in [[0.,1.],[-1.,1.],[2.,1.],[1.,f64::INFINITY],[f64::NAN,1.]] {
                assert!(f.score_held_pair_triple(bad,[1.,2.]).is_err());
                assert!(f.score_held_pair_triple([1.,2.],bad).is_err());
                assert!(f.condition_pair_band(bad).is_err());
            }
        }
        let mut f=run([85.;3],136.,136.);
        f.triple_s=None; f.mutual_ohm=None; f.missing_pair=0;
        assert!(f.score_held_pair_triple([160.;2],[187.;2]).unwrap().unwrap().joint_intersects);
        // Unconditioned range is still frozen even after multiple scores.
        assert_eq!(f.intersects_triple([170.;2]).unwrap(),Some(true));
    }

    #[test]
    fn closed_form_oracle_for_independently_varied_band_rectangles() {
        // For the two 136 S pair measurements and identical 85 S solos,
        // eliminating the mutual gives ABC=85+765*p/(1360-p), 85<p<=160.
        let f=run([85.;3],136.,136.);
        let g=|p:i64| n(85).add(&n(765*p).div(&n(1360-p)));
        let bands=[(84,85),(85,85),(85,86),(84,161),(86,86),(136,136),
                   (136,159),(159,160),(160,160),(160,161),(161,162)];
        let ys=[(100,135),(136,136),(135,137),(138,147),(169,170),
                (170,170),(171,186),(187,187),(187,188),(188,190)];
        for (l,h) in bands {
            let clipped_lo=l.max(85);
            let clipped_hi=h.min(160);
            let pair=clipped_hi>85 && clipped_lo<=clipped_hi;
            for (a,b) in ys {
                let expected=pair && (n(b)>g(clipped_lo) || (clipped_lo>85 && n(b)==g(clipped_lo)))
                    && n(a)<=g(clipped_hi);
                let got=f.score_held_pair_triple([l as f64,h as f64],[a as f64,b as f64]).unwrap().unwrap();
                assert_eq!(got.pair_intersects,pair);
                assert_eq!(got.triple_intersects,b>136 && a<=187);
                assert_eq!(got.joint_intersects,expected,"pair {l}..{h} triple {a}..{b}");
            }
        }
    }
}
