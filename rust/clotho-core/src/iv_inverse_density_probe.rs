//! Choose one controlled current-density measurement to tighten a *particular*
//! inverse-current target. The caller fixes the target voltage, a closed prior
//! interval for its current, and the list of permissible densities before the
//! measurement. The assumptions are a known, positive effective area, exact
//! control of the stated density, a strictly increasing terminal V(I) on the
//! relevant domain, and a noiseless three-way terminal-voltage comparison.
//! Nominal area, uncertain achieved current, noisy/order-ambiguous signs,
//! compliance and comparisons made on a different history are not covered.
//!
//! For [L,H], A>0 and t=A*J, put c=clamp(t,L,H). The left/right outcome
//! widths are c-L and H-c (an impossible outcome contributes zero). Equality
//! yields width zero. Their maximum is the sharp worst-case diameter of the
//! surviving *real* current set: for an open endpoint this is a supremum.
//! Out-of-bracket probes cannot improve it. For finite binary64 input we
//! compare exact real dyadics, not the rounded product, rounded midpoint or
//! displayed output intervals. Units must be consistent (e.g. µA, µm²,
//! µA/µm²); no conversion, interpolation, probe execution, or fit occurs.

use std::cmp::Ordering;
use std::collections::BTreeSet;

/// An independently available setting. Different IDs may use the same density.
#[derive(Clone, Debug, PartialEq)]
pub struct DensityProbeCandidate {
    pub id: String,
    pub density: f64,
}

/// Position of the exact product A*J relative to the closed prior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutLocation {
    Below,
    AtLower,
    Interior,
    AtUpper,
    Above,
    AtSingleton,
}

/// For all numeric enclosures below, [lower,upper] are the *nearest outward*
/// binary64 neighbors. Equal finite ends certify exact representability.
/// None in the lower/upper slot means no finite lower/upper bound exists.
#[derive(Clone, Debug, PartialEq)]
pub struct DensityProbeScore {
    pub id: String,
    pub density: f64,
    pub current_cut: [Option<f64>; 2],
    pub location: CutLocation,
    pub left_width: [Option<f64>; 2],
    pub right_width: [Option<f64>; 2],
    pub worst_width: [Option<f64>; 2],
    /// True only if the exact cut equals the real midpoint (not merely if the
    /// floating point product rounds to it or the prior has zero width).
    pub is_exact_bisector: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DensityProbePlan {
    pub prior_current: [f64; 2],
    pub effective_area: f64,
    /// Ascending exact worst width, then lexical ID. Displayed enclosures can
    /// coincide even when the exact scores differ.
    pub ranked: Vec<DensityProbeScore>,
    /// All exact minimizers in lexical order; no floating tolerance is used.
    pub best_ids: Vec<String>,
}

/// Measured terminal voltage *at the controlled density*, compared to the
/// preregistered target. Below means the target current is strictly *larger*.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoltageRelation {
    Below,
    Equal,
    Above,
}

/// Prior endpoints are closed. A Cut endpoint refers to the exact real A*J,
/// not to its floating representation in `outer_current`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensityProbeBound {
    PriorLower,
    PriorUpper,
    CutOpen,
    CutClosed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DensityProbeSupport {
    /// A closed, representable enclosure, not necessarily the exact support.
    pub outer_current: [f64; 2],
    pub lower: DensityProbeBound,
    pub upper: DensityProbeBound,
    pub current_cut: [Option<f64>; 2],
}

const MAX_CANDIDATES: usize = 4_096;

// The minimum positive binary64 is 2^-1074, so any finite binary64 product
// is an integer multiple of 2^-2148. A finite product has magnitude <2^2048;
// 66 words cover exponents -2148..2075. Widths subtract two finite support
// bounds (magnitude <2^1025). This exact fixed lattice has no dynamic scale
// or arbitrary precision dependencies, including at the binary64 extremes.
const BASE: i32 = -2148;
const WORDS: usize = 66;
const FRAC: u64 = (1_u64 << 52) - 1;

#[derive(Clone, Eq, PartialEq)]
struct Mag([u64; WORDS]);

impl Ord for Mag {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }
}
impl PartialOrd for Mag {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}

impl Mag {
    fn zero() -> Self { Self([0; WORDS]) }

    fn from_scaled(sig: u128, exp: i32) -> Self {
        let mut out = Self::zero();
        let shift = (exp - BASE) as usize;
        let (pos, off) = (shift / 64, shift % 64);
        for (i, word) in [sig as u64, (sig >> 64) as u64].iter().copied().enumerate() {
            if word == 0 { continue; }
            out.0[pos + i] |= word << off;
            if off != 0 { out.0[pos + i + 1] |= word >> (64 - off); }
        }
        out
    }

    fn add(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        let mut carry = 0_u128;
        for ((dst, &a), &b) in out.0.iter_mut().zip(&self.0).zip(&rhs.0) {
            let total = u128::from(a) + u128::from(b) + carry;
            *dst = total as u64;
            carry = total >> 64;
        }
        debug_assert_eq!(carry, 0);
        out
    }

    fn sub(&self, rhs: &Self) -> Self {
        debug_assert!(self >= rhs);
        let mut out = Self::zero();
        let mut borrow = false;
        for ((dst, &a), &b) in out.0.iter_mut().zip(&self.0).zip(&rhs.0) {
            let (v, one) = a.overflowing_sub(b);
            let (v, two) = v.overflowing_sub(u64::from(borrow));
            *dst = v;
            borrow = one || two;
        }
        debug_assert!(!borrow);
        out
    }

    /// Low 64 bits of self >> shift.
    fn shifted_word(&self, shift: usize) -> u64 {
        let i = shift / 64;
        let s = shift % 64;
        let low = self.0[i] >> s;
        if s == 0 || i + 1 == WORDS { low } else { low | (self.0[i + 1] << (64 - s)) }
    }

    fn has_bits_below(&self, shift: usize) -> bool {
        let (i, s) = (shift / 64, shift % 64);
        self.0[..i].iter().any(|&v| v != 0)
            || (s != 0 && self.0[i] & ((1_u64 << s) - 1) != 0)
    }

    fn enclosure(&self) -> [Option<f64>; 2] {
        let Some(i) = self.0.iter().rposition(|&v| v != 0) else {
            return [Some(0.0), Some(0.0)];
        };
        let top = i * 64 + (63 - self.0[i].leading_zeros() as usize);
        let exponent = top as i32 + BASE;
        if exponent > 1023 { return [Some(f64::MAX), None]; }
        let (shift, bits) = if exponent < -1022 {
            // The subnormal lattice, including the interval below min_subnormal.
            let s = (-1074 - BASE) as usize;
            (s, self.shifted_word(s))
        } else {
            let s = top - 52;
            (s, (((exponent + 1023) as u64) << 52) | (self.shifted_word(s) & FRAC))
        };
        let lower = Some(f64::from_bits(bits));
        if !self.has_bits_below(shift) { return [lower, lower]; }
        let upper = if bits == f64::MAX.to_bits() { None } else { Some(f64::from_bits(bits + 1)) };
        [lower, upper]
    }
}

fn parts(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    if raw_exp == 0 { (bits & FRAC, -1074) }
    else { ((bits & FRAC) | (1_u64 << 52), raw_exp - 1075) }
}

struct Signed { neg: bool, mag: Mag }

impl Signed {
    fn scalar(x: f64) -> Self {
        let (m, e) = parts(x);
        Self { neg: x < 0.0, mag: Mag::from_scaled(m.into(), e) }
    }

    fn product(a: f64, j: f64) -> Self {
        let (m, e) = parts(a);
        let (n, f) = parts(j);
        Self { neg: j < 0.0, mag: Mag::from_scaled(u128::from(m) * u128::from(n), e + f) }
    }

    fn cmp(&self, rhs: &Self) -> Ordering {
        match (self.neg, rhs.neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (true, true) => rhs.mag.cmp(&self.mag),
            (false, false) => self.mag.cmp(&rhs.mag),
        }
    }

    /// Requires hi >= lo; canonical zero has positive sign.
    fn width(hi: &Self, lo: &Self) -> Mag {
        debug_assert!(hi.cmp(lo) != Ordering::Less);
        match (hi.neg, lo.neg) {
            (false, false) => hi.mag.sub(&lo.mag),
            (true, true) => lo.mag.sub(&hi.mag),
            (false, true) => hi.mag.add(&lo.mag),
            (true, false) => unreachable!("ordered zero-canonical endpoints"),
        }
    }

    fn enclosure(&self) -> [Option<f64>; 2] {
        let [lo, hi] = self.mag.enclosure();
        let negate = |x: f64| if x == 0.0 { 0.0 } else { -x };
        if self.neg { [hi.map(negate), lo.map(negate)] } else { [lo, hi] }
    }
}

fn prior(p: [f64; 2], area: f64) -> Result<(Signed, Signed), String> {
    if !area.is_finite() || area <= 0.0 {
        return Err("Effective area must be independently known, finite, and strictly positive".into());
    }
    if !p[0].is_finite() || !p[1].is_finite() || p[0] > p[1] {
        return Err("Inverse current prior must have ordered finite endpoints".into());
    }
    Ok((Signed::scalar(p[0]), Signed::scalar(p[1])))
}

fn cut_of(area: f64, density: f64) -> Result<Signed, String> {
    if !density.is_finite() { return Err("Controlled density must be finite".into()); }
    Ok(Signed::product(area, density))
}

fn locate(t: &Signed, lo: &Signed, hi: &Signed) -> CutLocation {
    let left = t.cmp(lo);
    let right = t.cmp(hi);
    match (left, right) {
        (Ordering::Less, _) => CutLocation::Below,
        (_, Ordering::Greater) => CutLocation::Above,
        (Ordering::Equal, Ordering::Equal) => CutLocation::AtSingleton,
        (Ordering::Equal, _) => CutLocation::AtLower,
        (_, Ordering::Equal) => CutLocation::AtUpper,
        _ => CutLocation::Interior,
    }
}

/// Rank only the supplied settings; the result does not assert a continuously
/// programmable ideal density. Candidate IDs must be unique, trimmed,
/// nonempty, printable (no controls), and at most 128 UTF-8 bytes.
pub fn rank_density_probes(
    prior_current: [f64; 2],
    effective_area: f64,
    candidates: &[DensityProbeCandidate],
) -> Result<DensityProbePlan, String> {
    let (lo, hi) = prior(prior_current, effective_area)?;
    if candidates.is_empty() || candidates.len() > MAX_CANDIDATES {
        return Err(format!("Expected 1..={MAX_CANDIDATES} available density probes"));
    }
    let mut ids = BTreeSet::new();
    let mut entries = Vec::with_capacity(candidates.len());
    for v in candidates {
        if v.id.is_empty() || v.id.len() > 128 || v.id.trim() != v.id
            || v.id.chars().any(char::is_control) || !ids.insert(v.id.as_str())
        {
            return Err("Density probe IDs must be valid and unique".into());
        }
        let t = cut_of(effective_area, v.density)?;
        let location = locate(&t, &lo, &hi);
        let clamped = match location { CutLocation::Below => &lo, CutLocation::Above => &hi, _ => &t };
        let left = Signed::width(clamped, &lo);
        let right = Signed::width(&hi, clamped);
        let is_exact_bisector = left == right && !matches!(location, CutLocation::Below | CutLocation::Above);
        let lw = left.enclosure();
        let rw = right.enclosure();
        let (worst, worst_width) = if left >= right { (left, lw) } else { (right, rw) };
        entries.push((worst, DensityProbeScore {
            id: v.id.clone(), density: v.density, current_cut: t.enclosure(),
            location, left_width: lw, right_width: rw, worst_width, is_exact_bisector,
        }));
    }
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.id.cmp(&b.1.id)));
    let best_ids = entries.iter().take_while(|(w, _)| w == &entries[0].0)
        .map(|(_, s)| s.id.clone()).collect();
    Ok(DensityProbePlan {
        prior_current, effective_area, best_ids,
        ranked: entries.into_iter().map(|(_, s)| s).collect(),
    })
}

/// Intersect the prior with exactly the set implied by a noiseless three-way
/// sign. None means that sign is logically impossible under these assumptions.
/// The exact endpoint tags are important: equality at a non-binary64 cut is
/// a real singleton even though the two outward floating bounds differ.
pub fn condition_density_probe(
    prior_current: [f64; 2],
    effective_area: f64,
    density: f64,
    relation: VoltageRelation,
) -> Result<Option<DensityProbeSupport>, String> {
    use DensityProbeBound::{CutClosed, CutOpen, PriorLower, PriorUpper};
    use VoltageRelation::{Above, Below, Equal};
    let (lo, hi) = prior(prior_current, effective_area)?;
    let t = cut_of(effective_area, density)?;
    let l = t.cmp(&lo);
    let r = t.cmp(&hi);
    let cut = t.enclosure();
    let data = match relation {
        Below if r != Ordering::Less => return Ok(None),
        Above if l != Ordering::Greater => return Ok(None),
        Equal if l == Ordering::Less || r == Ordering::Greater => return Ok(None),
        Below if l == Ordering::Less => (prior_current, PriorLower, PriorUpper),
        Above if r == Ordering::Greater => (prior_current, PriorLower, PriorUpper),
        // In each remaining case the cut lies in the finite prior, so both
        // neighboring endpoints exist. These are enclosures, not substitutes
        // for the signed strict/equality test above.
        Below => ([cut[0].unwrap(), prior_current[1]], CutOpen, PriorUpper),
        Above => ([prior_current[0], cut[1].unwrap()], PriorLower, CutOpen),
        Equal => ([cut[0].unwrap(), cut[1].unwrap()], CutClosed, CutClosed),
    };
    Ok(Some(DensityProbeSupport { outer_current: data.0, lower: data.1, upper: data.2, current_cut: cut }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(id: &str, density: f64) -> DensityProbeCandidate {
        DensityProbeCandidate { id: id.into(), density }
    }
    fn exact(x: f64) -> [Option<f64>; 2] { [Some(x), Some(x)] }

    #[test]
    fn target_center_beats_generic_density_midpoint_without_rounding_away_error() {
        // Synthetic, in µA, µm², and µA/µm². The ideal 1823/2304 has
        // denominator 2^8*9 in lowest terms and is not a binary64 command.
        // The actual f64 is *below* ideal; its exact 36*J is mid - 2^-49,
        // halfway between two binary64 currents. Rounded 36*J is mid.
        let p = [1810.0/64.0, 1836.0/64.0];
        let ideal_as_f64: f64 = 1823.0/2304.0;
        let mid = 1823.0_f64/64.0;
        let generic = 101.0/128.0;
        let gap = 2.0_f64.powi(-49);
        let next_density = f64::from_bits(ideal_as_f64.to_bits() + 1);
        let plan = rank_density_probes(p, 36.0, &[
            c("generic",generic), c("next-density",next_density), c("targeted",ideal_as_f64)
        ]).unwrap();
        assert_eq!(plan.best_ids, ["targeted"]);
        let s = &plan.ranked[0];
        assert_eq!(s.location, CutLocation::Interior);
        assert_eq!(36.0 * ideal_as_f64, mid);
        assert_eq!(s.current_cut, [Some(f64::from_bits(mid.to_bits()-1)), Some(mid)]);
        assert!(!s.is_exact_bisector);
        assert_eq!(s.left_width, exact(13.0/64.0 - gap));
        assert_eq!(s.right_width, exact(13.0/64.0 + gap));
        assert_eq!(s.worst_width, exact(13.0/64.0 + gap));
        assert_eq!(plan.ranked[1].id, "next-density");
        assert_eq!(plan.ranked[2].current_cut, exact(36.0*generic));
        assert_eq!(plan.ranked[2].worst_width, exact(9.0/32.0));
        let eq = condition_density_probe(p, 36.0, ideal_as_f64, VoltageRelation::Equal)
            .unwrap().unwrap();
        assert_eq!((eq.lower,eq.upper),(DensityProbeBound::CutClosed,DensityProbeBound::CutClosed));
        assert_eq!(eq.outer_current, [f64::from_bits(mid.to_bits()-1),mid]);
    }

    #[test]
    fn exact_subnormal_midpoint_not_rounded_onto_the_lower_endpoint() {
        let ulp = f64::from_bits(1);
        let p = [0.0, ulp];
        let result = rank_density_probes(p, 0.5, &[c("zero",0.0),c("mid",ulp)]).unwrap();
        assert_eq!(0.5*ulp, 0.0);
        assert_eq!(result.best_ids, ["mid"]);
        let best = &result.ranked[0];
        assert!(best.is_exact_bisector);
        assert_eq!(best.location, CutLocation::Interior);
        assert_eq!(best.current_cut, [Some(0.0), Some(ulp)]);
        assert_eq!(best.worst_width, [Some(0.0), Some(ulp)]);
        for rel in [VoltageRelation::Below, VoltageRelation::Equal, VoltageRelation::Above] {
            assert!(condition_density_probe(p,0.5,ulp,rel).unwrap().is_some());
        }
        let s = condition_density_probe([-ulp,0.0], 0.5, -ulp, VoltageRelation::Equal)
            .unwrap().unwrap();
        assert_eq!(s.current_cut,[Some(-ulp),Some(0.0)]);
        assert_eq!(s.outer_current,[-ulp,0.0]);
    }

    #[test]
    fn identical_displayed_worst_widths_are_not_an_exact_tie() {
        let u = f64::from_bits(1);
        let plan = rank_density_probes([0.0,1.0],0.5,&[c("a",u), c("z",2.0*u)]).unwrap();
        assert_eq!(plan.best_ids,["z"]);
        assert_eq!(plan.ranked[0].id,"z");
        assert_eq!(plan.ranked[0].worst_width,plan.ranked[1].worst_width);
        assert_eq!(plan.ranked[0].worst_width,[Some(f64::from_bits(1.0_f64.to_bits()-1)),Some(1.0)]);
    }

    #[test]
    fn sign_is_measured_voltage_minus_target_and_strictness_survives() {
        use DensityProbeBound::*;
        use VoltageRelation::*;
        let p = [-4.0, 2.0];
        for (relation, expected, low, high) in [
            (Below,[-1.0,2.0],CutOpen,PriorUpper),
            (Above,[-4.0,-1.0],PriorLower,CutOpen),
            (Equal,[-1.0,-1.0],CutClosed,CutClosed),
        ] {
            let s = condition_density_probe(p, 2.0, -0.5, relation).unwrap().unwrap();
            assert_eq!((s.outer_current,s.lower,s.upper),(expected,low,high));
        }
        // Touching a prior boundary is not out of support. One strict side
        // disappears, but equality remains possible exactly at that endpoint.
        for (j, impossible, permitted, lo, hi) in [
            (-2.0, Above, Below, CutOpen, PriorUpper),
            (1.0, Below, Above, PriorLower, CutOpen),
        ] {
            assert!(condition_density_probe(p,2.0,j,impossible).unwrap().is_none());
            assert!(condition_density_probe(p,2.0,j,Equal).unwrap().is_some());
            let s = condition_density_probe(p,2.0,j,permitted).unwrap().unwrap();
            assert_eq!((s.outer_current, s.lower,s.upper),(p,lo,hi));
        }
    }

    #[test]
    fn symmetric_choices_and_alias_ids_tie_exactly_outside_cuts_do_not_improve() {
        let p = [-4.0,2.0];
        let inputs = [c("z",-1.0), c("b",0.0), c("a",-0.0), c("far-low",-3.0),
                      c("far-high",2.0), c("touch-l",-2.0), c("touch-r",1.0)];
        let r = rank_density_probes(p,2.0,&inputs).unwrap();
        assert_eq!(r.best_ids,["a","b","z"]);
        assert!(r.ranked[..3].iter().all(|s| s.worst_width==exact(4.0)));
        assert!(r.ranked[3..].iter().all(|s| s.worst_width==exact(6.0)));
        let mut reverse = inputs.clone();
        reverse.reverse();
        assert_eq!(r,rank_density_probes(p,2.0,&reverse).unwrap());
        for (j,only) in [(-3.0, VoltageRelation::Below),(2.0,VoltageRelation::Above)] {
            for rel in [VoltageRelation::Below,VoltageRelation::Equal,VoltageRelation::Above] {
                let s = condition_density_probe(p,2.0,j,rel).unwrap();
                assert_eq!(s.is_some(),rel==only);
                if let Some(s) = s {
                    assert_eq!(s.outer_current,p);
                    assert_eq!(s.lower,DensityProbeBound::PriorLower);
                    assert_eq!(s.upper,DensityProbeBound::PriorUpper);
                }
            }
        }
    }

    #[test]
    fn zero_width_prior_has_no_further_gain_without_inventing_equality() {
        let p = [-2.0,-2.0];
        let r = rank_density_probes(p,2.0,&[c("b",-1.0),c("c",0.0),c("a",-2.0)]).unwrap();
        assert_eq!(r.best_ids,["a","b","c"]);
        assert!(r.ranked.iter().all(|s|s.worst_width==exact(0.0)));
        assert_eq!(r.ranked.iter().map(|s|s.is_exact_bisector).collect::<Vec<_>>(),[false,true,false]);
        assert_eq!(r.ranked[1].location,CutLocation::AtSingleton);
        assert!(condition_density_probe(p,2.0,-1.0,VoltageRelation::Above).unwrap().is_none());
        assert!(condition_density_probe(p,2.0,-1.0,VoltageRelation::Below).unwrap().is_none());
        assert_eq!(condition_density_probe(p,2.0,-1.0,VoltageRelation::Equal)
            .unwrap().unwrap().outer_current,p);
    }

    #[test]
    fn extreme_products_and_widths_preserve_signed_finite_bounds() {
        let m = f64::MAX;
        let p = [-m,m];
        let r = rank_density_probes(p,m,&[
            c("overflow",-m), c("above",m), c("at-l",-1.0), c("near",0.5), c("zero",0.0)
        ]).unwrap();
        assert_eq!(r.best_ids,["zero"]);
        assert_eq!(r.ranked[0].worst_width,exact(m));
        assert!(r.ranked[0].is_exact_bisector);
        // Both 1.5*m and 2*m overflow binary64; exact ranking still separates them.
        assert_eq!(r.ranked[1].id,"near");
        assert!(r.ranked[1..].iter().all(|s|s.worst_width==[Some(m),None]));
        let a = r.ranked.iter().find(|s|s.id=="above").unwrap();
        let b = r.ranked.iter().find(|s|s.id=="overflow").unwrap();
        assert_eq!(a.current_cut,[Some(m),None]);
        assert_eq!(b.current_cut,[None,Some(-m)]);
        assert!(condition_density_probe(p,m,m,VoltageRelation::Equal).unwrap().is_none());
        assert_eq!(condition_density_probe(p,m,-m,VoltageRelation::Below)
            .unwrap().unwrap().outer_current,p);
        // At the opposite extreme the exact cut is 2^-2148, not zero.
        let u = f64::from_bits(1);
        let small = rank_density_probes([0.0,u],u,&[c("zero",0.0),c("tiny",u)]).unwrap();
        assert_eq!(small.best_ids,["tiny"]);
        assert_eq!(small.ranked[0].location,CutLocation::Interior);
        assert_eq!(small.ranked[0].current_cut,[Some(0.0),Some(u)]);
    }

    #[test]
    fn invalid_inputs_never_produce_partial_or_perfect_scores() {
        let xs = [c("x",1.0)];
        for area in [0.0,-0.0,-1.0,f64::NAN,f64::INFINITY,f64::NEG_INFINITY] {
            assert!(rank_density_probes([0.0,1.0],area,&xs).is_err());
            assert!(condition_density_probe([0.0,1.0],area,0.0,VoltageRelation::Equal).is_err());
        }
        for p in [[1.0,0.0],[0.0,f64::NAN],[f64::INFINITY,f64::INFINITY],[f64::NEG_INFINITY,0.0]] {
            assert!(rank_density_probes(p,1.0,&xs).is_err());
            assert!(condition_density_probe(p,1.0,0.0,VoltageRelation::Equal).is_err());
        }
        for x in [f64::NAN,f64::INFINITY,f64::NEG_INFINITY] {
            assert!(rank_density_probes([0.0,1.0],1.0,&[c("ok",0.0),c("bad",x)]).is_err());
            assert!(condition_density_probe([0.0,1.0],1.0,x,VoltageRelation::Below).is_err());
        }
        for id in [""," "," a","a\n","a\tb",&"a".repeat(129)] {
            assert!(rank_density_probes([0.0,1.0],1.0,&[c(id,0.0)]).is_err());
        }
        assert!(rank_density_probes([0.0,1.0],1.0,&[c("a",1.0),c("a",2.0)]).is_err());
        assert!(rank_density_probes([0.0,1.0],1.0,&[]).is_err());
        assert!(rank_density_probes([0.0,1.0],1.0,&vec![c("x",0.0);MAX_CANDIDATES+1]).is_err());
    }

    #[test]
    fn signed_small_integer_oracle_for_all_three_voltage_outcomes_and_minimizers() {
        // A=a/4, J=j/8; exact current in ticks of 1/32. This integer oracle
        // uses neither the large binary lattice nor the implementation's comparisons.
        let inputs: Vec<_> = (-7..=7).map(|j| c(&format!("s{j}"),j as f64/8.0)).collect();
        for a in 1_i32..=5 {
            for l in [-9_i32,-4,0,3] {
                for width in [0_i32,1,4,7,12] {
                    let h=l+width;
                    let p=[l as f64/32.0,h as f64/32.0];
                    let r=rank_density_probes(p,a as f64/4.0,&inputs).unwrap();
                    let mut gold:Vec<_>=(-7_i32..=7).map(|j|{
                        let t=a*j;
                        ((t.clamp(l,h)-l).max(h-t.clamp(l,h)),format!("s{j}"),j)
                    }).collect();
                    gold.sort();
                    let expected:Vec<_>=gold.iter().take_while(|row|row.0==gold[0].0).map(|row|row.1.clone()).collect();
                    assert_eq!(r.best_ids,expected);
                    for (s,(w,id,j)) in r.ranked.iter().zip(gold) {
                        let t=a*j;
                        assert_eq!(s.id,id);
                        assert_eq!(s.worst_width,exact(w as f64/32.0));
                        assert_eq!(s.current_cut,exact(t as f64/32.0));
                        assert_eq!(s.is_exact_bisector,2*t==l+h);
                        for (rel,allowed,left,right) in [
                            (VoltageRelation::Below,t<h,l.max(t),h),
                            (VoltageRelation::Equal,l<=t && t<=h,t,t),
                            (VoltageRelation::Above,l<t,l,h.min(t)),
                        ] {
                            let s=condition_density_probe(p,a as f64/4.0,j as f64/8.0,rel).unwrap();
                            assert_eq!(s.is_some(),allowed);
                            if let Some(s)=s {
                                assert_eq!(s.outer_current,[left as f64/32.0,right as f64/32.0]);
                            }
                        }
                    }
                }
            }
        }
    }
}
