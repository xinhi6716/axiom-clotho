//! Forecast the terminal **voltage** of a fourth square at a registered, signed
//! material current density. The fourth square contributes its nominal side
//! only, never a voltage, an offset, a fitted coefficient, or a training row.
//!
//! On one qualified branch, v(L,j) = a(j) + j*(A*L^2 + B*L). For square
//! effective side L+2*delta>0 this includes shared series and spreading
//! resistance, with B=4*delta*A+Rsp. The intercept a(j) may be nonlinear.
//! This is a conditional transport law, not a claim that a real die obeys it.
//! Three distinct source sides can represent arbitrary three anchor voltages.
//! Only the algebraic transport equality is imposed, not coefficient signs or
//! a mechanism-identification prior. Boxes here bound voltages at *actually*
//! registered densities, not voltages at equal absolute or nominal-area current.
//! Unknown area must be handled outside this module with coherent registration;
//! the function does not infer area, physical held current, or switching state.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

/// Each finite exact endpoint has adjacent binary64 enclosures. A missing outward
/// neighbor means binary64 overflow, not an unbounded physical support. The
/// closed exact interval is retained privately for scoring.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseVoltageSupport {
    pub lower: [Option<f64>; 2],
    pub upper: [Option<f64>; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseDensityMode {
    ThreeAnchor,
    BalancedContrast,
    SameDensity,
    ZeroDensity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseDensityStatus {
    Projected,
    Unqualified,
    MissingAnchor,
    IncompatibleReference,
    OppositePolarity,
}

#[derive(Clone, Debug)]
struct Band {
    lo: Rat,
    hi: Rat,
}

impl Band {
    fn parse(raw: [f64; 2]) -> Result<Self, String> {
        if !raw[0].is_finite() || !raw[1].is_finite() || raw[0] > raw[1] {
            return Err("voltage bounds must be finite, ordered, and closed".into());
        }
        Ok(Self { lo: Rat::from_f64(raw[0]), hi: Rat::from_f64(raw[1]) })
    }

    fn intersection(&self, other: &Self) -> Option<Self> {
        let lo = self.lo.clone().max(other.lo.clone());
        let hi = self.hi.clone().min(other.hi.clone());
        (lo <= hi).then_some(Self { lo, hi })
    }

    fn add_scaled(&self, weight: &Rat, other: &Self) -> Self {
        let (a, b) = if weight.sign() == Ordering::Less {
            (&other.hi, &other.lo)
        } else {
            (&other.lo, &other.hi)
        };
        Self { lo: self.lo.add(&weight.mul(a)), hi: self.hi.add(&weight.mul(b)) }
    }

    fn display(&self) -> SparseVoltageSupport {
        SparseVoltageSupport { lower: self.lo.bracket(), upper: self.hi.bracket() }
    }
}

#[derive(Clone, Debug)]
struct Frozen {
    // Effective anchor and reference boxes after combining the sole possible
    // repeated coordinate (same side, density, and branch).
    anchor: [Option<Band>; 3],
    reference: usize,
    query_ref: Band,
    ratio: Rat,
    mode: SparseDensityMode,
    support: Band,
    uniform_gain: Rat,
}

#[derive(Clone, Debug)]
pub struct SparseDensityForecast {
    pub status: SparseDensityStatus,
    pub mode: SparseDensityMode,
    pub voltage_v: Option<SparseVoltageSupport>,
    frozen: Option<Frozen>,
}

impl SparseDensityForecast {
    fn hold(status: SparseDensityStatus, mode: SparseDensityMode) -> Self {
        Self { status, mode, voltage_v: None, frozen: None }
    }

    /// Compare an independently supplied held voltage box to the original exact
    /// projection, without updating the projection. A point lying solely at an
    /// outward-rounded display neighbor does not count. This is single-query
    /// feasibility, not simultaneous coverage for several held observations.
    pub fn score_held_band(&self, held: [f64; 2]) -> Result<Option<bool>, String> {
        let observed = Band::parse(held)?;
        Ok(self.frozen.as_ref().map(|f| f.support.intersection(&observed).is_some()))
    }

    /// Absolute coefficient sum on distinct read coordinates. Multiplying by
    /// one uniform independent voltage half-width gives the worst-case half-width.
    /// For same-density alias observations, this refers to the already combined
    /// coordinate, not the sum of two independent error contributions.
    pub fn uniform_read_error_gain(&self) -> Option<[Option<f64>; 2]> {
        self.frozen.as_ref().map(|f| f.uniform_gain.bracket())
    }

    /// Immutable consistency check at one source. None if the projection was
    /// withheld or there is no anchored contrast to test. Repeating the source
    /// reference itself checks only repeated-read consistency.
    pub fn check_source_query(&self, slot: usize, observed: [f64; 2]) -> Result<Option<bool>, String> {
        if slot >= 3 { return Err("source slot must be 0, 1, or 2".into()); }
        let mut query = [None; 3];
        query[slot] = Some(observed);
        self.check_source_queries(query)
    }

    /// Jointly check independently withheld source reads at this query density.
    /// For distinct nonzero densities, all available source pairs must admit
    /// *one* offset c in q_i = c + (j/j0)*a_i. Intersect the common translated
    /// intervals (retain the original reference); checking marginal predictions
    /// separately would allow incompatible offsets. A positive answer means
    /// compatibility, not proof of the law at the fourth square. This diagnostic
    /// never refits or tightens the forecast. For a balanced design with no
    /// anchor at the reference, one other query alone cannot test transfer;
    /// reading both calibrated sources supplies a testable contrast.
    pub fn check_source_queries(&self, raw: [Option<[f64; 2]>; 3]) -> Result<Option<bool>, String> {
        let supplied = parse_three(raw)?;
        let Some(f) = &self.frozen else { return Ok(None); };
        if supplied.iter().all(Option::is_none) { return Ok(None); }
        let ref_only = supplied.iter().enumerate().all(|(i,b)| i == f.reference || b.is_none());
        let mut query = supplied;
        query[f.reference] = Some(match &query[f.reference] {
            None => f.query_ref.clone(),
            Some(q) => match f.query_ref.intersection(q) {
                None => return Ok(Some(false)),
                Some(both) => both,
            }
        });
        if ref_only { return Ok(Some(true)); }
        match f.mode {
            SparseDensityMode::ZeroDensity => {
                let mut common = f.query_ref.clone();
                for q in query.iter().flatten() {
                    let Some(narrow) = common.intersection(q) else { return Ok(Some(false)); };
                    common = narrow;
                }
                Ok(Some(true))
            }
            SparseDensityMode::SameDensity => {
                for (i, q) in query.iter().enumerate() {
                    if let (Some(a), Some(b)) = (&f.anchor[i], q) {
                        if a.intersection(b).is_none() { return Ok(Some(false)); }
                    }
                }
                Ok(Some(true))
            }
            _ => {
                let neg_ratio = Rat::from_i64(0).sub(&f.ratio);
                let mut common: Option<Band> = None;
                let mut pairs = 0;
                for (i, q) in query.iter().enumerate() {
                    if let (Some(a), Some(b)) = (&f.anchor[i], q) {
                        let offset = b.add_scaled(&neg_ratio, a);
                        common = match common {
                            Some(previous) => match previous.intersection(&offset) {
                                Some(next) => Some(next),
                                None => return Ok(Some(false)),
                            },
                            None => Some(offset),
                        };
                        pairs += 1;
                    }
                }
                Ok((pairs >= 2).then_some(true))
            }
        }
    }
}

fn parse_three(raw: [Option<[f64; 2]>; 3]) -> Result<[Option<Band>; 3], String> {
    let [a, b, c] = raw.map(|v| v.map(Band::parse).transpose());
    Ok([a?, b?, c?])
}

/// Given registered source voltages at j0 and a single source reference at j,
/// project a held square using exact rational geometry/density arithmetic and
/// closed input hard boxes. Missing inputs are None, never zero-filled.
/// `qualified` attests to independent registration of actual signed densities,
/// positive effective sides, a common stable state/history on the chosen branch,
/// and shared coefficients across these densities. It is not inferred here.
/// V boxes must use one voltage unit; L and density must use consistent units.
///
/// At j != j0 use V_r(j) + (j/j0)*sum((lambda_i - 1[i=r])*V_i(j0)).
/// On the balanced midpoint geometry the reference anchor coefficient is
/// exactly zero; the remaining two anchors suffice. At j=j0 merge repeated
/// observations of the reference coordinate (intersection) *before* weighting.
/// At j=0 project the reference voltage with no geometry or resistance inference.
/// For each different nonzero polarity select its own j0 and qualify separately.
#[allow(clippy::too_many_arguments)]
pub fn forecast_fourth_sparse_density(
    train_sides: [f64; 3],
    held_side: f64,
    reference: usize,
    anchor_density: f64,
    query_density: f64,
    anchor_v: [Option<[f64; 2]>; 3],
    reference_v: [f64; 2],
    qualified: bool,
) -> Result<SparseDensityForecast, String> {
    if reference >= 3 { return Err("reference must name one of three training sides".into()); }
    let sides = [train_sides[0], train_sides[1], train_sides[2], held_side];
    for (i, side) in sides.iter().enumerate() {
        if !side.is_finite() || *side <= 0.0 || sides[..i].contains(side) {
            return Err("three training square sides and the held side must be distinct, positive, and finite".into());
        }
    }
    if !anchor_density.is_finite() || anchor_density == 0.0 || !query_density.is_finite() {
        return Err("anchor density must be finite and nonzero; query density must be finite".into());
    }
    let mut anchor = parse_three(anchor_v)?;
    let mut query_ref = Band::parse(reference_v)?;
    let l = train_sides.map(Rat::from_f64);
    let h = Rat::from_f64(held_side);
    let left = (reference + 1) % 3;
    let right = (reference + 2) % 3;
    let balanced = l[left].add(&l[right]) == h.add(&l[reference]);
    let mode = if query_density == 0.0 {
        SparseDensityMode::ZeroDensity
    } else if query_density == anchor_density {
        SparseDensityMode::SameDensity
    } else if balanced {
        SparseDensityMode::BalancedContrast
    } else {
        SparseDensityMode::ThreeAnchor
    };

    if !qualified { return Ok(SparseDensityForecast::hold(SparseDensityStatus::Unqualified, mode)); }
    if query_density != 0.0 && query_density.is_sign_negative() != anchor_density.is_sign_negative() {
        return Ok(SparseDensityForecast::hold(SparseDensityStatus::OppositePolarity, mode));
    }
    let ratio = Rat::from_f64(query_density).div(&Rat::from_f64(anchor_density));
    let zero = Rat::from_i64(0);
    let one = Rat::from_i64(1);
    let (support, uniform_gain) = if mode == SparseDensityMode::ZeroDensity {
        (query_ref.clone(), one)
    } else {
        let same = mode == SparseDensityMode::SameDensity;
        if same {
            if let Some(a) = &anchor[reference] {
                let Some(merged) = a.intersection(&query_ref) else {
                    return Ok(SparseDensityForecast::hold(SparseDensityStatus::IncompatibleReference, mode));
                };
                query_ref = merged;
            }
            anchor[reference] = Some(query_ref.clone());
        }
        // The balanced expression applies to either bracketing or extrapolation
        // and either ordering of the two anchors. When same, lambda_r = 1.
        let weights: [Rat; 3] = if balanced {
            let w = ratio.mul(&h.sub(&l[reference])).div(&l[right].sub(&l[left]));
            let mut wts = [zero.clone(), zero.clone(), zero.clone()];
            wts[left] = zero.sub(&w);
            wts[right] = w;
            if same { wts[reference] = one.clone(); }
            wts
        } else {
            std::array::from_fn(|i| {
                let k = (i + 1) % 3;
                let m = (i + 2) % 3;
                let lambda = h.sub(&l[k]).mul(&h.sub(&l[m]))
                    .div(&l[i].sub(&l[k]).mul(&l[i].sub(&l[m])));
                let contrast = if !same && i == reference { lambda.sub(&one) } else { lambda };
                ratio.mul(&contrast)
            })
        };
        let (mut out, mut gain) = if same {
            (Band { lo: zero.clone(), hi: zero.clone() }, zero.clone())
        } else {
            (query_ref.clone(), one)
        };
        for (i,w) in weights.iter().enumerate() {
            if w.sign() == Ordering::Equal { continue; }
            let Some(a) = &anchor[i] else {
                return Ok(SparseDensityForecast::hold(SparseDensityStatus::MissingAnchor, mode));
            };
            out = out.add_scaled(w, a);
            gain = if w.sign() == Ordering::Less { gain.sub(w) } else { gain.add(w) };
        }
        (out, gain)
    };
    let voltage_v = Some(support.display());
    Ok(SparseDensityForecast {
        status: SparseDensityStatus::Projected,
        mode,
        voltage_v,
        frozen: Some(Frozen { anchor, reference, query_ref, ratio, mode, support, uniform_gain }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(x: f64) -> [f64; 2] { [x; 2] }
    fn b(x: f64) -> Option<[f64; 2]> { Some(p(x)) }
    fn ep(x: f64) -> [Option<f64>; 2] { [Some(x); 2] }
    fn eq_point(f: &SparseDensityForecast, x: f64) {
        assert_eq!(f.status, SparseDensityStatus::Projected);
        let out = f.voltage_v.as_ref().unwrap();
        assert_eq!(out.lower, ep(x));
        assert_eq!(out.upper, ep(x));
        assert_eq!(f.score_held_band(p(x)).unwrap(), Some(true));
    }
    fn orig(l: f64, d: f64, r0: f64, sp: f64, rho: f64, c: f64, j: f64) -> f64 {
        let x = l + 2.0*d;
        (12.0*j + c*j*j*j) + j*(rho + r0*x*x + sp*x)
    }

    #[test]
    fn physical_law_both_signed_branches_nonlinear_intercepts_and_independent_held_voltage() {
        let mut generic = 0;
        let mut reduced = 0;
        for d in [-0.25,0.0,0.125] { for r0 in [0.25,0.75] { for sp in [0.0,0.75,1.25] {
            for rho in [0.0,1.5] { for c in [0.5,2.0] { for j in [-2.0_f64,-1.5,-0.5,0.5,1.5,2.0] {
                let j0 = j.signum();
                let v = |l,y| orig(l,d,r0,sp,rho,c,y);
                for (ls,h) in [([2.,4.,8.],6.),([2.,4.,6.],8.)] {
                    let anchors = ls.map(|l| b(v(l,j0)));
                    let f = forecast_fourth_sparse_density(ls,h,0,j0,j,anchors,p(v(ls[0],j)),true).unwrap();
                    eq_point(&f,v(h,j));
                    assert_eq!(f.check_source_query(1,p(v(ls[1],j))).unwrap(),Some(true));
                    generic += 1;
                }
                let f = forecast_fourth_sparse_density([2.,4.,8.],6.,1,j0,j,
                    [b(v(2.,j0)),None,b(v(8.,j0))],p(v(4.,j)),true).unwrap();
                assert_eq!(f.mode,SparseDensityMode::BalancedContrast);
                eq_point(&f,v(6.,j));
                reduced += 1;
            } } }
        } } }
        assert_eq!((generic,reduced),(864,432));
    }

    #[test]
    fn generic_and_balanced_error_support_matches_every_vertex_and_budget() {
        // Query reference is the first coordinate; the next three are anchors.
        // Deliberately asymmetric widths so swapping signs or weights fails.
        let boxes = [[7.,11.],[-4.,2.],[1.,3.],[-2.,5.]];
        for (s,h,r) in [([1.,2.,4.],3.,0),([2.,4.,8.],6.,1),([2.,4.,6.],8.,0)] {
            let f = forecast_fourth_sparse_density(s,h,r,1.,2.,
                [Some(boxes[1]),Some(boxes[2]),Some(boxes[3])],boxes[0],true).unwrap();
            let mut extrema: Option<(Rat,Rat)> = None;
            // Independent divided-difference interpolation computes the exact
            // fourth voltage for each of the 16 corners of the original box.
            for mask in 0..16 {
                let v: [Rat;4] = std::array::from_fn(|i| Rat::from_f64(boxes[i][(mask>>i)&1]));
                let l = s.map(Rat::from_f64);
                let z = Rat::from_f64(h);
                let sec1=v[2].sub(&v[1]).div(&l[1].sub(&l[0]));
                let sec2=v[3].sub(&v[2]).div(&l[2].sub(&l[1]));
                let bend=sec2.sub(&sec1).div(&l[2].sub(&l[0]));
                let vh=v[1].add(&z.sub(&l[0]).mul(&sec1.add(&z.sub(&l[1]).mul(&bend))));
                let pred=v[0].add(&Rat::from_i64(2).mul(&vh.sub(&v[r+1])));
                extrema = Some(match extrema {
                    Some((lo,hi)) => (lo.min(pred.clone()),hi.max(pred)),
                    None => (pred.clone(),pred),
                });
            }
            let (lo,hi) = extrema.unwrap();
            let inner=f.frozen.unwrap().support;
            assert_eq!((inner.lo,inner.hi),(lo,hi));
        }
        let run=|s,h,r,a| forecast_fourth_sparse_density(s,h,r,1.,1.5,a,p(0.),true).unwrap();
        assert_eq!(run([2.,4.,8.],6.,1,[b(0.),None,b(0.)]).uniform_read_error_gain(),Some(ep(2.)));
        assert_eq!(run([2.,4.,8.],6.,0,[b(0.);3]).uniform_read_error_gain(),Some(ep(5.)));
        assert_eq!(run([2.,4.,6.],8.,0,[b(0.);3]).uniform_read_error_gain(),Some(ep(10.)));
    }

    #[test]
    fn ordered_rosters_and_common_calibration_offsets_do_not_change_nonzero_contrast() {
        let sides=[2.,4.,8.];
        let vals=[4.,16.,64.];
        for order in [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]] {
            let s=order.map(|i| sides[i]);
            let r=order.iter().position(|&i| i==1).unwrap();
            for offset in [0.,-101.,64.] {
                let mut a=order.map(|i| b(vals[i]+offset));
                a[r]=None;
                let out=forecast_fourth_sparse_density(s,6.,r,1.,2.,a,p(-91.),true).unwrap();
                eq_point(&out,-51.);
            }
        }
        for r in 0..3 {
            let f=forecast_fourth_sparse_density(sides,6.,r,1.,2.,vals.map(b),p(2.*vals[r]),true).unwrap();
            eq_point(&f,72.);
        }
    }

    #[test]
    fn same_density_reuses_interval_or_reference_without_independent_alias_expansion() {
        let s=[1.,2.,4.];
        let args=|a,r| forecast_fourth_sparse_density(s,3.,0,1.,1.,a,r,true).unwrap();
        // lambda_0=-1/3, restricted actual same-slot value to [2,3].
        let f=args([Some([0.,4.]),b(0.),b(0.)],[2.,3.]);
        assert_eq!(f.mode,SparseDensityMode::SameDensity);
        let inner=f.frozen.as_ref().unwrap();
        assert_eq!(inner.support.lo,Rat::from_i64(-1));
        assert_eq!(inner.support.hi,Rat::from_i64(-2).div(&Rat::from_i64(3)));
        assert_eq!(f.uniform_read_error_gain(),Some(Rat::from_i64(5).div(&Rat::from_i64(3)).bracket()));
        assert_eq!(f.check_source_query(0,p(1.)).unwrap(),Some(false));
        assert_eq!(f.check_source_query(0,p(2.)).unwrap(),Some(true));
        assert_eq!(f.score_held_band(p(0.)).unwrap(),Some(false));
        eq_point(&args([None,b(0.),b(0.)],p(3.)),-1.);
        let bad=args([Some([0.,1.]),b(0.),b(0.)],[2.,3.]);
        assert_eq!(bad.status,SparseDensityStatus::IncompatibleReference);
        assert!(bad.voltage_v.is_none());
        assert_eq!(bad.score_held_band(p(1.)).unwrap(),None);
        let balanced=forecast_fourth_sparse_density([2.,4.,8.],6.,1,-1.,-1.,
            [b(2.),None,b(8.)],p(4.),true).unwrap();
        eq_point(&balanced,6.);
    }

    #[test]
    fn zero_query_needs_only_reference_and_opposite_nonzero_polarities_do_not_transfer() {
        let s=[1.,2.,4.];
        let f=forecast_fourth_sparse_density(s,3.,1,-1.,-0.,[None;3],[-1.,3.],true).unwrap();
        assert_eq!(f.mode,SparseDensityMode::ZeroDensity);
        let support=f.voltage_v.as_ref().unwrap();
        assert_eq!((support.lower,support.upper),(ep(-1.),ep(3.)));
        assert_eq!(f.uniform_read_error_gain(),Some(ep(1.)));
        assert_eq!(f.check_source_queries([Some([0.,1.]),None,Some([2.,3.])]).unwrap(),Some(false));
        assert_eq!(f.check_source_queries([Some([0.,1.]),None,Some([1.,3.])]).unwrap(),Some(true));
        let wrong=forecast_fourth_sparse_density(s,3.,1,-1.,2.,[b(0.);3],p(0.),true).unwrap();
        assert_eq!(wrong.status,SparseDensityStatus::OppositePolarity);
        assert!(wrong.voltage_v.is_none());
        assert_eq!(wrong.check_source_query(0,p(0.)).unwrap(),None);
        for j0 in [0.,-0.] {
            assert!(forecast_fourth_sparse_density(s,3.,1,j0,0.,[None;3],p(0.),true).is_err());
        }
    }

    #[test]
    fn exact_rational_screen_not_float_neighbor_or_overflow_interval() {
        let run=|j0,j| forecast_fourth_sparse_density([1.,2.,4.],3.,0,j0,j,
            [b(0.),b(0.),b(1.)],p(0.),true).unwrap();
        let f=run(1.,2.);
        let neighbors=f.voltage_v.as_ref().unwrap().lower;
        assert_eq!(neighbors,f.voltage_v.as_ref().unwrap().upper);
        let lo=neighbors[0].unwrap();
        let hi=neighbors[1].unwrap();
        assert_eq!(hi.to_bits(),lo.to_bits()+1);
        assert_eq!(f.score_held_band(p(lo)).unwrap(),Some(false));
        assert_eq!(f.score_held_band(p(hi)).unwrap(),Some(false));
        assert_eq!(f.score_held_band([lo,hi]).unwrap(),Some(true));
        let tiny=f64::from_bits(1);
        let big=run(tiny,f64::MAX);
        assert_eq!(big.voltage_v.as_ref().unwrap().lower,[Some(f64::MAX),None]);
        assert_eq!(big.score_held_band(p(f64::MAX)).unwrap(),Some(false));
        let small=run(f64::MAX,tiny);
        assert_eq!(small.voltage_v.as_ref().unwrap().lower,[Some(0.),Some(tiny)]);
        assert_eq!(small.score_held_band(p(0.)).unwrap(),Some(false));
        assert_eq!(small.score_held_band(p(tiny)).unwrap(),Some(false));
    }

    #[test]
    fn exact_midpoint_identity_does_not_accept_a_rounded_near_balance() {
        // 2^53 + 1 and (2^53 - 1) + 1/2 both round to 2^53,
        // but their exact sums differ by 3/2.
        let m=9007199254740992.;
        let s=[1.,0.5,m];
        let h=m-1.;
        assert_eq!(s[0]+s[2],s[1]+h);
        let near=forecast_fourth_sparse_density(s,h,1,1.,2.,[b(0.),None,b(1.)],p(0.),true).unwrap();
        assert_eq!(near.status,SparseDensityStatus::MissingAnchor);
        assert_eq!(near.mode,SparseDensityMode::ThreeAnchor);
        // Inputs [m,m+2,m+4,m+6] have exact midpoint equality even when
        // floating addition of two large sides has only every fourth unit.
        let balanced=forecast_fourth_sparse_density([m,m+2.,m+6.],m+4.,1,1.,2.,
            [b(0.),None,b(3.)],p(1.),true).unwrap();
        eq_point(&balanced,3.);
    }

    #[test]
    fn missing_qualification_missing_anchor_ill_formed_boxes_and_sides_fail_closed() {
        let run=|s,h,r,j0,j,a,q,ok| forecast_fourth_sparse_density(s,h,r,j0,j,a,q,ok);
        let unqualified=run([2.,4.,8.],6.,1,1.,2.,[b(0.);3],p(0.),false).unwrap();
        assert_eq!(unqualified.status,SparseDensityStatus::Unqualified);
        assert!(unqualified.uniform_read_error_gain().is_none());
        for (s,r,a) in [([1.,2.,4.],0,[None,b(1.),b(2.)]),([2.,4.,8.],1,[b(0.),None,None])] {
            let h=if s[0]==1. {3.}else{6.};
            let missing=run(s,h,r,1.,2.,a,p(0.),true).unwrap();
            assert_eq!(missing.status,SparseDensityStatus::MissingAnchor);
        }
        for (s,h) in [([1.,1.,4.],3.),([0.,2.,4.],3.),([1.,2.,4.],2.),
            ([1.,2.,4.],f64::INFINITY),([1.,f64::NAN,4.],3.)] {
            assert!(run(s,h,0,1.,2.,[b(0.);3],p(1.),true).is_err());
        }
        let good=[1.,2.,4.];
        for (r,j0,j,q) in [(3,1.,2.,p(0.)),(1,f64::INFINITY,2.,p(0.)),
            (1,1.,f64::NAN,p(0.)),(1,1.,2.,[2.,1.]),(1,1.,2.,p(f64::NAN))] {
            assert!(run(good,3.,r,j0,j,[b(0.);3],q,true).is_err());
        }
        // Even unused boxes are never a path for invalid numeric fields.
        assert!(run(good,3.,1,1.,0.,[None,None,Some([2.,1.])],p(1.),true).is_err());
        let good=run(good,3.,1,1.,2.,[b(0.);3],p(0.),true).unwrap();
        assert!(good.check_source_query(3,p(0.)).is_err());
        assert!(good.check_source_queries([None,None,Some([2.,1.])]).is_err());
        assert!(good.score_held_band(p(f64::NEG_INFINITY)).is_err());
    }

    #[test]
    fn immutable_guard_intersects_shared_offset_and_rejects_marginally_passing_source_pairs() {
        let f=forecast_fourth_sparse_density([1.,2.,4.],3.,0,1.,2.,
            [b(0.);3],[0.,2.],true).unwrap();
        let before=f.voltage_v.clone();
        assert_eq!(f.check_source_query(1,p(0.)).unwrap(),Some(true));
        assert_eq!(f.check_source_query(2,p(2.)).unwrap(),Some(true));
        assert_eq!(f.check_source_queries([None,b(0.),b(2.)]).unwrap(),Some(false));
        assert_eq!(f.check_source_queries([None,b(0.),b(0.)]).unwrap(),Some(true));
        assert_eq!(f.check_source_queries([None;3]).unwrap(),None);
        assert_eq!(f.voltage_v,before);
        let reduced=forecast_fourth_sparse_density([2.,4.,8.],6.,1,1.,2.,
            [b(9.),None,b(15.)],p(2.),true).unwrap();
        assert_eq!(reduced.check_source_query(0,p(100.)).unwrap(),None);
        assert_eq!(reduced.check_source_queries([b(100.),None,b(112.)]).unwrap(),Some(true));
        assert_eq!(reduced.check_source_queries([b(100.),None,b(113.)]).unwrap(),Some(false));
        // Same reference coordinate is constrained by the existing box even
        // when the reference has no cross-density calibration observation.
        assert_eq!(reduced.check_source_query(1,p(3.)).unwrap(),Some(false));
    }

    #[test]
    fn nominal_current_misregistration_can_break_exact_physical_law_and_generic_rank_one_is_insufficient() {
        let sides = [2., 6., 14.];
        let held = 10.;
        let r = 1;
        let (j0, j) = (36.,72.);
        for delta in [0.,1.] {
            let actual = |l: f64, nominal: f64| {
                let x = l + 2.*delta;
                // Here all evaluated quantities are binary64-exact: source
                // effective sides 4/8/16 and j divisible by 36 at held side 12.
                (nominal*l*l)/(x*x)
            };
            let v = |l,k| orig(l,delta,0.25,0.75,1.5,0.5,k);
            let mis = |l,k| v(l,actual(l,k));
            let anchors = [b(mis(sides[0],j0)),None,b(mis(sides[2],j0))];
            // Deliberately *false* user attestation at delta=1: no algorithm
            // receiving these registered summaries can inspect sensor currents.
            let f = forecast_fourth_sparse_density(sides,held,r,j0,j,anchors,
                p(mis(sides[r],j)),true).unwrap();
            assert_eq!(f.score_held_band(p(mis(held,j))).unwrap(),Some(delta == 0.));
            let corrected = forecast_fourth_sparse_density(sides,held,r,j0,j,
                [b(v(sides[0],j0)),None,b(v(sides[2],j0))],p(v(sides[r],j)),true).unwrap();
            eq_point(&corrected,v(held,j));
        }
        // D_i(j)=d_i*j² has rank one but the wrong known density direction.
        let s = [1.,2.,4.];
        let f = forecast_fourth_sparse_density(s,3.,0,1.,2.,
            [b(0.),b(1.),b(2.)],p(0.),true).unwrap();
        assert_eq!(f.check_source_queries([b(0.),b(4.),b(8.)]).unwrap(),Some(false));
    }

    #[test]
    fn source_change_guard_catches_bias_dependent_spreading_but_cubic_alias_survives() {
        let l=[2.,4.,8.]; let h=6.; let r=0;
        for j in [-2.0_f64,-1.5,-0.5,0.5,1.5,2.] {
            let j0=j.signum();
            let drift=|x,k| orig(x,0.125,0.75,0.75+k/4.,1.5,2.,k);
            let f=forecast_fourth_sparse_density(l,h,r,j0,j,l.map(|x| b(drift(x,j0))),p(drift(l[r],j)),true).unwrap();
            assert_eq!(f.check_source_query(1,p(drift(l[1],j))).unwrap(),Some(false));
            assert_eq!(f.score_held_band(p(drift(h,j))).unwrap(),Some(false));
            let blind=|x,k| orig(x,0.125,0.75,0.75,1.5,2.,k) +
                k*(x-l[0])*(x-l[1])*(x-l[2])/8.;
            let f=forecast_fourth_sparse_density(l,h,r,j0,j,l.map(|x| b(blind(x,j0))),p(blind(l[r],j)),true).unwrap();
            assert_eq!(f.check_source_queries(l.map(|x| b(blind(x,j)))).unwrap(),Some(true));
            assert_eq!(f.score_held_band(p(blind(h,j))).unwrap(),Some(false));
        }
    }
}
