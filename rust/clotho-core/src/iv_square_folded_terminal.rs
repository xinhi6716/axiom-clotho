//! Static current support at a preissued, fixed *terminal* voltage.
//!
//! On each independently qualified local-voltage segment the current is exactly
//! affine, and the common passive lead obeys `V = x + r I + k I³`. A signed
//! local slope can make the same terminal voltage admit several distinct
//! currents, even with positive currents and nonnegative lead coefficients.
//! The returned set keeps all isolated roots, tangent roots and whole intervals.
//! It does not decide which equilibrium a dynamical experiment would select.
//!
//! Measured endpoint values alone do not establish the law between them.
//! A complete support/exclusion claim needs both this law and independent
//! evidence that the allowed local segments exhaust the query's possible states.

use crate::iv_forest_rational::Rat;
use crate::iv_terminal_cubic::{closed_roots, Root, Roots};
use std::cmp::Ordering;

/// Ordered local-voltage/current knots. `segment_allowed[j]` admits the whole
/// closed interval from knot j to j+1. A false entry is never interpolated.
/// A shared knot remains admitted if either neighbor is allowed. Local
/// voltages must be strictly increasing; currents need not be monotone.
#[derive(Clone, Debug)]
pub struct FoldedTerminalModel {
    pub knots_vi: Vec<[f64; 2]>,
    pub segment_allowed: Vec<bool>,
    pub r_ohm: f64,
    pub k_v_per_a3: f64,
    /// An exact, static piecewise-affine law and fixed, common, same-plane
    /// lead across all segment currents are independently warranted, not
    /// inferred from a line drawing.
    pub qualified: bool,
    /// Every admissible solution to this particular query is on an allowed
    /// closed segment. Missing acquisition coverage does not imply this.
    pub local_domain_attested: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldedStatus {
    StaticSupport,
    NoStaticSolution,
    Hold,
}

impl FoldedStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StaticSupport => "static_support",
            Self::NoStaticSolution => "no_static_solution",
            Self::Hold => "hold",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldedKind {
    Point,
    Interval,
}

impl FoldedKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::Interval => "interval",
        }
    }
}

/// The two binary64 numbers for each endpoint are a *display* that brackets
/// its exact value. Distinct points may share a display; the scorer uses the
/// exact roots. Segment indices start at zero and identify contributors to
/// the union component, not segments covering its entire current interval.
#[derive(Clone, Debug, PartialEq)]
pub struct FoldedComponent {
    pub kind: FoldedKind,
    pub lower_a: [f64; 2],
    pub upper_a: [f64; 2],
    pub segment_indices: Vec<usize>,
    /// On a point, maximum multiplicity in any contributing segment's own
    /// scalar equation; do not sum multiplicities at a shared knot. A corner
    /// can turn back even if both one-sided equations have simple roots.
    /// None on a continuum, where no isolated-root multiplicity is defined.
    pub max_root_multiplicity: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldedRelation {
    IntersectsStaticSupport,
    Disjoint,
    NoPrediction,
}

impl FoldedRelation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::IntersectsStaticSupport => "intersects_static_support",
            Self::Disjoint => "disjoint",
            Self::NoPrediction => "no_prediction",
        }
    }
}

#[derive(Clone, Debug)]
enum Endpoint {
    Known(Rat),
    Root(Root),
}

impl Endpoint {
    fn cmp_rat(&self, other: &Rat) -> Ordering {
        match self {
            Self::Known(a) => a.cmp(other),
            Self::Root(a) => a.cmp_rat(other),
        }
    }

    fn cmp(&self, other: &Self) -> Ordering {
        match other {
            Self::Known(b) => self.cmp_rat(b),
            Self::Root(b) => match self {
                Self::Known(a) => b.cmp_rat(a).reverse(),
                Self::Root(a) => a.cmp_root(b),
            },
        }
    }

    fn display(&self) -> Result<[f64; 2], String> {
        let bounds = match self {
            Self::Known(a) => a.bracket(),
            Self::Root(a) => a.bracket(),
        };
        // Every allowed segment has *finite* current endpoints. A root outside
        // that closed domain should never have been admitted in the first place.
        match bounds {
            [Some(lo), Some(hi)] => Ok([lo, hi]),
            _ => Err("terminal root outside its finite local current domain".into()),
        }
    }
}

#[derive(Clone, Debug)]
struct Atom {
    lo: Endpoint,
    hi: Endpoint,
    segments: Vec<usize>,
    multiplicity: Option<usize>,
}

impl Atom {
    fn point(endpoint: Endpoint, index: usize, multiplicity: usize) -> Self {
        Self {
            lo: endpoint.clone(),
            hi: endpoint,
            segments: vec![index],
            multiplicity: Some(multiplicity),
        }
    }
}

#[derive(Clone, Debug)]
pub struct FoldedPrediction {
    pub status: FoldedStatus,
    pub reason: &'static str,
    pub components: Vec<FoldedComponent>,
    exact: Vec<Atom>,
}

impl FoldedPrediction {
    fn empty(status: FoldedStatus, reason: &'static str) -> Self {
        Self {
            status,
            reason,
            components: Vec::new(),
            exact: Vec::new(),
        }
    }

    /// Test a closed hard observation against the exact frozen union. An
    /// independently qualified empty static set excludes every observation;
    /// lack of domain or model qualification does not exclude anything.
    pub fn score_current(&self, observed_a: [f64; 2]) -> Result<FoldedRelation, String> {
        if !observed_a.iter().all(|x| x.is_finite()) || observed_a[0] > observed_a[1] {
            return Err("finite ordered observed current interval required".into());
        }
        if self.status == FoldedStatus::Hold {
            return Ok(FoldedRelation::NoPrediction);
        }
        let [lo, hi] = observed_a.map(Rat::from_f64);
        let intersects = self.exact.iter().any(|c| {
            c.lo.cmp_rat(&hi) != Ordering::Greater && c.hi.cmp_rat(&lo) != Ordering::Less
        });
        Ok(if intersects {
            FoldedRelation::IntersectsStaticSupport
        } else {
            FoldedRelation::Disjoint
        })
    }
}

fn coalesce(mut atoms: Vec<Atom>) -> Vec<Atom> {
    atoms.sort_by(|a, b| a.lo.cmp(&b.lo));
    let mut merged: Vec<Atom> = Vec::new();
    for atom in atoms {
        if let Some(last) = merged.last_mut() {
            if atom.lo.cmp(&last.hi) != Ordering::Greater {
                if atom.hi.cmp(&last.hi) == Ordering::Greater {
                    last.hi = atom.hi;
                }
                // Root multiplicity refers only to an isolated equation, not
                // to copies supplied by adjacent closed segments at their join.
                last.multiplicity = match (last.multiplicity, atom.multiplicity) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
                last.segments.extend(atom.segments);
                continue;
            }
        }
        merged.push(atom);
    }
    for atom in &mut merged {
        atom.segments.sort_unstable();
        atom.segments.dedup();
    }
    merged
}

/// Issue the current support without receiving the held current or substituting
/// the terminal setting for the unknown local voltage. A constant terminal
/// image on a nonconstant current segment produces the entire closed interval.
pub fn predict_folded_terminal_current(
    model: &FoldedTerminalModel,
    terminal_v: f64,
) -> Result<FoldedPrediction, String> {
    let knots = &model.knots_vi;
    if !terminal_v.is_finite()
        || !model.r_ohm.is_finite()
        || model.r_ohm < 0.0
        || !model.k_v_per_a3.is_finite()
        || model.k_v_per_a3 < 0.0
        || knots.len() < 2
        || model.segment_allowed.len() != knots.len() - 1
        || !knots.iter().flatten().all(|v| v.is_finite())
        || !knots.windows(2).all(|p| p[0][0] < p[1][0])
    {
        return Err("expected ordered finite local knots, one flag per segment, finite terminal voltage and nonnegative fixed lead".into());
    }
    let hold = |reason| FoldedPrediction::empty(FoldedStatus::Hold, reason);
    if !model.qualified {
        return Ok(hold("exact_local_law_state_or_common_lead_unqualified"));
    }
    if !model.local_domain_attested {
        return Ok(hold("allowed_local_domain_not_attested_for_query"));
    }
    if !model.segment_allowed.iter().any(|&a| a) {
        return Ok(hold("no_qualified_local_segment"));
    }
    // Bounded work without returning a partial set as a complete prediction.
    if model.segment_allowed.iter().filter(|a| **a).count() > 256 {
        return Ok(hold("active_segment_budget_exceeded"));
    }
    let r = Rat::from_f64(model.r_ohm);
    let k = Rat::from_f64(model.k_v_per_a3);
    let v = Rat::from_f64(terminal_v);
    let zero = Rat::from_i64(0);
    let mut atoms = Vec::new();
    for (index, p) in knots.windows(2).enumerate() {
        if !model.segment_allowed[index] {
            continue;
        }
        let [x0, y0] = p[0].map(Rat::from_f64);
        let [x1, y1] = p[1].map(Rat::from_f64);
        let dx = x1.sub(&x0);
        let dy = y1.sub(&y0);
        if dy == zero {
            // Inverting a constant-current segment would lose its local x
            // restriction. Check x = V-H(I) on the actual closed interval.
            let drop = y0.mul(&r.add(&k.mul(&y0).mul(&y0)));
            let x = v.sub(&drop);
            if x0 <= x && x <= x1 {
                atoms.push(Atom::point(Endpoint::Known(y0), index, 1));
            }
            continue;
        }
        // Multiply through by dx; take differences/products in exact Q, never
        // in f64. Even a near-vertical or folded segment is not rounded away.
        // dy*k I³ + (dx+dy*r) I − dx*y0 − dy*(V−x0) = 0.
        let c0 = zero.sub(&dx.mul(&y0).add(&dy.mul(&v.sub(&x0))));
        let c1 = dx.add(&dy.mul(&r));
        let c3 = dy.mul(&k);
        let (lo, hi) = if y0 < y1 { (y0, y1) } else { (y1, y0) };
        match closed_roots([c0, c1, zero.clone(), c3], &lo, &hi) {
            Err(reason) => return Ok(hold(reason)),
            Ok(Roots::All) => atoms.push(Atom {
                lo: Endpoint::Known(lo),
                hi: Endpoint::Known(hi),
                segments: vec![index],
                multiplicity: None,
            }),
            Ok(Roots::Finite(roots)) => {
                for a in roots {
                    let mult = a.multiplicity();
                    atoms.push(Atom::point(Endpoint::Root(a), index, mult));
                }
            }
        }
    }
    let exact = coalesce(atoms);
    if exact.is_empty() {
        return Ok(FoldedPrediction::empty(
            FoldedStatus::NoStaticSolution,
            "no_static_solution_anywhere_on_attested_local_domain",
        ));
    }
    let mut components = Vec::with_capacity(exact.len());
    for atom in &exact {
        let lower_a = atom.lo.display()?;
        let point = atom.multiplicity.is_some();
        components.push(FoldedComponent {
            kind: if point { FoldedKind::Point } else { FoldedKind::Interval },
            lower_a,
            upper_a: if point { lower_a } else { atom.hi.display()? },
            segment_indices: atom.segments.clone(),
            max_root_multiplicity: atom.multiplicity,
        });
    }
    Ok(FoldedPrediction {
        status: FoldedStatus::StaticSupport,
        reason: "exact_static_solutions_on_attested_piecewise_affine_domain",
        components,
        exact,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use FoldedRelation::{Disjoint, IntersectsStaticSupport as Hit, NoPrediction};
    use FoldedStatus::{Hold, NoStaticSolution, StaticSupport};

    fn model(knots: &[[f64; 2]], r: f64, k: f64) -> FoldedTerminalModel {
        FoldedTerminalModel {
            knots_vi: knots.to_vec(),
            segment_allowed: vec![true; knots.len() - 1],
            r_ohm: r,
            k_v_per_a3: k,
            qualified: true,
            local_domain_attested: true,
        }
    }
    fn predict(m: &FoldedTerminalModel, v: f64) -> FoldedPrediction {
        predict_folded_terminal_current(m, v).unwrap()
    }
    fn point(c: &FoldedComponent, value: f64, indices: &[usize], mult: usize) {
        assert_eq!(c.kind, FoldedKind::Point);
        assert_eq!(c.lower_a, [value; 2]);
        assert_eq!(c.upper_a, [value; 2]);
        assert_eq!(c.segment_indices, indices);
        assert_eq!(c.max_root_multiplicity, Some(mult));
    }

    #[test]
    fn signed_transfer_gives_two_static_roots_not_their_hull() {
        // Local I=3−x on [1,3]. It can itself be the signed combination
        // A−3B+3C of increasing sources A=3+2x, B=2x and C=x.
        let m = model(&[[1., 2.], [3., 0.]], 0.125, 0.5);
        let p = predict(&m, 21. / 8.);
        assert_eq!(p.status, StaticSupport);
        assert_eq!(p.components.len(), 2);
        point(&p.components[0], 0.5, &[0], 1);
        point(&p.components[1], 1., &[0], 1);
        assert_eq!(p.score_current([11. / 16., 13. / 16.]).unwrap(), Disjoint);
        assert_eq!(p.score_current([0.5, 0.75]).unwrap(), Hit);
        assert_eq!(p.score_current([1., 1.]).unwrap(), Hit);
    }

    #[test]
    fn piecewise_passive_line_and_linear_lead_give_three_positive_roots() {
        let knots = [[0.25, 5.25], [1., 6.], [2., 1.], [4., 3.]];
        let mut m = model(&knots, 1., 0.);
        let p = predict(&m, 6.);
        assert_eq!(p.components.len(), 3);
        point(&p.components[0], 2.5, &[2], 1);
        point(&p.components[1], 4.75, &[1], 1);
        point(&p.components[2], 5.5, &[0], 1);
        assert_eq!(p.score_current([3., 4.]).unwrap(), Disjoint);
        m.segment_allowed[1] = false;
        let gapped = predict(&m, 6.);
        assert_eq!(gapped.components.len(), 2);
        assert_eq!(gapped.score_current([4.75; 2]).unwrap(), Disjoint);
        assert_eq!(gapped.score_current([5.5; 2]).unwrap(), Hit);
        m.local_domain_attested = false;
        assert_eq!(predict(&m, 6.).score_current([4.75; 2]).unwrap(), NoPrediction);
    }

    #[test]
    fn shared_point_merges_once_and_flat_image_is_a_continuum() {
        let m = model(&[[0., 2.], [1., 1.], [2., 3.]], 0.5, 0.);
        let p = predict(&m, 1.5);
        assert_eq!(p.components.len(), 1);
        point(&p.components[0], 1., &[0, 1], 1);

        let m = model(&[[0., 4.], [1., 3.], [2., 2.], [3., 2.5]], 1., 0.);
        let p = predict(&m, 4.);
        assert_eq!(p.components.len(), 1);
        let c = &p.components[0];
        assert_eq!(c.kind, FoldedKind::Interval);
        assert_eq!(c.lower_a, [2.; 2]);
        assert_eq!(c.upper_a, [4.; 2]);
        assert_eq!(c.max_root_multiplicity, None);
        assert_eq!(c.segment_indices, [0, 1, 2]);
        assert_eq!(p.score_current([2.75; 2]).unwrap(), Hit);
        assert_eq!(p.score_current([1.9, 2.]).unwrap(), Hit);
        assert_eq!(p.score_current([4.125, 5.]).unwrap(), Disjoint);
    }

    #[test]
    fn repeated_roots_are_not_lost_and_distinct_roots_can_have_identical_displays() {
        // x=2−9I; at V=0, the unique in-domain current 1/3 is a double
        // root. At V=2⁻¹²⁵ it splits into two roots, strictly inside the same
        // binary64 bin. Rounding, sign-only bracketing and a display-based
        // sort/merge can all give the wrong answer.
        let m = model(&[[-2.5, 0.5], [2., 0.]], 0., 27.);
        let p = predict(&m, 0.);
        let a: f64 = 1. / 3.;
        let b = f64::from_bits(a.to_bits() + 1);
        assert_eq!(p.components.len(), 1);
        assert_eq!(p.components[0].lower_a, [a, b]);
        assert_eq!(p.components[0].max_root_multiplicity, Some(2));
        assert_eq!(p.score_current([a; 2]).unwrap(), Disjoint);
        assert_eq!(p.score_current([b; 2]).unwrap(), Disjoint);

        let lifted = predict(&m, f64::from_bits((1023 - 125) << 52));
        assert_eq!(lifted.components.len(), 2);
        for c in &lifted.components {
            assert_eq!(c.kind, FoldedKind::Point);
            assert_eq!(c.lower_a, [a, b]);
            assert_eq!(c.upper_a, [a, b]);
            assert_eq!(c.max_root_multiplicity, Some(1));
        }
        assert_eq!(lifted.score_current([a, b]).unwrap(), Hit);
        assert_eq!(lifted.score_current([a; 2]).unwrap(), Disjoint);
        assert_eq!(lifted.score_current([b; 2]).unwrap(), Disjoint);
        assert_eq!(predict(&m, -0.03125).status, NoStaticSolution);
        let triple = predict(&model(&[[-1., 1.], [1., -1.]], 1., 1.), 0.);
        assert_eq!(triple.components.len(), 1);
        point(&triple.components[0], 0., &[0], 3);
    }

    #[test]
    fn horizontal_law_respects_local_location_zero_lead_and_domain_gates() {
        let mut m = model(&[[0., 1.], [1., 1.], [2., 1.]], 0., 0.);
        m.segment_allowed[0] = false;
        let p = predict(&m, 1.);
        point(&p.components[0], 1., &[1], 1);
        let outside = predict(&m, 0.25);
        assert_eq!(outside.status, NoStaticSolution);
        assert_eq!(outside.score_current([1.; 2]).unwrap(), Disjoint);
        m.local_domain_attested = false;
        assert_eq!(predict(&m, 0.25).status, Hold);
        m.local_domain_attested = true;
        m.qualified = false;
        assert_eq!(predict(&m, 1.).score_current([1.; 2]).unwrap(), NoPrediction);
        m.qualified = true;
        m.segment_allowed[1] = false;
        assert_eq!(predict(&m, 1.).status, Hold);

        let rising = model(&[[0., -3.], [4., 5.]], 0., 0.);
        let direct = predict(&rising, 0.5);
        point(&direct.components[0], -2., &[0], 1);
        assert_eq!(predict(&rising, 5.).status, NoStaticSolution);
    }

    #[test]
    fn degenerate_hold_does_not_hide_malformed_inputs_or_claim_partial_set() {
        let base = model(&[[0., 0.], [1., 1.]], 1., 0.);
        let mut bad = base.clone();
        bad.qualified = false;
        bad.knots_vi[1][0] = -0.;
        assert!(predict_folded_terminal_current(&bad, 0.).is_err());
        let mut bad = base.clone();
        bad.r_ohm = -0.5;
        assert!(predict_folded_terminal_current(&bad, 0.).is_err());
        let mut bad = base.clone();
        bad.segment_allowed.clear();
        assert!(predict_folded_terminal_current(&bad, 0.).is_err());
        assert!(predict_folded_terminal_current(&base, f64::NAN).is_err());
        let p = predict(&base, 0.);
        assert!(p.score_current([3., 2.]).is_err());
        assert!(p.score_current([f64::NEG_INFINITY, 2.]).is_err());
        let long = model(&(0..258).map(|j| [f64::from(j), 0.]).collect::<Vec<_>>(), 1., 0.);
        assert_eq!(predict(&long, 1.).status, Hold);
    }

    #[test]
    fn hard_singletons_match_direct_substitution_in_original_local_coordinates() {
        // All operations below use small dyadics exactly representable even
        // after cubing, so this checks the original equations and domain mask
        // without using a root counter or a rounded expected current.
        let knots = [[-2., 1.], [-1., -1.5], [0., -1.5], [0.5, 1.], [2., -2.]];
        for (r, k) in [(0., 0.), (1., 0.), (0.25, 0.5)] {
            for flags in [[true, true, true, true], [true, false, true, false]] {
                let mut m = model(&knots, r, k);
                m.segment_allowed = flags.to_vec();
                for j in -6..=6 {
                    let v = f64::from(j) * 0.5;
                    let p = predict(&m, v);
                    assert_ne!(p.status, Hold);
                    for n in -20..=12 {
                        let i = f64::from(n) / 8.;
                        let x = v - (r * i + k * i * i * i);
                        let admissible = knots.windows(2).enumerate().any(|(idx, w)| {
                            let [x0, y0] = w[0];
                            let [x1, y1] = w[1];
                            flags[idx] && x0 <= x && x <= x1
                                && (x1-x0)*(i-y0) == (y1-y0)*(x-x0)
                        });
                        assert_eq!(p.score_current([i; 2]).unwrap() == Hit, admissible);
                    }
                }
            }
        }
    }
}
