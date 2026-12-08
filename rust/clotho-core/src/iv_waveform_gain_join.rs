//! Intersect exact closed positive-gain constraints over an ordered waveform.
//!
//! One gain per branch is the independent reference. All branches use the
//! same externally declared prior. Nothing here estimates observation error
//! or establishes a physical gain mechanism.

use crate::iv_shared_scale_ratio::ScaleRatio;
use crate::iv_waveform_gain_knot::KnotGainConstraint;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[derive(Clone, Debug)]
pub struct WaveformGainRow {
    pub branch: String,
    pub ordinal: u64,
    /// None declares that the expected knot lacks a supplied constraint.
    pub constraint: Option<KnotGainConstraint>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GainKnot {
    pub branch: String,
    pub ordinal: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GainBoundSource {
    PriorLower,
    PriorUpper,
    Knot(GainKnot),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GainBound {
    pub ratio: ScaleRatio,
    pub source: GainBoundSource,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GainConflict {
    /// This row admits no strictly positive gain even before the prior.
    ImpossibleKnot(GainKnot),
    /// The exact lower endpoint strictly exceeds the upper endpoint.
    Disjoint { lower: GainBound, upper: GainBound },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GainIntersection {
    Feasible { lower: GainBound, upper: GainBound },
    Contradiction(GainConflict),
}

impl GainIntersection {
    pub fn is_feasible(&self) -> bool {
        matches!(self, Self::Feasible { .. })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchGainIntersection {
    pub branch: String,
    pub intersection: GainIntersection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveformGainStatus {
    FeasibleShared,
    FeasiblePerBranchOnly,
    InfeasibleEvenIndependent,
    HoldMissing,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveformGainJoin {
    pub status: WaveformGainStatus,
    /// Intersection of supplied constraints only; inspect status and missing.
    pub shared: GainIntersection,
    /// Supplied-constraint intersections in first-appearance branch order.
    pub branches: Vec<BranchGainIntersection>,
    /// Number of observed knots incompatible even with their own gain in the prior.
    pub per_knot_conflicts: usize,
    /// First such incompatibility in acquisition order.
    pub first_per_knot_conflict: Option<(GainKnot, GainConflict)>,
    /// Declared unresolved knots in input order.
    pub missing: Vec<GainKnot>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WaveformGainJoinError {
    ReversedPrior,
    NoExpectedKnots,
    BlankBranch { row: usize },
    DuplicateKnot(GainKnot),
    ReversedKnot(GainKnot),
}

impl fmt::Display for WaveformGainJoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReversedPrior => write!(f, "waveform-gain lower prior exceeds upper prior"),
            Self::NoExpectedKnots => write!(f, "waveform-gain input has no expected knots"),
            Self::BlankBranch { row } => write!(f, "waveform-gain row {row} has a blank branch"),
            Self::DuplicateKnot(k) => write!(f, "duplicate waveform-gain knot {:?}/{}", k.branch, k.ordinal),
            Self::ReversedKnot(k) => write!(f, "reversed waveform-gain bounds at {:?}/{}", k.branch, k.ordinal),
        }
    }
}

impl std::error::Error for WaveformGainJoinError {}

struct Accumulator {
    lower: GainBound,
    upper: GainBound,
    empty: Option<GainKnot>,
}

impl Accumulator {
    fn new(lower: ScaleRatio, upper: ScaleRatio) -> Self {
        Self {
            lower: GainBound { ratio: lower, source: GainBoundSource::PriorLower },
            upper: GainBound { ratio: upper, source: GainBoundSource::PriorUpper },
            empty: None,
        }
    }

    fn apply(&mut self, knot: &GainKnot, constraint: &KnotGainConstraint) {
        match constraint {
            KnotGainConstraint::Any => {}
            KnotGainConstraint::Empty => {
                if self.empty.is_none() {
                    self.empty = Some(knot.clone());
                }
            }
            KnotGainConstraint::Closed { lower, upper } => {
                if let Some(lower) = lower {
                    if *lower > self.lower.ratio {
                        self.lower = GainBound {
                            ratio: *lower,
                            source: GainBoundSource::Knot(knot.clone()),
                        };
                    }
                }
                if *upper < self.upper.ratio {
                    self.upper = GainBound {
                        ratio: *upper,
                        source: GainBoundSource::Knot(knot.clone()),
                    };
                }
            }
        }
    }

    fn finish(self) -> GainIntersection {
        let Self { lower, upper, empty } = self;
        if let Some(knot) = empty {
            GainIntersection::Contradiction(GainConflict::ImpossibleKnot(knot))
        } else if lower.ratio > upper.ratio {
            GainIntersection::Contradiction(GainConflict::Disjoint { lower, upper })
        } else {
            GainIntersection::Feasible { lower, upper }
        }
    }
}

/// Test compatibility for all declared knots (which the caller must enumerate).
///
/// Bounds are closed; a singleton is feasible. The first intrinsically
/// impossible knot is preferred as a witness; otherwise the maximum lower
/// and minimum upper endpoints are reported. Ties prefer the prior and then
/// the earliest input row. With missing knots, a known infeasible branch is
/// conclusive because adding constraints cannot restore feasibility. Every
/// other partial result remains on hold; the supplied-subset intersections,
/// including any known shared-only contradiction, remain available.
pub fn join_waveform_gain(
    rows: &[WaveformGainRow],
    prior_lower: ScaleRatio,
    prior_upper: ScaleRatio,
) -> Result<WaveformGainJoin, WaveformGainJoinError> {
    if prior_lower > prior_upper {
        return Err(WaveformGainJoinError::ReversedPrior);
    }
    if rows.is_empty() {
        return Err(WaveformGainJoinError::NoExpectedKnots);
    }
    let mut seen = BTreeSet::new();
    let mut indices = BTreeMap::new();
    let mut branch_accumulators = Vec::new();
    let mut shared = Accumulator::new(prior_lower, prior_upper);
    let mut missing = Vec::new();
    let mut per_knot_conflicts = 0;
    let mut first_per_knot_conflict = None;
    for (i, row) in rows.iter().enumerate() {
        if row.branch.trim().is_empty() {
            return Err(WaveformGainJoinError::BlankBranch { row: i });
        }
        let knot = GainKnot { branch: row.branch.clone(), ordinal: row.ordinal };
        if !seen.insert((row.branch.as_str(), row.ordinal)) {
            return Err(WaveformGainJoinError::DuplicateKnot(knot));
        }
        let branch_index = *indices.entry(row.branch.as_str()).or_insert_with(|| {
            let index = branch_accumulators.len();
            branch_accumulators.push((&row.branch, Accumulator::new(prior_lower, prior_upper)));
            index
        });
        if let Some(constraint) = &row.constraint {
            if let KnotGainConstraint::Closed { lower: Some(lower), upper } = constraint {
                if lower > upper {
                    return Err(WaveformGainJoinError::ReversedKnot(knot));
                }
            }
            let mut one = Accumulator::new(prior_lower, prior_upper);
            one.apply(&knot, constraint);
            if let GainIntersection::Contradiction(conflict) = one.finish() {
                per_knot_conflicts += 1;
                if first_per_knot_conflict.is_none() {
                    first_per_knot_conflict = Some((knot.clone(), conflict));
                }
            }
            branch_accumulators[branch_index].1.apply(&knot, constraint);
            shared.apply(&knot, constraint);
        } else {
            missing.push(knot);
        }
    }
    let branches: Vec<_> = branch_accumulators
        .into_iter()
        .map(|(branch, acc)| BranchGainIntersection {
            branch: branch.clone(),
            intersection: acc.finish(),
        })
        .collect();
    let shared = shared.finish();
    let status = if branches.iter().any(|b| !b.intersection.is_feasible()) {
        WaveformGainStatus::InfeasibleEvenIndependent
    } else if !missing.is_empty() {
        WaveformGainStatus::HoldMissing
    } else if !shared.is_feasible() {
        WaveformGainStatus::FeasiblePerBranchOnly
    } else {
        WaveformGainStatus::FeasibleShared
    };
    Ok(WaveformGainJoin { status, shared, branches, missing, per_knot_conflicts, first_per_knot_conflict })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(n: f64, d: f64) -> ScaleRatio {
        ScaleRatio::new(n, d).unwrap()
    }

    fn knot(branch: &str, ordinal: u64) -> GainKnot {
        GainKnot { branch: branch.into(), ordinal }
    }

    fn row(branch: &str, ordinal: u64, constraint: Option<KnotGainConstraint>) -> WaveformGainRow {
        WaveformGainRow { branch: branch.into(), ordinal, constraint }
    }

    fn closed(lower: ScaleRatio, upper: ScaleRatio) -> Option<KnotGainConstraint> {
        Some(KnotGainConstraint::Closed { lower: Some(lower), upper })
    }

    fn check(rows: &[WaveformGainRow]) -> WaveformGainJoin {
        join_waveform_gain(rows, r(1.0, 1.0), r(4.0, 1.0)).unwrap()
    }

    #[test]
    fn separates_per_knot_prior_failure_from_within_branch_incompatibility() {
        let a = row("a", 1, closed(r(1.0,1.0),r(2.0,1.0)));
        let b = row("a", 2, closed(r(3.0,1.0),r(4.0,1.0)));
        let q = check(&[a.clone(), b.clone()]);
        assert_eq!(q.status, WaveformGainStatus::InfeasibleEvenIndependent);
        assert_eq!((q.per_knot_conflicts, q.first_per_knot_conflict), (0,None));
        let q = check(&[
            a, b, row("b",3,closed(r(5.0,1.0),r(6.0,1.0))),
            row("b",4,Some(KnotGainConstraint::Empty)),
        ]);
        assert_eq!(q.per_knot_conflicts, 2);
        let (first, conflict) = q.first_per_knot_conflict.unwrap();
        assert_eq!(first, knot("b",3));
        assert!(matches!(conflict, GainConflict::Disjoint { upper, .. }
            if upper.source == GainBoundSource::PriorUpper));
    }

    #[test]
    fn singleton_and_exact_tie_use_earliest_bound_and_preserve_order() {
        let out = check(&[
            row("z", 3, closed(r(4.0, 2.0), r(3.0, 1.0))),
            row("a", 3, closed(r(2.0, 1.0), r(4.0, 2.0))),
            row("z", 4, Some(KnotGainConstraint::Any)),
        ]);
        assert_eq!(out.status, WaveformGainStatus::FeasibleShared);
        assert_eq!(out.branches.iter().map(|x| x.branch.as_str()).collect::<Vec<_>>(), ["z","a"]);
        let GainIntersection::Feasible { lower, upper } = out.shared else { panic!("not feasible") };
        assert_eq!(lower.ratio, upper.ratio);
        assert_eq!(lower.ratio.denominator(), 2.0);
        assert_eq!(lower.source, GainBoundSource::Knot(knot("z", 3)));
        assert_eq!(upper.source, GainBoundSource::Knot(knot("a", 3)));
    }

    #[test]
    fn near_equal_strict_cross_branch_conflict_has_exact_witnesses() {
        let a = (1u64 << 52) as f64;
        let low = r(a+1.0, a);
        let high = r(a+2.0, a+1.0);
        assert_eq!((a+1.0)/a, (a+2.0)/(a+1.0));
        let out = check(&[
            row("z", 8, closed(low, r(3.0, 1.0))),
            row("a", 9, closed(r(1.0, 1.0), high)),
        ]);
        assert_eq!(out.status, WaveformGainStatus::FeasiblePerBranchOnly);
        assert!(out.branches.iter().all(|x| x.intersection.is_feasible()));
        assert_eq!(out.shared, GainIntersection::Contradiction(GainConflict::Disjoint {
            lower: GainBound { ratio: low, source: GainBoundSource::Knot(knot("z",8)) },
            upper: GainBound { ratio: high, source: GainBoundSource::Knot(knot("a",9)) },
        }));
    }

    #[test]
    fn prior_conflict_is_conclusive_even_with_missing_knots() {
        let out = check(&[
            row("one", 1, None),
            row("two", 1, Some(KnotGainConstraint::Closed { lower: None, upper: r(1.0, 2.0) })),
        ]);
        assert_eq!(out.status, WaveformGainStatus::InfeasibleEvenIndependent);
        assert_eq!(out.missing, [knot("one", 1)]);
        let GainIntersection::Contradiction(GainConflict::Disjoint { lower, upper }) = &out.branches[1].intersection else { panic!("missing prior conflict") };
        assert_eq!(lower.source, GainBoundSource::PriorLower);
        assert_eq!(upper.source, GainBoundSource::Knot(knot("two", 1)));
    }

    #[test]
    fn shared_contradiction_with_missing_is_hold_not_per_branch_feasibility() {
        let out = check(&[
            row("a", 1, closed(r(3.0,1.0), r(4.0,1.0))),
            row("b", 1, None),
            row("b", 2, closed(r(1.0,1.0), r(2.0,1.0))),
        ]);
        assert_eq!(out.status, WaveformGainStatus::HoldMissing);
        assert!(!out.shared.is_feasible());
        assert!(out.branches.iter().all(|x| x.intersection.is_feasible()));
    }

    #[test]
    fn always_impossible_prefers_first_single_row_witness() {
        let out = check(&[
            row("a", 3, Some(KnotGainConstraint::Empty)),
            row("b", 1, None),
            row("a", 1, Some(KnotGainConstraint::Empty)),
        ]);
        assert_eq!(out.status, WaveformGainStatus::InfeasibleEvenIndependent);
        assert_eq!(out.shared, GainIntersection::Contradiction(GainConflict::ImpossibleKnot(knot("a", 3))));
    }

    #[test]
    fn two_observed_conflicting_knots_in_same_branch_are_conclusive() {
        let out = check(&[
            row("a", 1, closed(r(3.0,1.0), r(4.0,1.0))),
            row("a", 2, closed(r(1.0,1.0), r(2.0,1.0))),
            row("a", 3, None),
        ]);
        assert_eq!(out.status, WaveformGainStatus::InfeasibleEvenIndependent);
        assert_eq!(out.shared, out.branches[0].intersection);
    }

    #[test]
    fn rejects_malformed_prior_roster_and_impossible_precomputed_order() {
        let lo = r(1.0,1.0);
        let hi = r(2.0,1.0);
        assert_eq!(join_waveform_gain(&[], hi, lo), Err(WaveformGainJoinError::ReversedPrior));
        assert_eq!(join_waveform_gain(&[], lo, hi), Err(WaveformGainJoinError::NoExpectedKnots));
        assert_eq!(
            join_waveform_gain(&[row(" ",1,None)], lo, hi),
            Err(WaveformGainJoinError::BlankBranch { row: 0 }),
        );
        assert_eq!(
            join_waveform_gain(&[row("a",2,None), row("a",2,None)], lo, hi),
            Err(WaveformGainJoinError::DuplicateKnot(knot("a",2))),
        );
        assert_eq!(
            join_waveform_gain(&[row("a",2,closed(hi,lo))], lo, hi),
            Err(WaveformGainJoinError::ReversedKnot(knot("a",2))),
        );
    }

    #[test]
    fn prior_wins_exact_ties_and_all_missing_never_passes() {
        let eq = r(1.0,1.0);
        let out = join_waveform_gain(&[row("a", 0, closed(r(2.0,2.0), r(3.0,3.0)))], eq, eq).unwrap();
        assert_eq!(out.status, WaveformGainStatus::FeasibleShared);
        let GainIntersection::Feasible { lower, upper } = out.shared else { panic!("not feasible") };
        assert_eq!(lower.source, GainBoundSource::PriorLower);
        assert_eq!(upper.source, GainBoundSource::PriorUpper);
        let out = check(&[row("a", 0, None)]);
        assert_eq!(out.status, WaveformGainStatus::HoldMissing);
        assert!(out.shared.is_feasible());
    }
}
