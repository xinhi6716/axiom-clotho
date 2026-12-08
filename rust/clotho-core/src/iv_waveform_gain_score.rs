//! Cohort reporting for signed waveform compatibility with a common gain.
//! HOLD is a distinct outcome and remains in every denominator.
use crate::iv_waveform_gain_join::WaveformGainStatus;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveformGainScoreCase {
    pub case_id: String,
    pub group_id: String,
    pub status: WaveformGainStatus,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaveformGainCounts {
    pub feasible_shared: usize,
    pub feasible_per_branch_only: usize,
    pub infeasible_even_independent: usize,
    pub hold_missing: usize,
}

impl WaveformGainCounts {
    fn record(&mut self, status: WaveformGainStatus) {
        match status {
            WaveformGainStatus::FeasibleShared => self.feasible_shared += 1,
            WaveformGainStatus::FeasiblePerBranchOnly => self.feasible_per_branch_only += 1,
            WaveformGainStatus::InfeasibleEvenIndependent => self.infeasible_even_independent += 1,
            WaveformGainStatus::HoldMissing => self.hold_missing += 1,
        }
    }

    pub fn case_count(self) -> usize {
        self.feasible_shared
            + self.feasible_per_branch_only
            + self.infeasible_even_independent
            + self.hold_missing
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaveformGainFractions {
    pub feasible_shared: f64,
    pub feasible_per_branch_only: f64,
    pub infeasible_even_independent: f64,
    pub hold_missing: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveformGainGroupScore {
    pub group_id: String,
    pub counts: WaveformGainCounts,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WaveformGainScore {
    pub total: WaveformGainCounts,
    /// Sorted by group ID, independent of case input order.
    pub groups: Vec<WaveformGainGroupScore>,
    /// Each declared group weighs equally; every case, including HOLD, is counted.
    pub macro_fractions: WaveformGainFractions,
}

/// Summarize one mutually exclusive status per case under externally assigned groups.
/// This reports compatibility, not a model accuracy or confidence estimate.
pub fn summarize_waveform_gain(cases: &[WaveformGainScoreCase]) -> Result<WaveformGainScore, String> {
    if cases.is_empty() {
        return Err("Waveform gain scoring requires at least one case".into());
    }
    let mut seen = BTreeSet::new();
    let mut by_group: BTreeMap<&str, WaveformGainCounts> = BTreeMap::new();
    let mut total = WaveformGainCounts::default();
    for case in cases {
        if case.case_id.trim().is_empty() || case.group_id.trim().is_empty() {
            return Err("Waveform gain scoring requires nonblank case and group IDs".into());
        }
        if !seen.insert(case.case_id.as_str()) {
            return Err(format!(
                "Duplicate waveform gain case ID: {:?}",
                case.case_id
            ));
        }
        by_group
            .entry(case.group_id.as_str())
            .or_default()
            .record(case.status);
        total.record(case.status);
    }

    let mut macro_fractions = WaveformGainFractions::default();
    let group_count = by_group.len() as f64;
    let groups = by_group
        .into_iter()
        .map(|(group_id, counts)| {
            let n = counts.case_count() as f64;
            macro_fractions.feasible_shared += (counts.feasible_shared as f64 / n) / group_count;
            macro_fractions.feasible_per_branch_only +=
                (counts.feasible_per_branch_only as f64 / n) / group_count;
            macro_fractions.infeasible_even_independent +=
                (counts.infeasible_even_independent as f64 / n) / group_count;
            macro_fractions.hold_missing += (counts.hold_missing as f64 / n) / group_count;
            WaveformGainGroupScore {
                group_id: group_id.to_owned(),
                counts,
            }
        })
        .collect();
    Ok(WaveformGainScore {
        total,
        groups,
        macro_fractions,
    })
}

/// Reporting-only branch denominators, separate from the case compatibility status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveformGainBranchSupport {
    pub branch_id: String,
    pub expected_knots: usize,
    pub observed_knots: usize,
    /// Observed knots for which the anchor is nonzero; zero anchors still constrain feasibility.
    pub nonzero_anchor_knots: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveformGainBranchSupportSummary {
    pub branch_id: String,
    pub expected_knots: usize,
    pub observed_knots: usize,
    pub missing_knots: usize,
    pub nonzero_anchor_knots: usize,
    pub zero_anchor_knots: usize,
}

/// Validate counts and retain the supplied acquisition branch ordering.
/// Unobserved anchors are never counted as observed zeros.
pub fn summarize_waveform_branch_support(
    branches: &[WaveformGainBranchSupport],
) -> Result<Vec<WaveformGainBranchSupportSummary>, String> {
    if branches.is_empty() {
        return Err("Waveform gain support requires at least one declared branch".into());
    }
    let mut seen = BTreeSet::new();
    branches
        .iter()
        .map(|b| {
            if b.branch_id.trim().is_empty() || !seen.insert(b.branch_id.as_str()) {
                return Err("Waveform gain support requires nonblank unique branch IDs".into());
            }
            if b.expected_knots == 0
                || b.observed_knots > b.expected_knots
                || b.nonzero_anchor_knots > b.observed_knots
            {
                return Err(format!("Invalid waveform gain knot counts for {:?}", b.branch_id));
            }
            Ok(WaveformGainBranchSupportSummary {
                branch_id: b.branch_id.clone(),
                expected_knots: b.expected_knots,
                observed_knots: b.observed_knots,
                missing_knots: b.expected_knots - b.observed_knots,
                nonzero_anchor_knots: b.nonzero_anchor_knots,
                zero_anchor_knots: b.observed_knots - b.nonzero_anchor_knots,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use WaveformGainStatus::*;

    fn case(id: &str, group: &str, status: WaveformGainStatus) -> WaveformGainScoreCase {
        WaveformGainScoreCase {
            case_id: id.into(),
            group_id: group.into(),
            status,
        }
    }

    #[test]
    fn equal_group_weight_not_equal_case_weight_and_hold_is_kept() {
        let mut cases = [
            case("s1", "z", FeasibleShared),
            case("s2", "z", FeasibleShared),
            case("b", "z", FeasiblePerBranchOnly),
            case("i", "z", InfeasibleEvenIndependent),
            case("h", "a", HoldMissing),
        ];
        let score = summarize_waveform_gain(&cases).unwrap();
        assert_eq!(
            score.total,
            WaveformGainCounts {
                feasible_shared: 2,
                feasible_per_branch_only: 1,
                infeasible_even_independent: 1,
                hold_missing: 1,
            }
        );
        assert_eq!(score.total.case_count(), 5);
        assert_eq!(score.groups[0].group_id, "a");
        assert_eq!(score.groups[1].group_id, "z");
        assert_eq!(
            score.macro_fractions,
            WaveformGainFractions {
                feasible_shared: 0.25,
                feasible_per_branch_only: 0.125,
                infeasible_even_independent: 0.125,
                hold_missing: 0.5,
            }
        );
        cases.reverse();
        assert_eq!(summarize_waveform_gain(&cases).unwrap(), score);
    }

    #[test]
    fn rejects_empty_unlabelled_or_duplicated_cases() {
        assert!(summarize_waveform_gain(&[]).is_err());
        for (id, group) in [("", "g"), ("i", " "), ("\n", "g")] {
            assert!(summarize_waveform_gain(&[case(id, group, HoldMissing)]).is_err());
        }
        assert!(summarize_waveform_gain(&[
            case("same", "g1", FeasibleShared),
            case("same", "g2", HoldMissing),
        ])
        .is_err());
    }

    #[test]
    fn all_hold_does_not_vanish() {
        let score = summarize_waveform_gain(&[case("missing", "group", HoldMissing)]).unwrap();
        assert_eq!(score.total.case_count(), 1);
        assert_eq!(score.macro_fractions.hold_missing, 1.0);
        assert_eq!(score.macro_fractions.feasible_shared, 0.0);
    }

    fn branch(
        id: &str,
        expected: usize,
        observed: usize,
        nonzero: usize,
    ) -> WaveformGainBranchSupport {
        WaveformGainBranchSupport {
            branch_id: id.into(),
            expected_knots: expected,
            observed_knots: observed,
            nonzero_anchor_knots: nonzero,
        }
    }

    #[test]
    fn registered_branch_order_and_missing_distinct_from_zero() {
        let summary = summarize_waveform_branch_support(&[
            branch("rising", 4, 3, 1),
            branch("return", 2, 0, 0),
        ])
        .unwrap();
        assert_eq!(summary[0].branch_id, "rising");
        assert_eq!(summary[0].missing_knots, 1);
        assert_eq!(summary[0].zero_anchor_knots, 2);
        assert_eq!(summary[1].branch_id, "return");
        assert_eq!(summary[1].missing_knots, 2);
        assert_eq!(summary[1].zero_anchor_knots, 0);
    }

    #[test]
    fn branch_support_rejects_contradictory_counts_and_duplicate_ids() {
        assert!(summarize_waveform_branch_support(&[]).is_err());
        for row in [
            branch("", 1, 0, 0),
            branch("b", 0, 0, 0),
            branch("b", 1, 2, 1),
            branch("b", 2, 0, 1),
        ] {
            assert!(summarize_waveform_branch_support(&[row]).is_err());
        }
        assert!(summarize_waveform_branch_support(&[
            branch("same", 1, 0, 0),
            branch("same", 1, 1, 1),
        ])
        .is_err());
    }
}
