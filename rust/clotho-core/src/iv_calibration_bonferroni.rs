//! Fair fixed-total-risk control for the two-coordinate I–V forecast.
//!
//! For total error probability alpha, preassign a fraction w of it to the
//! rate and 1-w to the right-state band. Bonferroni ranks the two *whole-owner*
//! maxima at 1-alpha*w and 1-alpha*(1-w). The joint arm ranks their normalized
//! maximum at 1-alpha. Both use the very same qualified records and identity
//! split; the allocation must NEVER be selected using calibration or test
//! labels. No independence of the two errors is required. The usual marginal
//! new-owner interpretation still requires exchangeability of entire physical
//! owners, a frozen protocol/scales, and valid labels.
//!
//! Exact cutoff and held score comparisons are before binary64 display. They
//! are not observed issuance, conditional coverage of a selected subpopulation,
//! measured waveform accuracy, or proof that either method is always narrower.

use crate::{
    iv_forest_rational::Rat,
    iv_joint_forecast_calibration::{
        calibrate_joint_forecast, JointCalibrationEpisode, JointCalibrationSpec,
        JointForecastCalibration, JointForecastLimits,
    },
    iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeMap;

type Error = &'static str;
type Scores = [Rat; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComparisonArm {
    Joint,
    Bonferroni,
}

/// Arm order in all two-element arrays is joint, then Bonferroni.
/// Exact normalized cutoffs use unsigned binary continued-fraction terms.
#[derive(Clone, Debug)]
pub struct OwnerCalibrationComparison {
    pub calibration_owners: usize,
    pub episode_count: usize,
    /// Joint, Bonferroni rate, Bonferroni right.
    pub ranks: [usize; 3],
    pub joint_cutoff_cf: Option<Vec<String>>,
    pub bonferroni_cutoffs_cf: Option<[Vec<String>; 2]>,
    /// In-sample simultaneous covered-owner counts, not independent coverage.
    pub calibration_by_arm: [Option<usize>; 2],
    joint: JointForecastCalibration,
    // Two physical-unit slacks, exact and independent of binary64 display.
    bonf: Option<Scores>,
}

/// Post-fit exact score events on a complete, independently qualified held
/// roster. If an arm cannot be calibrated it has no count, not zero coverage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldComparison {
    pub owners: usize,
    pub episodes: usize,
    pub covered: [Option<usize>; 2],
    /// Both / joint only / Bonferroni only / neither. Present iff both finite.
    pub cells: Option<[usize; 4]>,
}

fn allocated_rank(g: usize, coverage: [u64; 2], share: [u64; 2]) -> usize {
    // ceil((g+1)(1-a)) = g+1 - floor((g+1)a). The exact allocated
    // a's numerator and denominator, each a product of two u64, fit u128,
    // but multiplying either by g+1 may NOT. Accumulate using only bounded
    // remainder additions (g <= the validated owner cap, 4096).
    let numerator = u128::from(coverage[1] - coverage[0]) * u128::from(share[0]);
    let denominator = u128::from(coverage[1]) * u128::from(share[1]);
    let gap = denominator - numerator;
    let (mut rem, mut whole) = (0u128, 0usize);
    for _ in 0..=g {
        if rem >= gap {
            rem -= gap;
            whole += 1;
        } else {
            rem += numerator;
        }
    }
    g + 1 - whole
}

// Called only after the original joint authority has validated every row
// (even in HOLD). Work in physical units: multiplying a score coordinate by
// its fixed positive unit preserves its order, including ties.
fn maxima(rows: &[JointCalibrationEpisode]) -> BTreeMap<&str, Scores> {
    let mut out = BTreeMap::<&str, Scores>::new();
    let z = Rat::from_i64(0);
    for row in rows {
        let r = Rat::from_f64(row.required_rate)
            .sub(&Rat::from_f64(row.base_rate))
            .max(z.clone());
        let measured = Rat::from_f64(row.observed_right);
        let e = Rat::from_f64(row.right_band[0])
            .sub(&measured)
            .max(measured.sub(&Rat::from_f64(row.right_band[1])))
            .max(z.clone());
        let pair = out
            .entry(&row.owner)
            .or_insert_with(|| [z.clone(), z.clone()]);
        if r > pair[0] {
            pair[0] = r;
        }
        if e > pair[1] {
            pair[1] = e;
        }
    }
    out
}
fn inside(x: &Scores, q: &Scores) -> bool {
    x[0] <= q[0] && x[1] <= q[1]
}

/// Fit from registered rows; an existing v1 aggregate cannot reconstruct a
/// different order statistic. Error-share is a strict fraction (numerator,
/// denominator); e.g. [1,2] splits total alpha equally. A missing finite
/// component rank holds the whole Bonferroni arm, not a half-calibrated result.
pub fn compare_owner_calibrations(
    spec: &JointCalibrationSpec,
    design: &[String],
    calibration_roster: &[(String, String)],
    held: &[String],
    episodes: &[JointCalibrationEpisode],
    rate_error_share: [u64; 2],
) -> Result<OwnerCalibrationComparison, Error> {
    if rate_error_share[0] == 0 || rate_error_share[0] >= rate_error_share[1] {
        return Err(
            "rate error share must be a preassigned fraction strictly between zero and one",
        );
    }
    let joint = calibrate_joint_forecast(spec, design, calibration_roster, held, episodes)?;
    let rec = joint.record();
    let g = joint.owners();
    let kr = allocated_rank(g, spec.coverage, rate_error_share);
    let ke = allocated_rank(
        g,
        spec.coverage,
        [
            rate_error_share[1] - rate_error_share[0],
            rate_error_share[1],
        ],
    );
    let (bonf, n) = if spec.evidence_qualified && kr <= g && ke <= g {
        let scores = maxima(episodes);
        let take = |i: usize, k: usize| {
            let mut v: Vec<Rat> = scores.values().map(|x| x[i].clone()).collect();
            v.select_nth_unstable(k - 1).1.clone()
        };
        let q = [take(0, kr), take(1, ke)];
        let n = scores.values().filter(|x| inside(x, &q)).count();
        (Some(q), Some(n))
    } else {
        (None, None)
    };
    let units = [spec.rate_scale, spec.endpoint_scale];
    let bonferroni_cutoffs_cf = bonf
        .as_ref()
        .map(|q| std::array::from_fn(|i| cf(&q[i].div(&Rat::from_f64(units[i]))).1));
    Ok(OwnerCalibrationComparison {
        calibration_owners: g,
        episode_count: rec.episode_count,
        ranks: [rec.rank, kr, ke],
        joint_cutoff_cf: rec.cutoffs_cf.as_ref().map(|c| c[0].clone()),
        bonferroni_cutoffs_cf,
        calibration_by_arm: [rec.covered.map(|c| c[3]), n],
        joint,
        bonf,
    })
}

impl OwnerCalibrationComparison {
    pub fn status(&self, arm: ComparisonArm) -> &'static str {
        match arm {
            ComparisonArm::Joint => self.joint.status(),
            ComparisonArm::Bonferroni if !self.joint.is_qualified() => {
                "hold_unqualified_calibration_evidence"
            }
            ComparisonArm::Bonferroni if self.bonf.is_none() => "hold_insufficient_component_rank",
            ComparisonArm::Bonferroni => "calibrated_bonferroni_owner_candidate",
        }
    }

    /// Pure arithmetic on a frozen baseline, with outward binary64 enclosure.
    /// Caller must check availability, owner eligibility, and protocol before
    /// any actual prospective issuance.
    pub fn limits(
        &self,
        arm: ComparisonArm,
        base_rate: f64,
        right_band: [f64; 2],
    ) -> Result<JointForecastLimits, Error> {
        if matches!(arm, ComparisonArm::Joint) {
            return self.joint.limits(base_rate, right_band);
        }
        if !base_rate.is_finite()
            || base_rate < 0.0
            || !right_band.iter().all(|x| x.is_finite())
            || right_band[0] > right_band[1]
        {
            return Err("invalid predeclared rate or external right band");
        }
        let q = self.bonf.as_ref().ok_or_else(|| self.status(arm))?;
        let overflow = "outward projection exceeds finite binary64";
        Ok(JointForecastLimits {
            rate_upper: Rat::from_f64(base_rate).add(&q[0]).bracket()[1].ok_or(overflow)?,
            right_band: [
                Rat::from_f64(right_band[0]).sub(&q[1]).bracket()[0].ok_or(overflow)?,
                Rat::from_f64(right_band[1]).add(&q[1]).bracket()[1].ok_or(overflow)?,
            ],
        })
    }

    /// Use only after the predeclared held outcomes are revealed. Require
    /// every registered episode and every held owner. All repeats contribute
    /// to their own owner's worst pair, not extra votes. This is evaluation;
    /// there is no refit, update, or removal of the hardest labels. Roster
    /// freeze and physical ID truth remain experiment-level requirements.
    pub fn score_held(
        &self,
        roster: &[(String, String)],
        rows: &[JointCalibrationEpisode],
        labels_qualified: bool,
    ) -> Result<HeldComparison, Error> {
        let original = self.joint.record();
        let mut validation = original.spec;
        // Run the original complete role/row/value validation in HOLD mode:
        // no cutoff is ever derived from held rows.
        validation.evidence_qualified = false;
        let checked = calibrate_joint_forecast(
            &validation,
            &original.design_owners,
            roster,
            &original.calibration_owners,
            rows,
        )?
        .record();
        if checked.calibration_owners != original.held_owners {
            return Err("held episode roster does not cover exactly the predeclared held owners");
        }
        let mut report = HeldComparison {
            owners: checked.calibration_owners.len(),
            episodes: rows.len(),
            covered: [None, None],
            cells: None,
        };
        if !labels_qualified || !self.joint.is_finite() {
            return Ok(report);
        }
        let (r, e) = self.joint.exact_limits(0.0, [0.0; 2])?;
        let joint = [r, e[1].clone()];
        let mut cells = [0usize; 4];
        let mut nj = 0;
        for x in maxima(rows).values() {
            let j = inside(x, &joint);
            nj += usize::from(j);
            if let Some(ref q) = self.bonf {
                let b = inside(x, q);
                let i = match (j, b) {
                    (true, true) => 0,
                    (true, false) => 1,
                    (false, true) => 2,
                    (false, false) => 3,
                };
                cells[i] += 1;
            }
        }
        report.covered[0] = Some(nj);
        if self.bonf.is_some() {
            report.covered[1] = Some(cells[0] + cells[2]);
            report.cells = Some(cells);
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> JointCalibrationSpec {
        JointCalibrationSpec {
            protocol_id: "frozen".into(),
            rate_scale: 1.0,
            endpoint_scale: 1.0,
            available_at: 0.0,
            evidence_qualified: true,
            coverage: [9, 10],
        }
    }
    fn row(owner: impl Into<String>, episode: &str, r: f64, e: f64) -> JointCalibrationEpisode {
        JointCalibrationEpisode {
            owner: owner.into(),
            episode: episode.into(),
            base_rate: 0.,
            required_rate: r,
            right_band: [0., 0.],
            observed_right: e,
        }
    }
    fn roster(rows: &[JointCalibrationEpisode]) -> Vec<(String, String)> {
        rows.iter()
            .map(|x| (x.owner.clone(), x.episode.clone()))
            .collect()
    }
    fn basic(g: usize) -> Vec<JointCalibrationEpisode> {
        (0..g)
            .map(|i| row(format!("cal-{i}"), "first", i as f64, 0.))
            .collect()
    }
    fn fit(
        s: &JointCalibrationSpec,
        rows: &[JointCalibrationEpisode],
        held: &[&str],
        share: [u64; 2],
    ) -> OwnerCalibrationComparison {
        compare_owner_calibrations(
            s,
            &["design".into()],
            &roster(rows),
            &held.iter().map(|h| h.to_string()).collect::<Vec<_>>(),
            rows,
            share,
        )
        .unwrap()
    }

    #[test]
    fn equal_total_and_same_denominator_in_leave_whole_owner_out() {
        let all: Vec<_> = (0..20)
            .map(|i| row(format!("unit-{i}"), "a", i as f64, (19 - i) as f64))
            .collect();
        let mut totals = [0; 4];
        for (i, h) in all.iter().enumerate() {
            let rs: Vec<_> = all
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != i)
                .map(|(_, r)| r.clone())
                .collect();
            let cal = fit(&spec(), &rs, &[h.owner.as_str()], [1, 2]);
            assert_eq!(cal.ranks, [18, 19, 19]);
            let hs = std::slice::from_ref(h);
            let out = cal.score_held(&roster(hs), hs, true).unwrap();
            assert_eq!((out.owners, out.episodes), (1, 1));
            for (t, n) in totals.iter_mut().zip(out.cells.unwrap()) {
                *t += n;
            }
        }
        assert_eq!(totals, [18, 0, 0, 2]);
    }

    #[test]
    fn distinguishes_two_non_nested_sets_on_the_same_four_owners_including_repeats() {
        let mut r = vec![];
        for i in 0..19 {
            r.push(row(format!("c-{i}"), "a", if i == 0 { 9. } else { 1. }, 0.));
        }
        let c = fit(&spec(), &r, &["both", "j", "b", "neither"], [1, 2]);
        assert_eq!(c.calibration_by_arm, [Some(18), Some(19)]);
        assert_eq!(
            c.limits(ComparisonArm::Joint, 0., [0.; 2])
                .unwrap()
                .right_band,
            [-1., 1.]
        );
        assert_eq!(
            c.limits(ComparisonArm::Bonferroni, 0., [0.; 2])
                .unwrap()
                .rate_upper,
            9.
        );
        let mut h = vec![
            row("both", "a", 1., 0.),
            row("j", "a", 1., -1.),
            row("b", "a", 2., 0.),
            row("neither", "a", 1., 0.),
            row("neither", "b", 10., 0.),
        ];
        for i in 0..50 {
            h.push(row("neither", &format!("easy-{i}"), 0., 0.));
        }
        let registered = roster(&h);
        h.reverse();
        let x = c.score_held(&registered, &h, true).unwrap();
        assert_eq!(
            x,
            HeldComparison {
                owners: 4,
                episodes: 55,
                covered: [Some(2), Some(2)],
                cells: Some([1, 1, 1, 1])
            }
        );
        assert!(c.score_held(&registered, &h[1..], true).is_err());
        assert!(c
            .score_held(&registered, &h, false)
            .unwrap()
            .cells
            .is_none());
    }

    #[test]
    fn finite_sample_frontiers_and_unqualified_rows_fail_closed() {
        let h = [row("test", "a", 0., 0.)];
        for (g, expected) in [
            (8, [false, false]),
            (9, [true, false]),
            (18, [true, false]),
            (19, [true, true]),
        ] {
            let c = fit(&spec(), &basic(g), &["test"], [1, 2]);
            assert_eq!(
                [
                    c.joint_cutoff_cf.is_some(),
                    c.bonferroni_cutoffs_cf.is_some()
                ],
                expected
            );
            let counts = c.score_held(&roster(&h), &h, true).unwrap();
            assert_eq!(counts.covered, expected.map(|can| can.then_some(1)));
            assert_eq!(counts.cells.is_some(), expected[0] && expected[1]);
        }
        let mut s = spec();
        s.evidence_qualified = false;
        let c = fit(&s, &basic(100), &["test"], [1, 2]);
        assert_eq!(c.calibration_by_arm, [None, None]);
        assert_eq!(
            c.score_held(&roster(&h), &h, true).unwrap().covered,
            [None, None]
        );
        let mut bad = h;
        bad[0].observed_right = f64::NAN;
        assert!(c.score_held(&roster(&bad), &bad, false).is_err());
    }

    #[test]
    fn strict_presplit_integer_ranks_are_exact_without_129_or_more_bits() {
        assert_eq!(allocated_rank(39, [4, 5], [1, 4]), 38);
        assert_eq!(allocated_rank(39, [4, 5], [3, 4]), 34);
        assert_eq!(allocated_rank(18, [9, 10], [1, 2]), 19);
        let d = u64::MAX;
        // 1-alpha*w is slightly > 1/2: at g+1=4096 the exact rank is
        // 2049; every relevant multiplication would round away the gap in f64.
        assert_eq!(allocated_rank(4095, [1, d], [(d - 1) / 2, d]), 2049);
        // With the share slightly above 1/2, its interaction with tiny
        // positive coverage keeps the required rank just ABOVE 2048.
        assert_eq!(allocated_rank(4095, [1, d], [(d / 2) + 1, d]), 2049);
        // Two separately maximal denominators and a nearly unit budget.
        assert_eq!(allocated_rank(4095, [1, d], [d - 1, d]), 1);
        assert_eq!(allocated_rank(4095, [d - 1, d], [d - 1, d]), 4096);
        for g in 1..24 {
            for d in 2u64..8 {
                for p in 1..d {
                    for b in 2u64..7 {
                        for a in 1..b {
                            let den = (d * b) as usize;
                            let un = (d * b - (d - p) * a) as usize;
                            assert_eq!(
                                allocated_rank(g, [p, d], [a, b]),
                                ((g + 1) * un + den - 1) / den
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn complete_disjoint_held_owner_roster_required_and_invalid_splits_rejected() {
        let rows = basic(19);
        let c = fit(&spec(), &rows, &["test", "other"], [1, 2]);
        for s in [[0, 2], [2, 2], [3, 1], [1, 0]] {
            assert!(compare_owner_calibrations(
                &spec(),
                &[],
                &roster(&rows),
                &["t".into()],
                &rows,
                s
            )
            .is_err());
        }
        for wrong in ["cal-0", "design", " test", "rogue"] {
            let h = [row(wrong, "a", 0., 0.), row("other", "a", 0., 0.)];
            assert!(c.score_held(&roster(&h), &h, true).is_err());
        }
        let mut h = vec![row("test", "a", 0., 0.)];
        assert!(c.score_held(&roster(&h), &h, true).is_err());
        h.push(h[0].clone());
        assert!(c.score_held(&roster(&h), &h, true).is_err());
        let mut bad = rows.clone();
        bad[1].owner = bad[0].owner.clone();
        assert!(compare_owner_calibrations(
            &spec(),
            &[],
            &roster(&rows),
            &["t".into()],
            &bad,
            [1, 2]
        )
        .is_err());
        assert!(compare_owner_calibrations(
            &spec(),
            &[],
            &roster(&rows),
            &["cal-0".into()],
            &rows,
            [1, 2]
        )
        .is_err());
    }

    #[test]
    fn scales_nonzero_baselines_rank_only_normalized_deficits_and_round_outward() {
        let mut s = spec();
        s.rate_scale = 3.;
        s.endpoint_scale = 4.;
        let mut rows = basic(19);
        for x in &mut rows {
            x.base_rate = 4.;
            x.required_rate = 5.;
            x.right_band = [3., 3.];
            x.observed_right = 2.;
        }
        let c = fit(&s, &rows, &["h"], [1, 2]);
        assert_eq!(c.joint_cutoff_cf.unwrap(), vec!["0", "11"]);
        assert_eq!(
            c.bonferroni_cutoffs_cf.as_ref().unwrap(),
            &[vec!["0", "11"], vec!["0", "100"]]
        );
        let r = c.bonf.as_ref().unwrap();
        assert_eq!(r[0], Rat::from_i64(1));
        assert_eq!(r[1], Rat::from_i64(1));
    }

    #[test]
    fn underflow_overflow_exact_held_events_are_not_display_or_issuance_claims() {
        let tiny = f64::from_bits(1);
        let mut rows = basic(19);
        for x in &mut rows {
            x.required_rate = tiny;
            x.right_band = [f64::MAX; 2];
            x.observed_right = -f64::MAX;
        }
        let c = fit(&spec(), &rows, &["test"], [1, 2]);
        assert!(c.limits(ComparisonArm::Bonferroni, 0., [0.; 2]).is_err());
        let h = [row("test", "a", tiny, 0.)];
        assert_eq!(
            c.score_held(&roster(&h), &h, true).unwrap().cells,
            Some([1, 0, 0, 0])
        );
        for x in &mut rows {
            x.right_band = [0.; 2];
            x.observed_right = tiny;
        }
        let c = fit(&spec(), &rows, &["test"], [1, 2]);
        let up = f64::from_bits(1.0f64.to_bits() + 1);
        assert_eq!(
            c.limits(ComparisonArm::Bonferroni, 1., [-1., 1.]).unwrap(),
            JointForecastLimits {
                rate_upper: up,
                right_band: [-up, up]
            }
        );
    }
}
