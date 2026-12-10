//! Delayed hard-set comparison of the signed difference of two registered
//! acquired means. A narrower contrast can falsify paths independently
//! feasible at the two marginals. It is not the full joint-segment model.
use crate::{
    iv_curvature_aperture::AcquisitionWindow,
    iv_discrete_peano_contrast::DiscreteContrast,
    iv_discrete_peano_score::{classify_closed_hard_band, match_registered_window, HardBand},
    iv_forest_rational::Rat,
    iv_joint_forecast_calibration::decode_cf,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

#[derive(Clone, Debug)]
pub struct ContrastClock {
    pub same_trace_qualified: bool,
    pub clock_qualified: bool,
    /// The later checking deadline, not the timestamp of either acquisition.
    pub score_at_s: f64,
    /// Per registered slot, not in the order that messages arrived.
    pub received_at_s: [Option<f64>; 2],
    /// True for equal clock values only if order is externally known on
    /// both the original registration and the delayed observation.
    pub ordered_ties: bool,
}

impl ContrastClock {
    fn by(&self, at: f64, by: f64) -> bool {
        at < by || self.ordered_ties && at == by
    }

    pub fn pair_hold(
        &self,
        issue_at_s: f64,
        registered: &[AcquisitionWindow; 2],
        actual: &[Option<AcquisitionWindow>; 2],
    ) -> Result<Option<&'static str>, String> {
        if !issue_at_s.is_finite()
            || !self.score_at_s.is_finite()
            || self.received_at_s.iter().flatten().any(|s| !s.is_finite())
        {
            return Err("issued and delayed clocks must be finite".into());
        }
        if !self.clock_qualified {
            return Ok(Some("unqualified_delayed_clock"));
        }
        if !self.same_trace_qualified {
            return Ok(Some("unqualified_common_trace"));
        }
        // Both operator identities are checked before either receipt is used.
        let mut bounds = [[0.; 2]; 2];
        let mut missing_operator = false;
        for j in 0..2 {
            if let Some(a) = actual[j].as_ref() {
                bounds[j] = match_registered_window(&registered[j], a)?;
            } else {
                missing_operator = true;
            }
        }
        if missing_operator {
            return Ok(Some("missing_one_or_both_target_operators"));
        }
        if bounds.iter().any(|b| issue_at_s >= b[0]) {
            return Ok(Some("target_windows_not_strictly_future"));
        }
        let [Some(early), Some(late)] = self.received_at_s else {
            return Ok(Some("missing_one_or_both_target_receipts"));
        };
        if !self.by(bounds[0][1], early) || !self.by(bounds[1][1], late) {
            return Ok(Some("target_window_not_complete_at_receipt"));
        }
        if !self.by(early, self.score_at_s) || !self.by(late, self.score_at_s) {
            return Ok(Some("target_not_available_at_score"));
        }
        Ok(None)
    }
}

/// A signed error of difference is (late report−late latent) minus
/// (early report−early latent). Correlation is never inferred from the two
/// reports, instrument labels, or shared use of the same trace.
#[derive(Clone, Copy, Debug)]
pub enum ErrorModel {
    LatentHardPair,
    ReportedPairWithJointError {
        independent_difference_bound_qualified: bool,
        error_available_at_s: Option<f64>,
    },
}

#[derive(Debug)]
pub struct ContrastScore {
    /// Joint common-trace contrast support vs the derived observed band.
    pub relation: &'static str,
    /// Same observed band vs independent subtraction of model marginals.
    pub independent_relation: &'static str,
    pub incremental_contradiction: bool,
    pub evidence_kind: &'static str,
    pub submitted_pair_cf: [[Exact; 2]; 2],
    pub reported_difference_cf: Option<[Exact; 2]>,
    pub error_difference_cf: Option<[Exact; 2]>,
    /// Complete closed band, including any excursions outside the forecast.
    /// Interval arithmetic does not presume independence; the band can be
    /// conservative if the underlying pair is correlated.
    pub observed_difference_cf: [Exact; 2],
}

#[derive(Debug)]
pub enum ContrastVerdict {
    Hold(&'static str),
    Scored(Box<ContrastScore>),
}

pub struct BandPacket {
    pub bands: Option<[HardBand; 2]>,
    pub error_difference: Option<HardBand>,
}

fn decode(x: &Exact) -> Result<Rat, &'static str> {
    let r = decode_cf(&x.1)?;
    let zero = Rat::from_i64(0);
    if x.0 && r == zero {
        return Err("negative zero not allowed in exact hard bands");
    }
    Ok(if x.0 { zero.sub(&r) } else { r })
}

fn as_rats(a: HardBand) -> Result<[Rat; 2], &'static str> {
    let xs = match a {
        HardBand::Binary64(x) => {
            if x.iter().any(|z| !z.is_finite()) {
                return Err("finite hard-band endpoints are required");
            }
            x.map(Rat::from_f64)
        }
        HardBand::Exact(x) => [decode(&x[0])?, decode(&x[1])?],
    };
    if xs[0] > xs[1] {
        return Err("reversed hard-band endpoints");
    }
    Ok(xs)
}

/// Exact outer support for Y-X given guaranteed closed bands for X and Y,
/// regardless of their dependence.
fn difference(later: &[Rat; 2], earlier: &[Rat; 2]) -> [Rat; 2] {
    [later[0].sub(&earlier[1]), later[1].sub(&earlier[0])]
}
fn encode(b: &[Rat; 2]) -> [Exact; 2] {
    [cf(&b[0]), cf(&b[1])]
}
fn disjoint(relation: &str) -> bool {
    matches!(relation, "below_support" | "above_support")
}

/// Score after both acquired operators are checked. The optional declaration
/// verifies the two held intervals as hard at the same time; for raw reports
/// it must additionally qualify an independently bounded error difference.
/// The lazy decoder is not touched on any gate HOLD. The caller verifies
/// issuance replay, packet byte binding, case and unit before calling.
pub fn score_delayed_contrast(
    forecast: &DiscreteContrast,
    issue_at_s: f64,
    registered: &[AcquisitionWindow; 2],
    actual: &[Option<AcquisitionWindow>; 2],
    clock: &ContrastClock,
    declaration: Option<(bool, ErrorModel)>,
    read: impl FnOnce() -> Result<BandPacket, String>,
) -> Result<ContrastVerdict, String> {
    use ContrastVerdict::{Hold, Scored};
    if forecast.status != "issued" {
        return Ok(Hold("source_was_not_issued"));
    }
    if let Some(why) = clock.pair_hold(issue_at_s, registered, actual)? {
        return Ok(Hold(why));
    }
    let Some((qualified, model)) = declaration else { return Ok(Hold("missing_hard_pair_declaration")); };
    if !qualified {
        return Ok(Hold("unqualified_hard_pair"));
    }
    if let ErrorModel::ReportedPairWithJointError {
        independent_difference_bound_qualified,
        error_available_at_s,
    } = model
    {
        if !independent_difference_bound_qualified {
            return Ok(Hold("unqualified_joint_error_difference"));
        }
        let Some(t) = error_available_at_s else { return Ok(Hold("missing_joint_error_availability")); };
        if !t.is_finite() {
            return Err("joint error availability must be finite".into());
        }
        if !clock.by(t, clock.score_at_s) {
            return Ok(Hold("joint_error_not_available_at_score"));
        }
    }

    let packet = read()?;
    let Some([early, late]) = packet.bands else { return Ok(Hold("missing_hard_pair")); };
    let (early, late) = (as_rats(early)?, as_rats(late)?);
    let pair_diff = difference(&late, &early);
    let (evidence_kind, observed, raw_cf, error_cf) = match model {
        ErrorModel::LatentHardPair => {
            if packet.error_difference.is_some() {
                return Err("a latent hard pair cannot be re-corrected by a report error".into());
            }
            ("latent_hard_pair", pair_diff, None, None)
        }
        ErrorModel::ReportedPairWithJointError { .. } => {
            let Some(err) = packet.error_difference else { return Ok(Hold("missing_joint_error_difference")); };
            let err = as_rats(err)?;
            let observed = difference(&pair_diff, &err);
            (
                "reported_pair_with_joint_error",
                observed,
                Some(encode(&pair_diff)),
                Some(encode(&err)),
            )
        }
    };
    let observed_difference_cf = encode(&observed);
    let relation = classify_closed_hard_band(
        forecast
            .support_cf
            .as_ref()
            .ok_or("missing joint contrast support")?,
        forecast
            .endpoints_included
            .ok_or("missing joint contrast attainment")?,
        &observed_difference_cf,
    )?;
    let independent_relation = classify_closed_hard_band(
        forecast
            .independent_difference_cf
            .as_ref()
            .ok_or("missing independent contrast support")?,
        forecast
            .independent_endpoints_included
            .ok_or("missing independent contrast attainment")?,
        &observed_difference_cf,
    )?;
    Ok(Scored(Box::new(ContrastScore {
        relation,
        independent_relation,
        incremental_contradiction: disjoint(relation) && !disjoint(independent_relation),
        evidence_kind,
        submitted_pair_cf: [encode(&early), encode(&late)],
        reported_difference_cf: raw_cf,
        error_difference_cf: error_cf,
        observed_difference_cf,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        iv_curvature_aperture::ApertureClock, iv_discrete_peano_contrast::issue_discrete_contrast,
    };

    fn p(t: f64) -> AcquisitionWindow {
        AcquisitionWindow::Point(t)
    }
    fn d(samples: &[(f64, f64)]) -> AcquisitionWindow {
        AcquisitionWindow::Discrete {
            samples: samples.to_vec(),
        }
    }
    fn q(n: i64, d: i64) -> Exact {
        cf(&Rat::from_i64(n).div(&Rat::from_i64(d)))
    }
    fn coded(a: i64, b: i64) -> [Exact; 2] {
        [q(a, 1), q(b, 1)]
    }
    fn issue(targets: &[AcquisitionWindow; 2]) -> DiscreteContrast {
        let c = ApertureClock {
            issue_at_s: 0.5,
            operators_available_at_s: Some(-2.),
            bounds_available_at_s: Some(-2.),
            received_at_s: [Some(-0.75), Some(0.25)],
            qualified_clock: true,
            ordered_ties: true,
            operators_qualified: true,
            independent_bounds_qualified: true,
        };
        let f = issue_discrete_contrast(
            &c,
            Some(&[p(-1.), p(0.), targets[0].clone(), targets[1].clone()]),
            Some(1.),
            Some([0.; 2]),
            Some([[0.; 2]; 2]),
        )
        .unwrap();
        assert_eq!(f.status, "issued");
        f
    }
    fn clk() -> ContrastClock {
        ContrastClock {
            same_trace_qualified: true,
            clock_qualified: true,
            ordered_ties: false,
            received_at_s: [Some(6.), Some(7.)],
            score_at_s: 8.,
        }
    }
    fn actual(targets: &[AcquisitionWindow; 2]) -> [Option<AcquisitionWindow>; 2] {
        targets.clone().map(Some)
    }
    fn compare(
        f: &DiscreteContrast,
        w: &[AcquisitionWindow; 2],
        model: ErrorModel,
        pair: [HardBand; 2],
        e: Option<HardBand>,
    ) -> Box<ContrastScore> {
        let x = score_delayed_contrast(f, 0.5, w, &actual(w), &clk(), Some((true, model)), || {
            Ok(BandPacket {
                bands: Some(pair),
                error_difference: e,
            })
        })
        .unwrap();
        let ContrastVerdict::Scored(s) = x else { panic!("unexpected hold"); };
        s
    }
    fn pair(a: [f64; 2], b: [f64; 2]) -> [HardBand; 2] {
        [HardBand::Binary64(a), HardBand::Binary64(b)]
    }
    #[test]
    fn same_trace_contrast_refutes_a_pair_accepted_separately() {
        let w = [p(1.), p(2.)];
        let f = issue(&w);
        // Each single value is realizable with its own curvature path.
        assert_eq!(f.support_cf, Some(coded(-2, 2)));
        assert_eq!(f.independent_difference_cf, Some(coded(-4, 4)));
        let s = compare(
            &f,
            &w,
            ErrorModel::LatentHardPair,
            pair([-1.; 2], [2.; 2]),
            None,
        );
        assert_eq!(
            (
                s.relation,
                s.independent_relation,
                s.incremental_contradiction
            ),
            ("above_support", "inside_support", true)
        );
        assert_eq!(s.observed_difference_cf, coded(3, 3));
        assert!(s.reported_difference_cf.is_none());
        let s = compare(
            &f,
            &w,
            ErrorModel::LatentHardPair,
            pair([-4., 5.], [-7., 6.]),
            None,
        );
        assert_eq!(s.observed_difference_cf, coded(-12, 10)); // unchanged outer band
        assert_eq!(s.relation, "overlaps_support");
        assert!(!s.incremental_contradiction);
    }

    #[test]
    fn open_contact_and_exact_nondyadic_payload_are_not_rounded() {
        let w = [d(&[(1., 1.), (5., 1.)]), p(3.5)];
        let f = issue(&w);
        assert_eq!(f.endpoints_included, Some([false; 2]));
        let s = compare(
            &f,
            &w,
            ErrorModel::LatentHardPair,
            [
                HardBand::Exact([q(-1, 3), q(-1, 3)]),
                HardBand::Exact([q(43, 24), q(43, 24)]),
            ],
            None,
        );
        assert_eq!(s.observed_difference_cf, [q(17, 8), q(17, 8)]);
        assert_eq!(s.relation, "above_support");
        assert_eq!(s.independent_relation, "inside_support");
        let s = compare(
            &f,
            &w,
            ErrorModel::LatentHardPair,
            pair([0.; 2], [2., 2.125]),
            None,
        );
        assert_eq!(s.relation, "overlaps_support");
        let s = compare(
            &f,
            &w,
            ErrorModel::LatentHardPair,
            pair([0.; 2], [-2.125, -2.125]),
            None,
        );
        assert_eq!(s.relation, "below_support");
    }

    #[test]
    fn signed_error_difference_is_subtracted_once_only_when_qualified() {
        let w = [p(1.), p(2.)];
        let f = issue(&w);
        let c = clk();
        let reported = |qualified, at| {
            Some((
                true,
                ErrorModel::ReportedPairWithJointError {
                    independent_difference_bound_qualified: qualified,
                    error_available_at_s: at,
                },
            ))
        };
        let never = || panic!("must not decode hidden reports");
        for (m, wanted) in [
            (
                reported(false, Some(3.)),
                "unqualified_joint_error_difference",
            ),
            (reported(true, None), "missing_joint_error_availability"),
            (
                reported(true, Some(9.)),
                "joint_error_not_available_at_score",
            ),
            (
                reported(true, Some(8.)),
                "joint_error_not_available_at_score",
            ),
        ] {
            let x = score_delayed_contrast(&f, 0.5, &w, &actual(&w), &c, m, never).unwrap();
            assert!(matches!(x,ContrastVerdict::Hold(s) if s==wanted));
        }
        let Some((_,m))=reported(true,Some(3.)) else { unreachable!() };
        let s = compare(
            &f,
            &w,
            m,
            pair([10.; 2], [13.; 2]),
            Some(HardBand::Binary64([1.; 2])),
        );
        assert_eq!(s.reported_difference_cf, Some(coded(3, 3)));
        assert_eq!(s.error_difference_cf, Some(coded(1, 1)));
        assert_eq!(s.observed_difference_cf, coded(2, 2));
        assert_eq!(s.relation, "inside_support");
        let s = compare(
            &f,
            &w,
            m,
            pair([10.; 2], [13.; 2]),
            Some(HardBand::Binary64([-1.; 2])),
        );
        assert_eq!(s.observed_difference_cf, coded(4, 4));
        assert_eq!(s.relation, "above_support");
        let x = score_delayed_contrast(
            &f,
            0.5,
            &w,
            &actual(&w),
            &c,
            reported(true, Some(3.)),
            || {
                Ok(BandPacket {
                    bands: Some(pair([10.; 2], [13.; 2])),
                    error_difference: None,
                })
            },
        )
        .unwrap();
        assert!(matches!(
            x,
            ContrastVerdict::Hold("missing_joint_error_difference")
        ));
    }

    #[test]
    fn both_completed_opens_are_required_even_when_out_of_order_delivery_is_valid() {
        let w = [d(&[(1., 1.), (5., 1.)]), p(3.5)];
        let mut c = clk();
        let f = issue(&w);
        c.received_at_s = [Some(5.25), Some(3.75)];
        assert_eq!(c.pair_hold(0.5, &w, &actual(&w)).unwrap(), None);
        let never = || panic!("operator/clock must precede observation");
        for (times, wanted) in [
            ([Some(5.25), None], "missing_one_or_both_target_receipts"),
            ([None, Some(3.75)], "missing_one_or_both_target_receipts"),
            (
                [Some(4.), Some(3.75)],
                "target_window_not_complete_at_receipt",
            ),
            (
                [Some(5.25), Some(3.25)],
                "target_window_not_complete_at_receipt",
            ),
            ([Some(5.25), Some(8.25)], "target_not_available_at_score"),
            ([Some(8.25), Some(3.75)], "target_not_available_at_score"),
        ] {
            c.received_at_s = times;
            let x = score_delayed_contrast(
                &f,
                0.5,
                &w,
                &actual(&w),
                &c,
                Some((true, ErrorModel::LatentHardPair)),
                never,
            )
            .unwrap();
            assert!(matches!(x,ContrastVerdict::Hold(s) if s==wanted));
        }
        c.received_at_s = [Some(5.), Some(8.)];
        assert!(c.pair_hold(0.5, &w, &actual(&w)).unwrap().is_some());
        c.ordered_ties = true;
        assert!(c.pair_hold(0.5, &w, &actual(&w)).unwrap().is_none());
        assert!(c
            .pair_hold(0.5, &w, &[Some(p(3.5)), Some(w[0].clone())])
            .is_err());
        assert!(c.pair_hold(0.5, &w, &[Some(p(3.)), Some(p(3.5))]).is_err());
        assert_eq!(
            c.pair_hold(0.5, &w, &[Some(d(&[(1., 2.), (5., 2.)])), Some(p(3.5))])
                .unwrap(),
            None
        );
    }

    #[test]
    fn exact_pair_and_joint_error_intervals_match_exhaustive_integer_worlds() {
        let w = [p(1.), p(2.)];
        let f = issue(&w);
        let m = ErrorModel::ReportedPairWithJointError {
            independent_difference_bound_qualified: true,
            error_available_at_s: Some(1.),
        };
        let mut bands = Vec::new();
        for lo in -2..=2 {
            for hi in lo..=2 {
                bands.push([lo, hi]);
            }
        }
        for [a, b] in &bands {
            for [c, d] in &bands {
                for [e, g] in &bands {
                    let mut worlds = Vec::new();
                    for x in *a..=*b {
                        for y in *c..=*d {
                            for k in *e..=*g {
                                worlds.push(y - x - k);
                            }
                        }
                    }
                    let s = compare(
                        &f,
                        &w,
                        m,
                        pair([*a as f64, *b as f64], [*c as f64, *d as f64]),
                        Some(HardBand::Binary64([*e as f64, *g as f64])),
                    );
                    let lo = *worlds.iter().min().unwrap();
                    let hi = *worlds.iter().max().unwrap();
                    assert_eq!(s.observed_difference_cf, coded(lo, hi)); // 3,375 boxes
                    let expected = if worlds.iter().all(|z| *z < -2) {
                        "below_support"
                    } else if worlds.iter().all(|z| *z > 2) {
                        "above_support"
                    } else if worlds.iter().all(|z| (-2..=2).contains(z)) {
                        "inside_support"
                    } else {
                        "overlaps_support"
                    };
                    assert_eq!(s.relation, expected);
                }
            }
        }
    }

    #[test]
    fn finite_input_does_not_force_finite_binary64_difference() {
        let w = [p(1.), p(2.)];
        let f = issue(&w);
        let s = compare(
            &f,
            &w,
            ErrorModel::LatentHardPair,
            pair([-f64::MAX; 2], [f64::MAX; 2]),
            None,
        );
        assert_eq!(s.relation, "above_support");
        assert!(s.observed_difference_cf[0].1[0].len() > 1024);
        assert_eq!(s.observed_difference_cf[0], s.observed_difference_cf[1]);
    }
}
