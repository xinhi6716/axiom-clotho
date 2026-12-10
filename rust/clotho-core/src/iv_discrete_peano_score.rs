//! Independently compare a delayed closed hard band with the *attainable*
//! support of one frozen, positive finite-aperture prediction. No update,
//! clipping, refit or statistical hit is performed.
use crate::{
    iv_curvature_aperture::AcquisitionWindow,
    iv_discrete_peano::{atoms, DiscreteForecast},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::cmp::Ordering::{self, Equal, Greater, Less};

/// Attestations are supplied by the acquisition system, not inferred from
/// the matching checks, a SHA digest, a command timestamp or the model.
#[derive(Clone, Debug)]
pub struct DelayedClock {
    pub same_trace_qualified: bool,
    pub clock_qualified: bool,
    pub hard_band_qualified: bool,
    pub received_at_s: Option<f64>,
    pub score_at_s: f64,
    /// True only when an equal-clock order is independently established for
    /// this delayed packet AND the original clock permits ordered ties.
    pub ordered_ties: bool,
}

impl DelayedClock {
    /// A reading of the right centroid at the wrong operator is not the held
    /// quantity. Check the entire normalized atomic measure and its *last*
    /// time. A common multiplicative rescaling of positive masses is harmless.
    pub fn hold(
        &self,
        issue_at_s: f64,
        registered: &AcquisitionWindow,
        actual: Option<&AcquisitionWindow>,
    ) -> Result<Option<&'static str>, String> {
        if !issue_at_s.is_finite()
            || !self.score_at_s.is_finite()
            || self.received_at_s.is_some_and(|r| !r.is_finite())
        {
            return Err("target chronology must be finite".into());
        }
        if !self.clock_qualified {
            return Ok(Some("unqualified_delayed_clock"));
        }
        if !self.same_trace_qualified {
            return Ok(Some("unqualified_trace_identity"));
        }
        if !self.hard_band_qualified {
            return Ok(Some("unqualified_hard_band"));
        }
        let Some(actual) = actual else { return Ok(Some("missing_target_operator")); };
        let [start, end] = match_registered_window(registered, actual)?;
        if issue_at_s >= start {
            return Ok(Some("target_window_not_strictly_future"));
        }
        let Some(received) = self.received_at_s else { return Ok(Some("missing_target_receipt")); };
        let by = |a, b| a < b || self.ordered_ties && a == b;
        if !by(end, received) {
            return Ok(Some("target_window_not_complete_at_receipt"));
        }
        if !by(received, self.score_at_s) {
            return Ok(Some("target_not_available_at_score"));
        }
        Ok(None)
    }
}

/// Validate both atom operators before testing their normalized identities.
pub(crate) fn match_registered_window(
    registered: &AcquisitionWindow,
    actual: &AcquisitionWindow,
) -> Result<[f64; 2], String> {
    let bounds = registered.support_s()?;
    actual.support_s()?;
    let Some(r) = atoms(registered) else { return Err("registered target must be a finite positive atom operator".into()); };
    let Some(a) = atoms(actual) else { return Err("held target must be a finite positive atom operator".into()); };
    if r != a {
        return Err("held target is not the registered normalized atom operator".into());
    }
    Ok(bounds)
}

/// Encodings are the issuer's signed canonical simple continued fractions.
/// Compare as rationals in their native representation instead of decoding
/// through binary64 or imposing the exponent range of a floating-point type.
fn valid(x: &Exact) -> bool {
    let v = &x.1;
    !v.is_empty()
        && !(x.0 && v.len() == 1 && v[0] == "0")
        && v.iter().enumerate().all(|(i, t)| {
            !t.is_empty()
                && !(t.len() > 1 && t.as_bytes()[0] == b'0')
                && t.bytes().all(|b| b == b'0' || b == b'1')
                && (i == 0 || t != "0")
                && !(i > 0 && i + 1 == v.len() && t == "1")
        })
}

fn magnitude_cmp(a: &[String], b: &[String]) -> Ordering {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let d = x.len().cmp(&y.len()).then_with(|| x.cmp(y));
        if d != Equal {
            // Reciprocation reverses order at each level.
            return if i % 2 == 0 { d } else { d.reverse() };
        }
    }
    let len = a.len().min(b.len());
    let d = a.len().cmp(&b.len());
    // Ending at a common last coefficient vs adding a positive tail:
    // a one-term prefix is smaller, a two-term prefix is larger, etc.
    if len % 2 == 1 {
        d
    } else {
        d.reverse()
    }
}
fn cmp(a: &Exact, b: &Exact) -> Ordering {
    match (a.0, b.0) {
        (true, false) => Less,
        (false, true) => Greater,
        (false, false) => magnitude_cmp(&a.1, &b.1),
        (true, true) => magnitude_cmp(&a.1, &b.1).reverse(),
    }
}

/// Hard bounds refer directly to the latent mean at the registered operator;
/// raw noisy reports require an independently justified error band first.
pub enum HardBand {
    /// The endpoints mean the exact finite IEEE-754 binary64 values.
    Binary64([f64; 2]),
    /// Signed canonical simple CF, e.g. +1/3 = (false, ["0","11"]).
    Exact([Exact; 2]),
}

#[derive(Debug, PartialEq, Eq)]
pub struct BandScore {
    pub relation: &'static str,
    pub observed_band_cf: [Exact; 2],
}

/// Conditional numerical comparison only. Live integrations must call the
/// identity/time gate first; the CLI binds both source files before using it.
/// The whole closed observation is returned unchanged, including values
/// outside the forecast. A band partly inside is not a verified covered hit.
pub fn score_released_band(
    forecast: &DiscreteForecast,
    observed: HardBand,
) -> Result<BandScore, &'static str> {
    if forecast.status != "issued" {
        return Err("no issued forecast to score");
    }
    let support = forecast
        .support_cf
        .as_ref()
        .ok_or("absent issued support")?;
    let flags = forecast
        .endpoints_included
        .ok_or("absent attainment flags")?;
    let obs = match observed {
        HardBand::Binary64(y) => {
            if y.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite hard-band endpoint");
            }
            y.map(|v| cf(&Rat::from_f64(v)))
        }
        HardBand::Exact(y) => y,
    };
    let relation = classify_closed_hard_band(support, flags, &obs)?;
    Ok(BandScore {
        relation,
        observed_band_cf: obs,
    })
}

/// Compare a closed observed band against forecast support with real endpoint
/// topology, including the case where the only contact is an excluded limit.
pub(crate) fn classify_closed_hard_band(
    [l, h]: &[Exact; 2],
    [lc, hc]: [bool; 2],
    [a, b]: &[Exact; 2],
) -> Result<&'static str, &'static str> {
    if !valid(l) || !valid(h) || cmp(l, h) == Greater || (l == h && !(lc && hc)) {
        return Err("invalid, empty, or reversed issued support");
    }
    if !valid(a) || !valid(b) || cmp(a, b) == Greater {
        return Err("invalid or reversed closed observation band");
    }
    let (bl, ah, al, bh) = (cmp(b, l), cmp(a, h), cmp(a, l), cmp(b, h));
    Ok(if bl == Less || (bl == Equal && !lc) {
        "below_support"
    } else if ah == Greater || (ah == Equal && !hc) {
        "above_support"
    } else if (al == Greater || (al == Equal && lc)) && (bh == Less || (bh == Equal && hc)) {
        "inside_support"
    } else {
        "overlaps_support"
    })
}

/// A held or unscorable packet has no observation value in its result.
#[derive(Debug, PartialEq, Eq)]
pub enum DelayedScore {
    Hold(&'static str),
    Scored(BandScore),
}

/// Complete native post-observation gate. The caller supplies the immutable
/// forecast and registered operator, then provides a lazy decoder which is
/// not invoked for a HOLD, an operator mismatch, or a timing violation.
/// This function cannot establish archival timestamps or sample identity.
pub fn score_delayed_peano(
    forecast: &DiscreteForecast,
    issue_at_s: f64,
    registered: &AcquisitionWindow,
    actual: Option<&AcquisitionWindow>,
    clock: &DelayedClock,
    read: impl FnOnce() -> Result<Option<HardBand>, String>,
) -> Result<DelayedScore, String> {
    if forecast.status != "issued" {
        return Ok(DelayedScore::Hold("source_was_not_issued"));
    }
    if let Some(reason) = clock.hold(issue_at_s, registered, actual)? {
        return Ok(DelayedScore::Hold(reason));
    }
    let Some(y) = read()? else { return Ok(DelayedScore::Hold("missing_hard_band")); };
    Ok(DelayedScore::Scored(score_released_band(forecast, y)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ratio(a: i64, b: i64) -> Rat {
        Rat::from_i64(a).div(&Rat::from_i64(b))
    }
    fn exact(a: i64, b: i64) -> Exact {
        cf(&ratio(a, b))
    }
    fn fc(l: Exact, h: Exact, inc: [bool; 2]) -> DiscreteForecast {
        DiscreteForecast {
            status: "issued",
            support_cf: Some([l, h]),
            endpoints_included: Some(inc),
            centroids_cf: None,
            kernel_area_cf: None,
        }
    }

    #[test]
    fn native_fraction_order_matches_rational_oracle_in_both_directions() {
        let mut rows = Vec::new();
        for n in -13..=13 {
            for d in 1..=9 {
                let r = ratio(n, d);
                let e = cf(&r);
                assert!(valid(&e));
                rows.push((r, e));
            }
        }
        for (r, e) in &rows {
            for (s, f) in &rows {
                assert_eq!(cmp(e, f), r.cmp(s)); // 59,049 comparisons
            }
        }
        // Adjacent terms differ past any binary64 mantissa or exponent.
        let lower = (false, vec!["0".into(), "1".repeat(1400)]);
        let higher = (false, vec!["0".into(), format!("{}0", "1".repeat(1398))]);
        assert_eq!(cmp(&lower, &higher), Less);
    }

    #[test]
    fn open_nondyadic_endpoints_are_not_rounded_and_raw_observations_survive() {
        let f = fc(exact(-1, 3), exact(1, 3), [false; 2]);
        let rel = |a: Exact, b: Exact| score_released_band(&f, HardBand::Exact([a, b])).unwrap();
        let pos = exact(1, 3);
        let neg = exact(-1, 3);
        assert_eq!(rel(pos.clone(), pos.clone()).relation, "above_support");
        assert_eq!(rel(neg.clone(), neg.clone()).relation, "below_support");
        let x = rel(neg.clone(), pos.clone());
        assert_eq!(x.relation, "overlaps_support");
        assert_eq!(x.observed_band_cf, [neg, pos]);
        let x = rel(exact(-100, 1), exact(100, 1));
        assert_eq!(x.observed_band_cf, [exact(-100, 1), exact(100, 1)]);
        let below = 1.0_f64 / 3.0;
        let above = f64::from_bits(below.to_bits() + 1);
        let d = |z| {
            score_released_band(&f, HardBand::Binary64(z))
                .unwrap()
                .relation
        };
        assert_eq!(d([below; 2]), "inside_support");
        assert_eq!(d([above; 2]), "above_support");
        assert_eq!(d([below, above]), "overlaps_support");
    }

    #[test]
    fn all_four_endpoint_configurations_and_point_forecasts() {
        for lc in [false, true] {
            for hc in [false, true] {
                let f = fc(exact(-2, 1), exact(3, 1), [lc, hc]);
                let k = |a, b| {
                    score_released_band(&f, HardBand::Binary64([a, b]))
                        .unwrap()
                        .relation
                };
                assert_eq!(
                    k(-2., -2.),
                    if lc {
                        "inside_support"
                    } else {
                        "below_support"
                    }
                );
                assert_eq!(
                    k(3., 3.),
                    if hc {
                        "inside_support"
                    } else {
                        "above_support"
                    }
                );
                assert_eq!(
                    k(-3., -2.),
                    if lc {
                        "overlaps_support"
                    } else {
                        "below_support"
                    }
                );
                assert_eq!(
                    k(3., 4.),
                    if hc {
                        "overlaps_support"
                    } else {
                        "above_support"
                    }
                );
                assert_eq!(
                    k(-2., 3.),
                    if lc && hc {
                        "inside_support"
                    } else {
                        "overlaps_support"
                    }
                );
            }
        }
        let f = fc(exact(1, 3), exact(1, 3), [true; 2]);
        let k = |a, b| {
            score_released_band(&f, HardBand::Exact([a, b]))
                .unwrap()
                .relation
        };
        assert_eq!(k(exact(1, 3), exact(1, 3)), "inside_support");
        assert_eq!(k(exact(-2, 1), exact(1, 3)), "overlaps_support");
        let empty = fc(exact(1, 3), exact(1, 3), [true, false]);
        assert!(score_released_band(&empty, HardBand::Binary64([0.; 2])).is_err());
    }

    #[test]
    fn malformed_observed_bands_and_impossible_issues_do_not_score() {
        let f = fc(exact(0, 1), exact(1, 1), [true; 2]);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(score_released_band(&f, HardBand::Binary64([bad; 2])).is_err());
        }
        assert!(score_released_band(&f, HardBand::Binary64([3., -2.])).is_err());
        for (neg, terms) in [
            (false, vec![]),
            (false, vec![""]),
            (false, vec!["2"]),
            (false, vec!["01"]),
            (false, vec!["0", "0"]),
            (false, vec!["1", "1"]),
            (true, vec!["0"]),
        ] {
            let q = (neg, terms.into_iter().map(String::from).collect());
            assert!(score_released_band(&f, HardBand::Exact([q.clone(), q])).is_err());
        }
        let f = fc(exact(4, 1), exact(-3, 1), [true; 2]);
        assert!(score_released_band(&f, HardBand::Binary64([2.; 2])).is_err());
        let mut f = fc(exact(0, 1), exact(1, 1), [true; 2]);
        f.status = "not_issued";
        assert!(score_released_band(&f, HardBand::Binary64([0.; 2])).is_err());
    }

    fn d(samples: &[(f64, f64)]) -> AcquisitionWindow {
        AcquisitionWindow::Discrete {
            samples: samples.to_vec(),
        }
    }
    #[test]
    fn complete_native_score_never_reads_a_held_or_wrong_target() {
        let mut f = fc(exact(0, 1), exact(1, 1), [true; 2]);
        let p = AcquisitionWindow::Point(3.);
        let c = DelayedClock {
            same_trace_qualified: true,
            clock_qualified: true,
            hard_band_qualified: true,
            received_at_s: Some(4.),
            score_at_s: 5.,
            ordered_ties: false,
        };
        let none =
            || -> Result<Option<HardBand>, String> { panic!("unreleased observation decoded") };
        assert_eq!(
            score_delayed_peano(&f, 3., &p, Some(&p), &c, none).unwrap(),
            DelayedScore::Hold("target_window_not_strictly_future")
        );
        assert!(
            score_delayed_peano(&f, 2., &p, Some(&AcquisitionWindow::Point(3.5)), &c, none)
                .is_err()
        );
        assert_eq!(
            score_delayed_peano(&f, 2., &p, Some(&p), &c, || Ok(None)).unwrap(),
            DelayedScore::Hold("missing_hard_band")
        );
        assert!(matches!(
            score_delayed_peano(&f, 2., &p, Some(&p), &c, || Ok(Some(HardBand::Binary64(
                [0.; 2]
            ))))
            .unwrap(),
            DelayedScore::Scored(_)
        ));
        f.status = "missing_readings";
        assert_eq!(
            score_delayed_peano(&f, 2., &p, Some(&p), &c, none).unwrap(),
            DelayedScore::Hold("source_was_not_issued")
        );
    }

    #[test]
    fn identity_uses_full_normalized_measure_and_last_atom_not_just_centroid_or_moments() {
        let a = d(&[(2., 1.), (4., 1.)]);
        let alias = d(&[(2., 7.), (4., 7.)]);
        let b = d(&[(2.5, 4.), (5., 1.)]);
        assert_eq!(a.moments(), b.moments());
        let mut clk = DelayedClock {
            same_trace_qualified: true,
            clock_qualified: true,
            hard_band_qualified: true,
            received_at_s: Some(4.125),
            score_at_s: 5.,
            ordered_ties: false,
        };
        assert_eq!(clk.hold(1.25, &a, Some(&alias)).unwrap(), None);
        assert!(clk.hold(1.25, &a, Some(&b)).is_err());
        assert_eq!(
            clk.hold(2., &a, Some(&alias)).unwrap(),
            Some("target_window_not_strictly_future")
        );
        clk.received_at_s = Some(3.5);
        assert_eq!(
            clk.hold(1.25, &a, Some(&a)).unwrap(),
            Some("target_window_not_complete_at_receipt")
        );
        clk.received_at_s = Some(5.125);
        assert_eq!(
            clk.hold(1.25, &a, Some(&a)).unwrap(),
            Some("target_not_available_at_score")
        );
        clk.received_at_s = Some(4.);
        clk.score_at_s = 4.;
        assert!(clk.hold(1.25, &a, Some(&a)).unwrap().is_some());
        clk.ordered_ties = true;
        assert_eq!(clk.hold(1.25, &a, Some(&a)).unwrap(), None);
        assert!(clk.hold(1., &a, Some(&d(&[(2., 0.)]))).is_err());
        assert!(clk
            .hold(
                1.,
                &a,
                Some(&AcquisitionWindow::Boxcar {
                    start_s: 2.,
                    end_s: 4.
                })
            )
            .is_err());
    }
}
