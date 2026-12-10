//! A signed difference-in-differences for two attained reads under each of two
//! histories. All statements concern one declared terminal readout and an
//! externally qualified *additive* fixture model, not intrinsic state or cause.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};
use std::cmp::Ordering;

type Band = [Rat; 2];
pub type ExactBand = [Exact; 2];

#[derive(Clone, Copy)]
pub struct HistoryClock {
    pub trigger_at_s: Option<f64>,
    /// Each array is early, late. These are attained, not requested, times.
    pub acquired_at_s: [Option<f64>; 2],
    pub available_at_s: [Option<f64>; 2],
}

/// Issuing after receipt is strict, because the archive carries no cutoff-tie
/// ordering. Receipt can equal acquisition for synchronously recorded reads.
/// Never subtract two binary64 clock values in floating-point arithmetic.
pub fn history_clock_hold(
    histories: &[HistoryClock; 2],
    cutoff_at_s: f64,
) -> Result<Option<&'static str>, &'static str> {
    if !cutoff_at_s.is_finite() {
        return Err("Expected finite cutoff");
    }
    let mut phases = Vec::with_capacity(2);
    let mut occupied = Vec::with_capacity(2);
    for h in histories {
        if h.trigger_at_s
            .into_iter()
            .chain(h.acquired_at_s.iter().flatten().copied())
            .chain(h.available_at_s.iter().flatten().copied())
            .any(|x| !x.is_finite())
        {
            return Err("Expected finite attained-clock metadata");
        }
        let (origin, [e, l], [re, rl]) = match (h.trigger_at_s, h.acquired_at_s, h.available_at_s) {
            (Some(s), [Some(e), Some(l)], [Some(re), Some(rl)]) => (s, [e, l], [re, rl]),
            _ => return Ok(Some("hold_missing_attained_clock")),
        };
        if e < origin || l <= e || re < e || rl < l {
            return Ok(Some("hold_impossible_attained_clock"));
        }
        if re >= cutoff_at_s || rl >= cutoff_at_s {
            return Ok(Some("hold_report_not_received_before_cutoff"));
        }
        phases.push([e, l].map(|x| Rat::from_f64(x).sub(&Rat::from_f64(origin))));
        occupied.push([origin, l]);
    }
    if phases[0] != phases[1] {
        return Ok(Some("hold_unmatched_attained_delays"));
    }
    // Two distinct preparations cannot occupy the same physical device at
    // the same wall-clock instant. Different labels alone cannot fix an alias;
    // touching at a clock tie gives no certified turnover order.
    if occupied[0][1] >= occupied[1][0] && occupied[1][1] >= occupied[0][0] {
        return Ok(Some("hold_overlapping_single_device_histories"));
    }
    Ok(None)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryContrast {
    pub status: &'static str,
    pub decision: Option<&'static str>,
    pub observed_contrast_cf: Option<ExactBand>,
    pub effective_fixture_contrast_cf: Option<ExactBand>,
    pub adjusted_contrast_cf: Option<ExactBand>,
    pub unlinked_fixture_contrast_cf: Option<ExactBand>,
    pub unlinked_adjusted_contrast_cf: Option<ExactBand>,
    pub strict_gain: Option<bool>,
}

impl HistoryContrast {
    pub fn hold(reason: &'static str) -> Self {
        Self {
            status: reason,
            decision: None,
            observed_contrast_cf: None,
            effective_fixture_contrast_cf: None,
            adjusted_contrast_cf: None,
            unlinked_fixture_contrast_cf: None,
            unlinked_adjusted_contrast_cf: None,
            strict_gain: None,
        }
    }
}
fn checked(b: [f64; 2]) -> Result<Band, &'static str> {
    if !b.iter().all(|x| x.is_finite()) || b[0] > b[1] {
        return Err("Expected finite, ordered closed hard endpoints");
    }
    Ok(b.map(Rat::from_f64))
}
fn difference(x: &Band, y: &Band) -> Band {
    [x[0].sub(&y[1]), x[1].sub(&y[0])]
}
fn encode(x: &Band) -> ExactBand {
    [cf(&x[0]), cf(&x[1])]
}

/// Conditional algebra only: caller certifies timing, measurement/preparation
/// matching and additive fixture validity. For Y=X+F, C_X=C_Y-C_F. The linked
/// input bounds C_F=(F2L-F2E)-(F1L-F1E), NOT the difference at either time.
/// If both history change marginals are also known, their unconstrained
/// difference is a same-observation control; intersect it with the linked box.
/// These are hard outer enclosures even if hidden dependencies further restrict
/// readings/errors. They are endpoint-sharp only in the declared relaxed boxes.
pub fn bound_qualified_history_fixture_contrast(
    readings: [[[f64; 2]; 2]; 2],
    differential_fixture_change: [f64; 2],
    unlinked_history_changes: Option<[[f64; 2]; 2]>,
) -> Result<HistoryContrast, &'static str> {
    let h1 = difference(&checked(readings[0][1])?, &checked(readings[0][0])?);
    let h2 = difference(&checked(readings[1][1])?, &checked(readings[1][0])?);
    let observed = difference(&h2, &h1);
    let mut fixture = checked(differential_fixture_change)?;
    let mut unlinked = None;
    if let Some([g1, g2]) = unlinked_history_changes {
        let outer = difference(&checked(g2)?, &checked(g1)?);
        fixture = [
            fixture[0].clone().max(outer[0].clone()),
            fixture[1].clone().min(outer[1].clone()),
        ];
        if fixture[0] > fixture[1] {
            return Ok(HistoryContrast::hold(
                "hold_incompatible_fixture_calibrations",
            ));
        }
        unlinked = Some(outer);
    }
    let adjusted = difference(&observed, &fixture);
    let decision = if adjusted[0].sign() == Ordering::Greater {
        "positive"
    } else if adjusted[1].sign() == Ordering::Less {
        "negative"
    } else {
        "zero_not_excluded"
    };
    let control = unlinked.as_ref().map(|c| difference(&observed, c));
    Ok(HistoryContrast {
        status: "issued",
        decision: Some(decision),
        observed_contrast_cf: Some(encode(&observed)),
        effective_fixture_contrast_cf: Some(encode(&fixture)),
        adjusted_contrast_cf: Some(encode(&adjusted)),
        unlinked_fixture_contrast_cf: unlinked.as_ref().map(encode),
        unlinked_adjusted_contrast_cf: control.as_ref().map(encode),
        strict_gain: control
            .as_ref()
            .map(|outer| adjusted[0] > outer[0] || adjusted[1] < outer[1]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pair(a: i64, b: i64) -> ExactBand {
        encode(&[Rat::from_i64(a), Rat::from_i64(b)])
    }
    #[test]
    fn shared_waveform_cancels_but_fixture_mismatch_can_explain_all() {
        // Same 100-to-501 arbitrary fixture, unrelated history baselines.
        let observed = [[[103., 103.], [504., 504.]], [[92., 92.], [494., 494.]]];
        let z = bound_qualified_history_fixture_contrast(
            observed,
            [0., 0.],
            Some([[399., 403.], [399., 403.]]),
        )
        .unwrap();
        assert_eq!(z.observed_contrast_cf, Some(pair(1, 1)));
        assert_eq!(z.adjusted_contrast_cf, Some(pair(1, 1)));
        assert_eq!(z.unlinked_adjusted_contrast_cf, Some(pair(-3, 5)));
        assert_eq!(z.strict_gain, Some(true));
        let w = bound_qualified_history_fixture_contrast(observed, [1., 1.], None).unwrap();
        assert_eq!(w.decision, Some("zero_not_excluded"));
        assert_eq!(w.adjusted_contrast_cf, Some(pair(0, 0)));
        assert_eq!(w.strict_gain, None);
    }
    #[test]
    fn signed_band_matches_all_cartesian_corners_without_independence() {
        let boxes = [[-3, 1], [-2, 4], [2, 7], [-8, -1], [-2, 4]];
        let mut contrasts = Vec::new();
        for mask in 0..32 {
            let v: Vec<_> = boxes
                .iter()
                .enumerate()
                .map(|(i, b)| b[(mask >> i) & 1])
                .collect();
            contrasts.push((v[3] - v[2]) - (v[1] - v[0]) - v[4]);
        }
        let b = boxes.map(|p| p.map(|v| v as f64));
        let r = bound_qualified_history_fixture_contrast([[b[0], b[1]], [b[2], b[3]]], b[4], None)
            .unwrap();
        assert_eq!(
            r.adjusted_contrast_cf,
            Some(pair(
                *contrasts.iter().min().unwrap(),
                *contrasts.iter().max().unwrap()
            ))
        );
    }
    #[test]
    fn two_hard_certificates_must_intersect_without_midpoint_or_strict_sign() {
        let b = [[[0., 0.]; 2]; 2];
        let c = Some([[1., 2.], [3., 4.]]); // outer [1,3]
        for (g, w, status, decision) in [
            ([3., 9.], Some(pair(-3, -3)), "issued", Some("negative")),
            ([-9., 9.], Some(pair(-3, -1)), "issued", Some("negative")),
            (
                [-9., 0.],
                None,
                "hold_incompatible_fixture_calibrations",
                None,
            ),
        ] {
            let r = bound_qualified_history_fixture_contrast(b, g, c).unwrap();
            assert_eq!(
                (r.status, r.adjusted_contrast_cf, r.decision),
                (status, w, decision)
            );
        }
        let tie = bound_qualified_history_fixture_contrast(b, [-1., 0.], None).unwrap();
        assert_eq!(tie.decision, Some("zero_not_excluded"));
    }
    #[test]
    fn exact_clocks_reject_float_aliased_phases_and_never_overflow() {
        let mut h = HistoryClock {
            trigger_at_s: Some(-1e20),
            acquired_at_s: [Some(1.), Some(2.)],
            available_at_s: [Some(1.), Some(2.)],
        };
        let other = h;
        h.acquired_at_s[0] = Some(0.);
        assert_eq!(1.0_f64 + 1e20, 1e20);
        assert_eq!(
            history_clock_hold(&[h, other], 3.),
            Ok(Some("hold_unmatched_attained_delays"))
        );
        let m = f64::MAX;
        let b = [[[-m, -m], [m, m]], [[m, m], [-m, -m]]];
        let z = bound_qualified_history_fixture_contrast(b, [0., 0.], None).unwrap();
        assert_eq!(z.decision, Some("negative"));
    }
}
