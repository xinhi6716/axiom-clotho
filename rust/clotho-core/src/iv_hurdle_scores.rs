//! Proper scores for a fixed, ordered acquired-endpoint distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HurdleScore {
    pub nll: f64,
    pub rps: f64,
    pub first_brier: f64,
    pub first_smoothed_nll: f64,
    pub tail_joint_smoothed_nll: f64,
    pub raw_zero: bool,
}

/// Class zero is already above threshold at the first acquisition. The final
/// class is no acquired hit. Apply the shared 5% uniform mixture once to the
/// complete PMF for NLL only. The gate and tail terms decompose that same NLL.
pub fn score_hurdle(pmf: &[f64], observed: usize) -> Result<HurdleScore, String> {
    let k = pmf.len();
    if !(2..=512).contains(&k)
        || observed >= k
        || pmf.iter().any(|&p| !p.is_finite() || !(0.0..=1.0).contains(&p))
        || (pmf.iter().sum::<f64>() - 1.0).abs() > 1e-10
    {
        return Err("invalid acquired-endpoint PMF or observed class".into());
    }
    let uniform = 0.05 / k as f64;
    let first = 0.95 * pmf[0] + uniform;
    let observed_probability = 0.95 * pmf[observed] + uniform;
    let nll = -observed_probability.ln();
    let first_smoothed_nll = if observed == 0 { -first.ln() } else { -(-first).ln_1p() };
    let tail_joint_smoothed_nll = if observed == 0 { 0.0 } else {
        // Apart from roundoff or the PMF validation tolerance, conditional
        // probability cannot exceed one. Clamp those discrepancies to zero.
        (nll - first_smoothed_nll).max(0.0)
    };
    let first_brier = (pmf[0] - if observed == 0 { 1.0 } else { 0.0 }).powi(2);
    let mut cdf = 0.0;
    let mut loss = 0.0;
    for (i, &p) in pmf[..k-1].iter().enumerate() {
        cdf += p;
        loss += (cdf.min(1.0) - if observed <= i { 1.0 } else { 0.0 }).powi(2);
    }
    Ok(HurdleScore {
        nll, rps: loss / (k-1) as f64, first_brier,
        first_smoothed_nll, tail_joint_smoothed_nll, raw_zero: pmf[observed] == 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64) { assert!((a-b).abs() < 1e-12, "{a} vs {b}"); }

    #[test]
    fn decomposes_common_full_pmf_nll_for_all_classes() {
        for p in [[0.0, 0.2, 0.8], [1.0, 0.0, 0.0], [0.1, 0.6, 0.3]] {
            for y in 0..p.len() {
                let s = score_hurdle(&p, y).unwrap();
                near(s.nll, -(0.95*p[y]+0.05/3.0).ln());
                near(s.nll, s.first_smoothed_nll+s.tail_joint_smoothed_nll);
                assert_eq!(s.raw_zero, p[y] == 0.0);
            }
        }
    }

    #[test]
    fn rps_uses_order_and_ignores_log_smoothing() {
        let short = score_hurdle(&[1.0, 0.0, 0.0], 1).unwrap();
        let long = score_hurdle(&[1.0, 0.0, 0.0], 2).unwrap();
        near(short.rps, 0.5);
        near(long.rps, 1.0);
        near(long.first_brier, 1.0);
        near(short.nll, long.nll);
    }

    #[test]
    fn validates_roster_and_mass() {
        for p in [&[][..], &[1.0], &[0.1, 0.8], &[f64::NAN, 1.0], &[-0.1, 1.1], &[f64::INFINITY, 0.0]] {
            assert!(score_hurdle(p, 0).is_err());
        }
        assert!(score_hurdle(&[1.0, 0.0], 2).is_err());
        assert!(score_hurdle(&vec![1.0 / 513.0; 513], 0).is_err());
    }
}
