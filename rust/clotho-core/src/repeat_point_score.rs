//! Exact observed-bin scores for a frozen ordered roster of endpoint classes.
//!
//! This evaluates the acquired endpoint, not latent aperture compatibility.

/// The ordinal error uses unmodified probabilities. Only log loss uses the
/// specified comparison-wide uniform mixture.
#[derive(Debug, Clone, PartialEq)]
pub struct PointScore {
    pub raw_rps: f64,
    pub smoothed_nll: f64,
    pub raw_zero: bool,
}

fn compensated_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum: f64 = 0.0;
    let mut compensation: f64 = 0.0;
    for value in values {
        let next = sum + value;
        compensation += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + compensation
}

/// Score a raw dense PMF in its declared bin order, including any zero
/// columns for classes not observed in training.
///
/// Use the same `smooth` for every comparator. The function never
/// renormalizes probabilities or applies smoothing to the ordinal score.
/// Smoothing must contribute positive representable mass to every bin.
pub fn score_point(pmf: &[f64], observed: usize, smooth: f64) -> Result<PointScore, String> {
    let n = pmf.len();
    if n < 2 {
        return Err("point PMF needs at least two ordered classes".into());
    }
    let raw = *pmf
        .get(observed)
        .ok_or("observed class outside frozen roster")?;
    if pmf.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err("probability must be finite and within [0, 1]".into());
    }
    if (compensated_sum(pmf.iter().copied()) - 1.0).abs() > 1e-12 {
        return Err("PMF must sum to one".into());
    }
    if !(0.0..=1.0).contains(&smooth) || smooth / n as f64 == 0.0 {
        return Err("smoothing must give positive representable mass to each roster class".into());
    }

    let mut cdf = 0.0;
    let errors = pmf[..n - 1].iter().enumerate().map(|(cut, p)| {
        cdf += p;
        let indicator = if observed <= cut { 1.0 } else { 0.0 };
        let error = cdf - indicator;
        error * error
    });
    let blend = (1.0 - smooth) * raw + smooth / n as f64;
    Ok(PointScore {
        raw_rps: compensated_sum(errors) / (n - 1) as f64,
        smoothed_nll: -blend.ln(),
        raw_zero: raw == 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-14, "{a} != {b}");
    }

    #[test]
    fn ordinal_point_mass_is_normalized_absolute_bin_distance() {
        for n in 2..=12 {
            for predicted in 0..n {
                let mut pmf = vec![0.0; n];
                pmf[predicted] = 1.0;
                for actual in 0..n {
                    let score = score_point(&pmf, actual, 0.05).unwrap();
                    close(
                        score.raw_rps,
                        actual.abs_diff(predicted) as f64 / (n - 1) as f64,
                    );
                    assert_eq!(score.raw_zero, predicted != actual);
                }
            }
        }
    }

    #[test]
    fn smoothing_changes_only_nll_even_if_observed_class_is_absent() {
        let pmf = [0.25, 0.0, 0.75];
        let weak = score_point(&pmf, 1, 0.05).unwrap();
        let uniform = score_point(&pmf, 1, 1.0).unwrap();
        close(weak.raw_rps, 0.3125);
        close(weak.smoothed_nll, -(0.05_f64 / 3.0).ln());
        close(uniform.smoothed_nll, 3.0_f64.ln());
        assert_eq!(weak.raw_rps, uniform.raw_rps);
        assert!(weak.raw_zero && uniform.raw_zero);

        let smallest = score_point(&[1.0, 0.0], 1, f64::from_bits(2)).unwrap();
        assert!(smallest.smoothed_nll.is_finite());
    }

    #[test]
    fn rejects_invalid_probability_rosters_and_controls() {
        for rejected in [
            &[][..],
            &[1.0],
            &[0.2, 0.4],
            &[-0.2, 1.2],
            &[f64::NAN, 1.0],
            &[f64::INFINITY, 0.0],
        ] {
            assert!(score_point(rejected, 0, 0.05).is_err(), "{rejected:?}");
        }
        assert!(score_point(&[0.5, 0.5], 2, 0.05).is_err());
        for bad in [0.0, -0.1, 1.01, f64::NAN, f64::from_bits(1)] {
            assert!(score_point(&[0.5, 0.5], 0, bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn asymmetric_nll_mixture_can_reverse_the_comparison() {
        let stronger = [0.9, 0.0, 0.1];
        let weaker = [0.3, 0.0, 0.7];
        let loss = |p: &[f64], s: f64| {
            2.0 * score_point(p, 0, s).unwrap().smoothed_nll
                + score_point(p, 1, s).unwrap().smoothed_nll
        };
        assert!(loss(&stronger, 1e-6) > loss(&weaker, 0.05));
        assert!(loss(&stronger, 0.05) < loss(&weaker, 0.05));
    }
}
