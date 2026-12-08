//! Fixed-roster endpoint transition forecasts from already acquired repeat history.
//!
//! The caller admits only earlier completed same-device acquisitions. A sampled
//! endpoint is not a physical switching event; the extreme roster entries are
//! special outcomes, not positions to which voltage shifts can be applied.

pub const TRANSITION_SCHEMA: &str = "clotho-repeat-endpoint-transition-v1";
pub const TRANSITION_BOUNDARY: &str = "drop-outside-grid-and-renormalize-interior-no-clipping";

/// Raw training rows are not part of this fitted artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct RepeatTransition {
    pub schema: String,
    pub boundary: String,
    pub n_bins: usize,
    pub marginal: Vec<f64>,
    pub by_previous_bin: Vec<Vec<f64>>,
}

fn validate_bins(n: usize) -> Result<(), String> {
    if (3..=256).contains(&n) {
        Ok(())
    } else {
        Err("n_bins must be in [3, 256]".into())
    }
}

fn validate_bin(bin: usize, n: usize) -> Result<(), String> {
    if bin < n {
        Ok(())
    } else {
        Err("endpoint bin is outside the declared roster".into())
    }
}

fn validate_pmf(pmf: &[f64], n: usize) -> Result<(), String> {
    if pmf.len() != n
        || pmf.iter().any(|p| !(0.0..=1.0).contains(p))
        || (pmf.iter().sum::<f64>() - 1.0).abs() > 1e-12
    {
        Err("invalid fitted transition probabilities".into())
    } else {
        Ok(())
    }
}

impl RepeatTransition {
    fn validate_shape(&self) -> Result<(), String> {
        if self.schema != TRANSITION_SCHEMA || self.boundary != TRANSITION_BOUNDARY {
            return Err("invalid fitted transition schema or boundary policy".into());
        }
        validate_bins(self.n_bins)?;
        if self.by_previous_bin.len() != self.n_bins {
            return Err("invalid fitted transition table".into());
        }
        Ok(())
    }

    /// Check every PMF in a newly loaded artifact, including the fallback.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_shape()?;
        validate_pmf(&self.marginal, self.n_bins)?;
        for probabilities in &self.by_previous_bin {
            validate_pmf(probabilities, self.n_bins)?;
        }
        Ok(())
    }

    /// Read only the fitted distribution for this bin, or the cold marginal.
    pub fn predict(&self, previous: Option<usize>) -> Result<Vec<f64>, String> {
        self.validate_shape()?;
        let pmf = if let Some(bin) = previous {
            validate_bin(bin, self.n_bins)?;
            if (1..self.n_bins - 1).contains(&bin) {
                &self.by_previous_bin[bin]
            } else {
                &self.marginal
            }
        } else {
            &self.marginal
        };
        validate_pmf(pmf, self.n_bins)?;
        Ok(pmf.clone())
    }
}

// Positive-only compensated summation. This keeps the roster mass stable on
// dense tables without taking relative differences to compute normalization.
fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut total, mut correction) = (0.0, 0.0);
    for x in values {
        let step = x - correction;
        let next = total + step;
        correction = (next - total) - step;
        total = next;
    }
    total
}

/// Fit a Gaussian lag-bin kernel and shrink signed shifts to the train marginal.
pub fn fit_transition(
    rows: &[(Option<usize>, usize)],
    n_bins: usize,
    alpha: f64,
    bandwidth: f64,
) -> Result<RepeatTransition, String> {
    validate_bins(n_bins)?;
    if !alpha.is_finite() || alpha <= 0.0 || !bandwidth.is_finite() || bandwidth <= 0.0 {
        return Err("alpha and bandwidth must be positive and finite".into());
    }
    if rows.is_empty() {
        return Err("transition fitting requires training outcomes".into());
    }
    let n = n_bins;
    let mut absolute = vec![0usize; n];
    let mut count_pairs = vec![0usize; n * n];
    for &(prior, current) in rows {
        validate_bin(current, n)?;
        absolute[current] += 1;
        if let Some(previous) = prior {
            validate_bin(previous, n)?;
            if (1..n - 1).contains(&previous) {
                count_pairs[previous * n + current] += 1;
            }
        }
    }
    let marginal: Vec<_> = absolute
        .into_iter()
        .map(|count| count as f64 / rows.len() as f64)
        .collect();
    let frequencies: Vec<_> = count_pairs
        .into_iter()
        .enumerate()
        .filter_map(|(index, count)| {
            (count != 0).then_some((index / n, index % n, count as f64))
        })
        .collect();

    let mut table = vec![marginal.clone(); n];
    let marginal_inside = sum(marginal[1..n - 1].iter().copied());
    for (query, query_pmf) in table.iter_mut().enumerate().take(n - 1).skip(1) {
        let mut votes = vec![0.0; n];
        let mut inside_total = 0.0;
        for &(prior, outcome, count) in &frequencies {
            let distance = (prior as f64 - query as f64) / bandwidth;
            let weight = count * (-0.5 * distance * distance).exp();
            if outcome == 0 || outcome == n - 1 {
                votes[outcome] += weight;
            } else {
                inside_total += weight;
                let shifted = query as isize + outcome as isize - prior as isize;
                if shifted > 0 && shifted < (n - 1) as isize {
                    votes[shifted as usize] += weight;
                }
            }
        }
        let effective = sum([votes[0], votes[n - 1], inside_total]);
        if effective > 0.0 {
            let usable_total = sum(votes[1..n - 1].iter().copied());
            let interior_mass = inside_total / effective;
            let mix = 1.0 / (1.0 + alpha / effective);
            for k in 0..n {
                let local = if k == 0 || k == n - 1 {
                    votes[k] / effective
                } else if usable_total > 0.0 {
                    (votes[k] / usable_total) * interior_mass
                } else if inside_total > 0.0 {
                    // A positive interior pair count ensures positive marginal mass.
                    (marginal[k] / marginal_inside) * interior_mass
                } else {
                    0.0
                };
                query_pmf[k] = (1.0 - mix) * marginal[k] + mix * local;
            }
        }
    }
    let model = RepeatTransition {
        schema: TRANSITION_SCHEMA.into(),
        boundary: TRANSITION_BOUNDARY.into(),
        n_bins: n,
        marginal,
        by_previous_bin: table,
    };
    model.validate()?;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_deployed_python_fixture() {
        let model = fit_transition(
            &[(None, 2), (Some(2), 3), (Some(2), 3), (Some(2), 6), (Some(3), 5)],
            7, 5.0, 2.0,
        ).unwrap();
        let expected = [0.0, 0.0, 0.2, 0.4, 0.0, 0.2, 0.2];
        assert_eq!(model.predict(None).unwrap(), expected);
        assert_eq!(model.predict(Some(0)).unwrap(), expected);
        assert_eq!(model.predict(Some(6)).unwrap(), expected);
        let prior_two = model.predict(Some(2)).unwrap();
        let w = (-0.125f64).exp();
        let mass = 3.0 + w;
        let expected = [0.0, 0.0, 1.0/(5.0+mass), 4.0/(5.0+mass), w/(5.0+mass),
                        1.0/(5.0+mass), 2.0/(5.0+mass)];
        for (a, b) in prior_two.iter().zip(expected) {
            assert!((a - b).abs() < 1e-14, "{a} != {b}");
        }
    }

    #[test]
    fn shift_past_grid_is_not_a_special_outcome() {
        let m = fit_transition(&[(Some(1), 4), (None, 2)], 6, 1.0, 100.0).unwrap();
        let edge = m.predict(Some(4)).unwrap();
        assert_eq!(edge[0], 0.0);
        assert_eq!(edge[5], 0.0);
        assert_eq!(edge[2], 0.5);
        assert_eq!(edge[4], 0.5);
    }

    #[test]
    fn validates_forged_and_invalid_states() {
        assert!(fit_transition(&[], 3, 1.0, 1.0).is_err());
        assert!(fit_transition(&[(Some(3), 1)], 3, 1.0, 1.0).is_err());
        assert!(fit_transition(&[(None, 3)], 3, 1.0, 1.0).is_err());
        assert!(fit_transition(&[(None, 1)], 3, f64::NAN, 1.0).is_err());
        let mut m = fit_transition(&[(None, 1)], 3, 1.0, 1.0).unwrap();
        m.by_previous_bin[1] = vec![f64::NAN, 1.0, 0.0];
        assert!(m.predict(Some(1)).is_err());
        assert!(m.validate().is_err());
        assert!(m.predict(Some(3)).is_err());
    }

    #[test]
    fn subnormal_votes_do_not_lose_mass() {
        let m = fit_transition(&[(Some(1), 2), (Some(1), 3), (Some(1), 4)], 7,
                               f64::from_bits(1), 1.0/38.5).unwrap();
        m.validate().unwrap();
    }
}
