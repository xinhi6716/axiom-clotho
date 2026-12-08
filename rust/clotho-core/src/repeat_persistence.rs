//! Fixed previous-acquisition comparators on a discrete ordered voltage grid.
//!
//! The caller selects a causally eligible previous observation and supplies a
//! train-only marginal. This module does not infer a physical switching point.

const PMF_TOLERANCE: f64 = 1e-12;
const MAX_CLASSES: usize = 256;
const MAX_STEPS: usize = 65_536;
const MAX_HORIZON: usize = 4_096;
const MAX_WORK: usize = 64_000_000;

/// Neumaier compensated addition for deterministic nonnegative sums.
#[derive(Clone, Copy, Default)]
struct Sum {
    value: f64,
    correction: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let next = self.value + x;
        self.correction += if self.value >= x {
            (self.value - next) + x
        } else {
            (x - next) + self.value
        };
        self.value = next;
    }

    fn total(self) -> f64 {
        self.value + self.correction
    }
}

fn sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut s = Sum::default();
    for x in values {
        s.add(x);
    }
    s.total()
}

fn pmf(values: &[f64], name: &str) -> Result<Vec<f64>, String> {
    if values.is_empty() || values.iter().any(|x| !(0.0..=1.0).contains(x)) {
        return Err(format!("{name} must contain finite probabilities"));
    }
    let total = sum(values.iter().copied());
    if (total - 1.0).abs() > PMF_TOLERANCE {
        return Err(format!("{name} must sum to one"));
    }
    Ok(values.iter().map(|x| x / total).collect())
}

/// Predict on `[initial, numeric voltage bins..., nonattainment]`.
///
/// `steps[j]` is the probability of absolute displacement `j` per sweep,
/// split equally into both directions for `j > 0`. A point mass at zero
/// is the one-hot persistence comparator. The numeric walk reflects at the
/// first and last numeric bins; it cannot enter either special state before
/// marginal mixing. Reflection is mirror symmetric, not mean preserving at
/// an edge. Missing/initial/nonattainment history returns the train marginal.
/// Oversized requests fail explicitly rather than allocate an unbounded
/// transition matrix or perform an unbounded number of operations.
pub fn persistence_pmf(
    previous: Option<usize>,
    marginal: &[f64],
    steps: &[f64],
    horizon: usize,
    fallback_fraction: f64,
) -> Result<Vec<f64>, String> {
    let n = marginal.len();
    if !(3..=MAX_CLASSES).contains(&n) {
        return Err(format!("class count must lie in [3,{MAX_CLASSES}]"));
    }
    if steps.len() > MAX_STEPS {
        return Err("too many radial step weights".into());
    }
    if previous.is_some_and(|x| x >= n) {
        return Err("previous bin must be absent or an in-range class".into());
    }
    if !(1..=MAX_HORIZON).contains(&horizon) {
        return Err(format!("horizon must lie in [1,{MAX_HORIZON}]"));
    }
    if !(0.0..=1.0).contains(&fallback_fraction) {
        return Err("fallback fraction must lie in [0,1]".into());
    }
    let marginal = pmf(marginal, "marginal")?;
    let radial = pmf(steps, "step weights")?;
    let Some(previous) = previous.filter(|p| *p > 0 && *p < n - 1) else {
        return Ok(marginal);
    };
    if fallback_fraction == 1.0 {
        return Ok(marginal);
    }

    let numeric = n - 2;
    let mut state = vec![0.0; numeric];
    state[previous - 1] = 1.0;
    if numeric > 1 && radial[1..].iter().any(|p| *p > 0.0) {
        let work = numeric * radial.len() + horizon * numeric * numeric;
        if work > MAX_WORK {
            return Err("reflected persistence exceeds work budget".into());
        }
        let period = 2 * (numeric - 1);
        let reflect = |x: usize| {
            let x = x % period;
            x.min(period - x)
        };
        let mut kernel = Vec::with_capacity(numeric);
        for origin in 0..numeric {
            let mut terms = vec![Sum::default(); numeric];
            terms[origin].add(radial[0]);
            for (distance, mass) in radial.iter().enumerate().skip(1) {
                if *mass > 0.0 {
                    let d = distance % period;
                    terms[reflect(origin + period - d)].add(mass / 2.0);
                    terms[reflect(origin + d)].add(mass / 2.0);
                }
            }
            kernel.push(terms.into_iter().map(Sum::total).collect::<Vec<_>>());
        }
        let mut next = vec![0.0; numeric];
        for _ in 0..horizon {
            for (j, dst) in next.iter_mut().enumerate() {
                *dst = sum(state.iter().zip(&kernel).map(|(x, row)| x * row[j]));
            }
            std::mem::swap(&mut state, &mut next);
        }
    }
    let scale = sum(state.iter().copied());
    if !scale.is_finite() || scale <= 0.0 {
        return Err("invalid propagated numeric probability".into());
    }
    Ok(marginal
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let numeric_mass = if i > 0 && i < n - 1 {
                state[i - 1] / scale
            } else {
                0.0
            };
            (1.0 - fallback_fraction) * numeric_mass + fallback_fraction * m
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_and_special_classes_are_not_voltage_positions() {
        let m = [0.1, 0.2, 0.3, 0.4];
        for prior in [None, Some(0), Some(3)] {
            assert_eq!(persistence_pmf(prior, &m, &[0.5, 0.5], 4, 0.0).unwrap(), m);
        }
        assert_eq!(
            persistence_pmf(Some(1), &m, &[1.0], 4, 0.0).unwrap(),
            [0., 1., 0., 0.]
        );
        assert_eq!(
            persistence_pmf(Some(1), &[0.25, 0.50, 0.25], &[0., 1.], 4, 0.0).unwrap(),
            [0., 1., 0.]
        );
    }

    #[test]
    fn fold_large_steps_and_reflect_without_special_mass() {
        let m = [0., 1., 0., 0., 0., 0.];
        let weights = [0.5, 0.25, 0., 0., 0., 0., 0., 0.25];
        assert_eq!(
            persistence_pmf(Some(1), &m, &weights, 2, 0.0).unwrap(),
            [0., 0.375, 0.5, 0.125, 0., 0.]
        );
        let centered = [0.125, 0.125, 0.25, 0.25, 0.125, 0.125];
        let first = persistence_pmf(Some(1), &centered, &weights, 5, 0.25).unwrap();
        let last = persistence_pmf(Some(4), &centered, &weights, 5, 0.25).unwrap();
        assert_eq!(first, last.into_iter().rev().collect::<Vec<_>>());
        assert_eq!((first[0], first[5]), (0.03125, 0.03125));
        assert!((sum(first.into_iter()) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn rejects_invalid_dimensions_probabilities_and_work() {
        let m = [0., 1., 0., 0.];
        assert!(persistence_pmf(Some(4), &m, &[1.], 1, 0.).is_err());
        assert!(persistence_pmf(None, &m, &[], 1, 0.).is_err());
        assert!(persistence_pmf(None, &m, &[1.], 0, 0.).is_err());
        assert!(persistence_pmf(None, &m, &[1.], 1, f64::NAN).is_err());
        assert!(persistence_pmf(None, &[0., 0.5, 0.49], &[1.], 1, 0.).is_err());
        assert!(persistence_pmf(None, &m, &[f64::INFINITY], 1, 0.).is_err());
        let mut big = vec![0.; MAX_CLASSES];
        big[1] = 1.0;
        assert!(persistence_pmf(Some(1), &big, &[0.5, 0.5], MAX_HORIZON, 0.).is_err());
    }
}
