//! Detached affine map from preread features to branch-local shape coefficients.

const MAX_WIDTH: usize = 256;

#[derive(Debug, Clone, PartialEq)]
pub struct ShapeMap {
    pub feature_means: Vec<f64>,
    pub feature_scales: Vec<f64>,
    pub coefficient_intercept: Vec<f64>,
    pub coefficient_slopes: Vec<Vec<f64>>,
}

fn valid_width(width: usize) -> bool {
    (1..=MAX_WIDTH).contains(&width)
}

fn finite(values: &[f64]) -> bool {
    values.iter().all(|x| x.is_finite())
}

impl ShapeMap {
    /// Check fitted dimensions and numeric values without consulting training rows.
    pub fn validate(&self) -> Result<(), String> {
        let nx = self.feature_means.len();
        let ny = self.coefficient_intercept.len();
        if !valid_width(nx)
            || !valid_width(ny)
            || self.feature_scales.len() != nx
            || self.coefficient_slopes.len() != ny
            || !finite(&self.feature_means)
            || !finite(&self.coefficient_intercept)
            || self.feature_scales.iter().any(|s| !s.is_finite() || *s <= 0.0)
            || self.coefficient_slopes.iter().any(|row| row.len() != nx || !finite(row))
        {
            return Err("invalid fitted shape map dimensions or numeric values".into());
        }
        Ok(())
    }

    /// Evaluate the fitted map with compensated summation, without refitting.
    pub fn predict(&self, features: &[f64]) -> Result<Vec<f64>, String> {
        self.validate()?;
        if features.len() != self.feature_means.len() || !finite(features) {
            return Err("unexpected shape-map query features".into());
        }
        let z: Vec<_> = features
            .iter()
            .zip(&self.feature_means)
            .zip(&self.feature_scales)
            .map(|((&x, &m), &s)| (x - m) / s)
            .collect();
        if !finite(&z) {
            return Err("standardized preread query is outside binary64 range".into());
        }
        self.coefficient_intercept
            .iter()
            .zip(&self.coefficient_slopes)
            .map(|(&bias, row)| {
                let mut sum = bias;
                let mut adjustment = 0.0;
                for (&weight, &x) in row.iter().zip(&z) {
                    let term = weight * x;
                    let next = sum + term;
                    if !term.is_finite() || !next.is_finite() {
                        return Err("shape-map prediction is outside binary64 range".into());
                    }
                    adjustment += if sum.abs() >= term.abs() {
                        (sum - next) + term
                    } else {
                        (term - next) + sum
                    };
                    sum = next;
                }
                let y = sum + adjustment;
                if y.is_finite() {
                    Ok(y)
                } else {
                    Err("shape-map prediction is outside binary64 range".into())
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> ShapeMap {
        ShapeMap {
            feature_means: vec![2.0, -10.0],
            feature_scales: vec![4.0, 0.5],
            coefficient_intercept: vec![3.0, -2.0],
            coefficient_slopes: vec![vec![1.0, 3.0], vec![-4.0, 0.0]],
        }
    }

    #[test]
    fn detached_standardized_affine_prediction() {
        assert_eq!(example().predict(&[10.0, -10.5]).unwrap(), [2.0, -10.0]);
        assert_eq!(example().predict(&[2.0, -10.0]).unwrap(), [3.0, -2.0]);
    }

    #[test]
    fn signed_cancellation_keeps_small_contribution() {
        let model = ShapeMap {
            feature_means: vec![0.0; 2],
            feature_scales: vec![1.0; 2],
            coefficient_intercept: vec![1e16],
            coefficient_slopes: vec![vec![1.0, -1e16]],
        };
        assert_eq!(model.predict(&[1.0, 1.0]).unwrap(), [1.0]);
    }

    #[test]
    fn rejects_shape_mismatch_and_nonfinite_data() {
        let mut m = example();
        m.coefficient_slopes[0].pop();
        assert!(m.validate().is_err());
        let mut m = example();
        m.feature_scales[1] = 0.0;
        assert!(m.validate().is_err());
        assert!(example().predict(&[0.0, f64::NAN]).is_err());
        assert!(example().predict(&[f64::MAX, f64::MAX]).is_err());
        let mut m = example();
        m.coefficient_slopes[0][0] = f64::MAX;
        assert!(m.predict(&[10.0, -10.0]).is_err());
    }

    #[test]
    fn supports_signed_extreme_cancellation_when_terms_remain_finite() {
        let m = ShapeMap {
            feature_means: vec![0.0, 0.0],
            feature_scales: vec![1.0, 1.0],
            coefficient_intercept: vec![f64::MAX],
            coefficient_slopes: vec![vec![-f64::MAX, 2.0]],
        };
        assert_eq!(m.predict(&[1.0, 1.0]).unwrap(), [2.0]);
    }
}
