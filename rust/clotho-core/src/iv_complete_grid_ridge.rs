//! A point predictor on a fixed, *complete*, signed I–V grid. Each physical
//! owner supplies one pre-sweep feature row and one or more complete repeats.
//! Independent Ridge heads predict the within-owner mean at each fixed knot;
//! more repeats never give an owner more weight in fitting.
//!
//! This is not a continuous interpolator or uncertainty/physical model.
//! The caller must register the signed branch-key order and physical owners.
use crate::regression::{
    validated_target_mean, RegressionError, RidgeFeatureScalerSummary, RidgeInferenceSummary,
    RidgeRegressor, RidgeTargetScalerSummary,
};

pub const MAX_FEATURES: usize = 16;
pub const MAX_KNOTS: usize = 128;
pub const MAX_OWNERS: usize = 256;
pub const MAX_REPEATS: usize = 32;

/// Unweighted arithmetic means per coordinate. Reject any incomplete repeat
/// instead of zero-filling, dropping, or giving a different cohort to each head.
pub fn owner_curve(repeats: &[Vec<f64>], knots: usize) -> Result<Vec<f64>, RegressionError> {
    if repeats.is_empty()
        || repeats.len() > MAX_REPEATS
        || !(2..=MAX_KNOTS).contains(&knots)
        || repeats.iter().any(|r| r.len() != knots)
    {
        return Err(RegressionError::Shape);
    }
    if repeats.iter().flatten().any(|v| !v.is_finite()) {
        return Err(RegressionError::NonFinite);
    }
    (0..knots)
        .map(|k| {
            let y: Vec<_> = repeats.iter().map(|r| r[k]).collect();
            validated_target_mean(&y)
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct Head {
    pub coefficients: Vec<f64>,
    pub intercept: f64,
    pub target_scaler: RidgeTargetScalerSummary,
}

/// One standardized design shared by all heads; space is independent of the
/// number of training owners/repeats. No target vector or feature row stored.
#[derive(Clone, Debug)]
pub struct Summary {
    pub scalers: Vec<RidgeFeatureScalerSummary>,
    pub heads: Vec<Head>,
}
#[derive(Clone, Debug)]
pub struct Model {
    heads: Vec<RidgeRegressor>,
}

impl Model {
    /// `y[i]` is the complete mean curve of physical owner `i`, in exact
    /// caller-declared branch and knot order. One row per distinct owner.
    pub fn fit(x: &[Vec<f64>], y: &[Vec<f64>], alpha: f64) -> Result<Self, RegressionError> {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(RegressionError::InvalidAlpha);
        }
        if !(2..=MAX_OWNERS).contains(&x.len())
            || y.len() != x.len()
            || !(1..=MAX_FEATURES).contains(&x[0].len())
            || !(2..=MAX_KNOTS).contains(&y[0].len())
            || y.iter().any(|r| r.len() != y[0].len())
            || x.iter().any(|r| r.len() != x[0].len())
        {
            return Err(RegressionError::Shape);
        }
        let mut heads = Vec::with_capacity(y[0].len());
        for k in 0..y[0].len() {
            let target: Vec<_> = y.iter().map(|row| row[k]).collect();
            heads.push(RidgeRegressor::fit_with_mean_origins(x, &target, alpha)?);
        }
        Ok(Self { heads })
    }

    pub fn summary(&self) -> Summary {
        let scalers = self.heads[0].inference_summary().feature_scalers;
        let heads = self
            .heads
            .iter()
            .map(|m| {
                let s = m.inference_summary();
                debug_assert_eq!(s.feature_scalers, scalers);
                Head {
                    coefficients: s.coefficients,
                    intercept: s.intercept,
                    target_scaler: s.target_scaler,
                }
            })
            .collect();
        Summary { scalers, heads }
    }

    /// Restores fitted coefficients without opening outcomes or refitting.
    pub fn restore(s: Summary) -> Result<Self, RegressionError> {
        if !(1..=MAX_FEATURES).contains(&s.scalers.len())
            || !(2..=MAX_KNOTS).contains(&s.heads.len())
        {
            return Err(RegressionError::Shape);
        }
        let mut heads = Vec::with_capacity(s.heads.len());
        for h in s.heads {
            heads.push(RidgeRegressor::from_inference_summary(
                RidgeInferenceSummary {
                    feature_scalers: s.scalers.clone(),
                    coefficients: h.coefficients,
                    intercept: h.intercept,
                    target_scaler: h.target_scaler,
                },
            )?);
        }
        Ok(Self { heads })
    }

    pub fn predict(&self, x: &[f64]) -> Result<Vec<f64>, RegressionError> {
        let row = [x.to_vec()];
        self.heads
            .iter()
            .map(|h| h.predict(&row).map(|y| y[0]))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_owner_means_do_not_pool_repeats() {
        let r = vec![vec![-12., 3.], vec![12., -3.], vec![9., -6.]];
        assert_eq!(owner_curve(&r, 2).unwrap(), vec![3., -2.]);
        assert_eq!(
            owner_curve(&[vec![f64::MAX, -f64::MAX]], 2).unwrap(),
            vec![f64::MAX, -f64::MAX]
        );
        assert!(owner_curve(&[vec![-1.], vec![2., 0.]], 2).is_err());
        assert!(owner_curve(&[vec![0., f64::NAN]], 2).is_err());
        assert!(owner_curve(&vec![vec![0., 0.]; MAX_REPEATS + 1], 2).is_err());
    }

    #[test]
    fn each_signed_head_equals_the_independent_same_information_scalar_ridge() {
        let x = vec![
            vec![-1., 3.],
            vec![2., 5.],
            vec![0., -3.],
            vec![1., 0.],
            vec![4., 7.],
        ];
        let y = vec![
            vec![0., 3., 1.],
            vec![-1., 1., 1.],
            vec![7., 8., 1.],
            vec![-3., -1., 1.],
            vec![8., -4., 1.],
        ];
        let q = vec![3., -4.];
        let model = Model::fit(&x, &y, 2.).unwrap();
        let got = model.predict(&q).unwrap();
        assert_eq!(got[2], 1.);
        for (i, &g) in got.iter().enumerate() {
            let y1: Vec<_> = y.iter().map(|v| v[i]).collect();
            let v = RidgeRegressor::fit(&x, &y1, 2.)
                .unwrap()
                .predict(std::slice::from_ref(&q))
                .unwrap()[0];
            assert!((g - v).abs() < 1e-12);
        }
        assert_eq!(
            Model::restore(model.summary())
                .unwrap()
                .predict(&q)
                .unwrap(),
            got
        );
        let mut bad = model.summary();
        bad.heads[0].coefficients.pop();
        assert!(Model::restore(bad).is_err());
        let mut bad = model.summary();
        bad.scalers[0].deviation = 0.;
        assert!(Model::restore(bad).is_err());
        assert!(model.predict(&[3.]).is_err());
        assert!(Model::fit(&x, &y, 0.).is_err());
    }
}
