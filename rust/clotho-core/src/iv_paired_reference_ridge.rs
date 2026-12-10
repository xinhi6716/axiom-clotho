//! Predict a later signed H2 report, anchored to an attained older history H1.
//! Five earlier reports are available to every arm. This is a point model,
//! never an uncertainty bound or a test of whether the fixture matches.

use crate::regression::{RegressionError, RidgeInferenceSummary, RidgeRegressor};

/// Units for all values are the same signed current. The phase delays are
/// measured from each history's own trigger. `fixture_h2_minus_h1` is a
/// signed additive fixture correction independently known before both runs.
#[derive(Clone, Debug)]
pub struct Plan {
    pub delay: [u32; 3],
    pub fixture_h2_minus_h1: [f64; 3],
}

impl Plan {
    pub fn validate(&self) -> Result<(), RegressionError> {
        if !(self.delay[0] < self.delay[1] && self.delay[1] < self.delay[2]) {
            return Err(RegressionError::Shape);
        }
        if self.fixture_h2_minus_h1.iter().any(|x| !x.is_finite()) {
            return Err(RegressionError::NonFinite);
        }
        Ok(())
    }

    /// Feature order [H1(t0), H1(t1), H1(t2), H2(t0), H2(t1)].
    /// Extrapolate the corrected signed difference, *not* either raw history.
    pub fn anchor(&self, x: &[f64; 5]) -> Result<f64, RegressionError> {
        self.validate()?;
        if x.iter().any(|v| !v.is_finite()) {
            return Err(RegressionError::NonFinite);
        }
        let c = self.fixture_h2_minus_h1;
        let d0 = finite(finite(x[3] - x[0])? - c[0])?;
        let d1 = finite(finite(x[4] - x[1])? - c[1])?;
        let w = f64::from(self.delay[2] - self.delay[1]) / f64::from(self.delay[1] - self.delay[0]);
        let differential = finite(w.mul_add(finite(d1 - d0)?, d1))?;
        finite(finite(x[2] + c[2])? + differential)
    }
}

fn finite(x: f64) -> Result<f64, RegressionError> {
    x.is_finite()
        .then_some(x)
        .ok_or(RegressionError::NumericFailure)
}

#[derive(Clone, Debug)]
pub struct Models {
    plan: Plan,
    direct: RidgeRegressor,
    correction: RidgeRegressor,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Prediction {
    pub anchor: f64,
    pub direct: f64,
    pub correction: f64,
    pub hybrid: f64,
}

impl Models {
    /// One equal-weight, complete pair per owner. Caller verifies enrollment
    /// and when reports were available; native CLI enforces both contracts.
    /// Alpha applies to identical standardized raw features in both regressions.
    pub fn fit(plan: Plan, x: &[[f64; 5]], y: &[f64], alpha: f64) -> Result<Self, RegressionError> {
        plan.validate()?;
        if !(2..=4096).contains(&x.len()) || x.len() != y.len() {
            return Err(RegressionError::Shape);
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(RegressionError::InvalidAlpha);
        }
        let residual = x
            .iter()
            .zip(y)
            .map(|(x, y)| finite(*y - plan.anchor(x)?))
            .collect::<Result<Vec<_>, _>>()?;
        let raw = x.iter().map(|v| v.to_vec()).collect::<Vec<_>>();
        let direct = RidgeRegressor::fit_with_mean_origins(&raw, y, alpha)?;
        let correction = RidgeRegressor::fit_with_mean_origins(&raw, &residual, alpha)?;
        Ok(Self {
            plan,
            direct,
            correction,
        })
    }

    /// No training rows or outcomes retained; not a confidentiality guarantee.
    pub fn summaries(&self) -> [RidgeInferenceSummary; 2] {
        [
            self.direct.inference_summary(),
            self.correction.inference_summary(),
        ]
    }

    /// Restore without fitting. Both arms must use the same five ordered scalers.
    pub fn restore(
        plan: Plan,
        [d, c]: [RidgeInferenceSummary; 2],
    ) -> Result<Self, RegressionError> {
        plan.validate()?;
        if d.feature_scalers.len() != 5 || d.feature_scalers != c.feature_scalers {
            return Err(RegressionError::Shape);
        }
        Ok(Self {
            plan,
            direct: RidgeRegressor::from_inference_summary(d)?,
            correction: RidgeRegressor::from_inference_summary(c)?,
        })
    }

    pub fn predict(&self, x: &[f64; 5]) -> Result<Prediction, RegressionError> {
        let anchor = self.plan.anchor(x)?;
        let row = [x.to_vec()];
        let direct = self.direct.predict(&row)?[0];
        let correction = self.correction.predict(&row)?[0];
        let hybrid = finite(anchor + correction)?;
        Ok(Prediction {
            anchor,
            direct,
            correction,
            hybrid,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrated_signed_differences_extrapolate_not_the_raw_reference() {
        let p = Plan {
            delay: [1, 3, 9],
            fixture_h2_minus_h1: [2., -1., 5.],
        };
        // D0=1, D1=-3; nonuniform extrapolation gives -15.
        assert_eq!(p.anchor(&[8., 10., -7., 11., 6.]).unwrap(), -17.);
        // Add the same different offset to each history at a given phase:
        // D0,D1 unchanged; the earlier H1 target moves the H2 report by +6.
        assert_eq!(p.anchor(&[9., 7., -1., 12., 3.]).unwrap(), -11.);
        assert!(p.anchor(&[f64::MAX, 0., 0., -f64::MAX, 0.]).is_err());
    }

    #[test]
    fn restores_row_free_affine_null_and_accepts_signed_negative_correction() {
        let p = Plan {
            delay: [0, 1, 2],
            fixture_h2_minus_h1: [2., 0., -1.],
        };
        let x = [
            [1., 3., 7., 4., 5.],
            [-2., 7., 20., 0., 10.],
            [6., 1., 5., 1., -1.],
        ];
        let a: Vec<_> = x.iter().map(|v| p.anchor(v).unwrap()).collect();
        let q = [3., 2., -10., 14., -9.];
        for delta in [0., -6.5, 11.] {
            let y = a.iter().map(|v| v + delta).collect::<Vec<_>>();
            let m = Models::fit(p.clone(), &x, &y, 10.).unwrap();
            let got = m.predict(&q).unwrap();
            assert_eq!(got.correction, delta);
            assert_eq!(got.hybrid, p.anchor(&q).unwrap() + delta);
            assert_eq!(
                Models::restore(p.clone(), m.summaries())
                    .unwrap()
                    .predict(&q)
                    .unwrap(),
                got
            );
        }
        let m = Models::fit(p.clone(), &x, &a, 10000.).unwrap();
        // Direct and residual arms are not just two names for the same shrinkage.
        assert!((m.predict(&q).unwrap().direct - m.predict(&q).unwrap().hybrid).abs() > 2.);
        let mut s = m.summaries();
        s[1].feature_scalers[0].origin += 1.;
        assert!(Models::restore(p, s).is_err());
    }
}
