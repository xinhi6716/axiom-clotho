//! Fitted-only signed-sinh branch inference. Voltages and support are already
//! bound into a canonical grid by the caller; this layer accepts binary64.

const MAX_FEATURES: usize = 12;
const MAX_QUERY_SCALED: f64 = 1e6;
const MAX_SHAPE_ARG: f64 = 100.0;
const CONSTANT: &str = "CONSTANT";
const AFFINE: &str = "PREREAD_AFFINE_CLIPPED";

#[derive(Debug, Clone, PartialEq)]
pub struct SinhBranch {
    pub kind: String,
    pub beta: Vec<f64>,
    pub v0: f64,
    pub shape_scale: f64,
    pub current_scale: f64,
    pub support: (f64, f64),
    /// (Training minimum, maximum, normalization magnitude, center).
    pub stats: Vec<(f64, f64, f64, f64)>,
}

/// Sum finite products using nonoverlapping partials. Reject overflow rather
/// than turning a nonrepresentable amplitude into a clipped zero.
fn partial_sum(xs: impl IntoIterator<Item = f64>) -> Option<f64> {
    let mut partials = [0.0_f64; MAX_FEATURES + 1];
    let mut n = 0;
    for mut x in xs {
        if !x.is_finite() {
            return None;
        }
        let mut k = 0;
        for i in 0..n {
            let mut y = partials[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            if !hi.is_finite() {
                return None;
            }
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[k] = lo;
                k += 1;
            }
            x = hi;
        }
        partials[k] = x;
        n = k + 1;
    }
    let mut hi = 0.0;
    while n > 0 {
        n -= 1;
        let x = hi;
        let y = partials[n];
        hi = x + y;
        if !hi.is_finite() {
            return None;
        }
        let lo = y - (hi - x);
        if lo != 0.0 {
            // Resolve a halfway tie if the remaining tail points the same way.
            if n > 0 && lo.is_sign_positive() == partials[n - 1].is_sign_positive() {
                let y2 = lo * 2.0;
                let hi2 = hi + y2;
                if hi2 - hi == y2 {
                    hi = hi2;
                }
            }
            break;
        }
    }
    hi.is_finite().then_some(hi)
}

impl SinhBranch {
    pub fn validate(&self, feature_count: usize) -> Result<(), String> {
        let shape_ok = match self.kind.as_str() {
            CONSTANT => self.beta.len() == 1 && self.beta[0] >= 0.0,
            AFFINE => feature_count <= MAX_FEATURES
                && self.beta.len() == feature_count + 1
                && self.stats.iter().any(|x| x.2 > 0.0),
            _ => false,
        };
        if !shape_ok || feature_count > MAX_FEATURES || self.stats.len() != feature_count
            || !self.beta.iter().all(|x| x.is_finite())
            || [self.v0, self.shape_scale, self.current_scale].iter().any(|x| !x.is_finite() || *x <= 0.0)
            || !self.support.0.is_finite() || !self.support.1.is_finite() || self.support.0 > self.support.1
        {
            return Err("invalid fitted signed-sinh branch".into());
        }
        for &(lo, hi, scale, center) in &self.stats {
            if ![lo, hi, scale, center].iter().all(|x| x.is_finite()) || lo > hi
                || if lo == hi {
                    scale != 0.0 || center != 0.0
                } else {
                    scale != lo.abs().max(hi.abs()) || !(-1.0..=1.0).contains(&center)
                }
            {
                return Err("invalid fitted signed-sinh feature scaler".into());
            }
        }
        Ok(())
    }

    /// Diagnostic only: indicate whether any feature exceeds its marginal
    /// fitted range. An extrapolation flag is not a support certificate.
    pub fn outside_feature_support(&self, features: &[f64]) -> Result<bool, String> {
        self.validate(features.len())?;
        if !features.iter().all(|x| x.is_finite()) {
            return Err("nonfinite signed-sinh feature".into());
        }
        Ok(features.iter().zip(&self.stats).any(|(&x, &(lo, hi, _, _))| x < lo || x > hi))
    }

    /// Return None outside voltage support or if the historical binary64
    /// operations cannot represent the fitted branch's current.
    pub fn forecast(&self, voltage: f64, features: &[f64]) -> Result<Option<f64>, String> {
        self.outside_feature_support(features)?;
        if !voltage.is_finite() {
            return Err("nonfinite signed-sinh voltage".into());
        }
        if !(self.support.0..=self.support.1).contains(&voltage) {
            return Ok(None);
        }
        let arg = voltage / self.v0;
        if arg.abs() > MAX_SHAPE_ARG || (voltage != 0.0 && arg == 0.0) {
            return Ok(None);
        }
        let shape = arg.sinh();
        let amplitude = if self.kind == CONSTANT {
            self.beta[0]
        } else {
            let mut z = [0.0; MAX_FEATURES];
            for (i, (&x, &(_, _, scale, center))) in features.iter().zip(&self.stats).enumerate() {
                let value = if scale == 0.0 { 0.0 } else { x / scale - center };
                if !value.is_finite() || value.abs() > MAX_QUERY_SCALED {
                    return Ok(None);
                }
                z[i] = value;
            }
            let terms = std::iter::once(self.beta[0])
                .chain(z.iter().zip(&self.beta[1..]).map(|(a, b)| a * b));
            match partial_sum(terms) {
                Some(amp) => amp.max(0.0),
                None => return Ok(None),
            }
        };
        let current = (amplitude * (shape / self.shape_scale)) * self.current_scale;
        Ok((current.is_finite() && (amplitude == 0.0 || shape == 0.0 || current != 0.0))
            .then_some(current))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn branch(kind: &str, beta: Vec<f64>) -> SinhBranch {
        SinhBranch {
            kind: kind.into(), beta, v0: 0.5, shape_scale: 2.0, current_scale: 3e-6,
            support: (-1.0, 1.0), stats: vec![(-1.0, 2.0, 2.0, 0.25)],
        }
    }

    #[test]
    fn signed_supported_curve_with_affine_amplitude() {
        let m = branch(AFFINE, vec![0.75, 1.25]);
        let expected = (0.75 + 1.25 * (1.5 / 2.0 - 0.25)) * (-1.0_f64).sinh() / 2.0 * 3e-6;
        assert!((m.forecast(-0.5, &[1.5]).unwrap().unwrap() - expected).abs() < 1e-20);
        assert_eq!(m.forecast(1.1, &[1.5]).unwrap(), None);
        assert_eq!(m.forecast(1.0, &[-1.0]).unwrap(), Some(0.0));
        assert!(m.outside_feature_support(&[2.1]).unwrap());
        assert!(m.forecast(0.5, &[2.1]).unwrap().unwrap() > 0.0);
    }

    #[test]
    fn bounds_and_numeric_failures_do_not_fabricate_currents() {
        let mut m = branch(AFFINE, vec![1.0, 2.0]);
        assert_eq!(m.forecast(0.5, &[1e9]).unwrap(), None);
        assert!(m.forecast(0.5, &[f64::NAN]).is_err());
        assert!(m.forecast(f64::INFINITY, &[0.0]).is_err());
        assert!(m.validate(0).is_err());
        m.v0 = 1e-20;
        assert_eq!(m.forecast(0.5, &[1.0]).unwrap(), None);
        m.v0 = 0.5;
        m.current_scale = f64::from_bits(1);
        assert_eq!(m.forecast(1e-100, &[1.0]).unwrap(), None);
        m.stats[0].2 = 1.0;
        assert!(m.validate(1).is_err());
    }

    #[test]
    fn constant_ignores_scaled_feature_and_partials_retain_small_terms() {
        let m = branch(CONSTANT, vec![1.0]);
        assert!(m.forecast(0.5, &[1e9]).unwrap().unwrap() > 0.0);
        assert_eq!(partial_sum([1e16, 1.0, -1e16]), Some(1.0));
        assert_eq!(partial_sum([f64::MAX, f64::MAX]), None);
    }
}
