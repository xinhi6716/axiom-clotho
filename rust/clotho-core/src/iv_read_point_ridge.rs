//! One-feature, multiple-output ridge with an unpenalized intercept.
//!
//! Every declared physical group has total weight 1/G; repeats divide that
//! group's weight. The fitted model is detached from the training records.

use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub struct ReadPointTrainRow {
    pub group: String,
    pub feature: f64,
    pub targets: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReadPointLinear {
    pub x_mean: f64,
    pub x_min: f64,
    pub x_max: f64,
    pub intercept: Vec<f64>,
    pub slope: Vec<f64>,
}

fn checked(v: f64) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err("read-point ridge arithmetic exceeds finite range".into())
    }
}

#[derive(Clone, Default)]
struct Sum {
    sum: f64,
    correction: f64,
}

impl Sum {
    fn add(&mut self, v: f64) -> Result<(), String> {
        let t = checked(self.sum + v)?;
        let e = if self.sum.abs() >= v.abs() {
            (self.sum - t) + v
        } else {
            (v - t) + self.sum
        };
        self.correction = checked(self.correction + e)?;
        self.sum = t;
        Ok(())
    }

    fn total(&self) -> Result<f64, String> {
        checked(self.sum + self.correction)
    }
}

impl ReadPointLinear {
    pub fn validate(&self) -> Result<(), String> {
        if ![self.x_min, self.x_mean, self.x_max].into_iter().all(f64::is_finite)
            || self.x_min > self.x_mean || self.x_mean > self.x_max
            || self.intercept.is_empty() || self.intercept.len() != self.slope.len()
            || !self.intercept.iter().chain(&self.slope).all(|v| v.is_finite())
            || (self.x_min == self.x_max && self.slope.iter().any(|v| *v != 0.0))
        {
            return Err("malformed fitted read-point ridge".into());
        }
        Ok(())
    }

    /// Returns the prediction and an explicit clipped-feature indicator.
    pub fn predict(&self, feature: f64) -> Result<(Vec<f64>, bool), String> {
        self.validate()?;
        if !feature.is_finite() {
            return Err("read-point ridge feature must be finite".into());
        }
        let x = feature.clamp(self.x_min, self.x_max);
        let offset = checked(x - self.x_mean)?;
        let out = self.intercept.iter().zip(&self.slope)
            .map(|(&b, &m)| checked(m.mul_add(offset, b))).collect::<Result<Vec<_>, _>>()?;
        Ok((out, feature < self.x_min || feature > self.x_max))
    }
}

/// Regress each target on the same feature with fixed, positive ridge cost.
/// The cost is relative to normalized weights (equal groups sum to one).
pub fn fit_read_point_ridge(
    rows: &[ReadPointTrainRow],
    lambda: f64,
) -> Result<ReadPointLinear, String> {
    let dimensions = rows.first().map_or(0, |r| r.targets.len());
    if dimensions == 0 || !lambda.is_finite() || lambda <= 0.0 {
        return Err("read-point training requires targets and finite positive ridge cost".into());
    }
    let mut groups = BTreeMap::<&str, Vec<&ReadPointTrainRow>>::new();
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    for r in rows {
        if r.group.trim().is_empty() || !r.feature.is_finite() || r.targets.len() != dimensions
            || !r.targets.iter().all(|v| v.is_finite())
        {
            return Err("invalid read-point training group, feature, or target vector".into());
        }
        x_min = x_min.min(r.feature);
        x_max = x_max.max(r.feature);
        groups.entry(&r.group).or_default().push(r);
    }
    let group_weight = 1.0 / groups.len() as f64;
    let weighted = groups.values().flat_map(|members| {
        let w = group_weight / members.len() as f64;
        members.iter().map(move |&r| (w, r))
    });
    let mut x_sum = Sum::default();
    let mut y_sums = vec![Sum::default(); dimensions];
    for (w, r) in weighted.clone() {
        x_sum.add(w * r.feature)?;
        for (ys, &y) in y_sums.iter_mut().zip(&r.targets) {
            ys.add(w*y)?;
        }
    }
    // A floating-point weighted sum can escape its closed convex range by
    // rounding at a constant/boundary feature; the mathematical mean cannot.
    let x_mean = x_sum.total()?.clamp(x_min, x_max);
    let intercept = y_sums.iter().map(Sum::total).collect::<Result<Vec<_>, _>>()?;
    let mut variance = Sum::default();
    let mut covariances = vec![Sum::default(); dimensions];
    for (w, r) in weighted {
        let dx = checked(r.feature - x_mean)?;
        if dx == 0.0 {
            continue;
        }
        // Apply sqrt(w) to each factor to reduce unnecessary overflow while
        // preserving the normalized weighted variance/covariance.
        let ww = w.sqrt();
        let wx = ww*dx;
        variance.add(checked(wx*wx)?)?;
        for ((c, &y), &mean) in covariances.iter_mut().zip(&r.targets).zip(&intercept) {
            let wy = checked(ww*checked(y - mean)?)?;
            c.add(checked(wx*wy)?)?;
        }
    }
    let denominator = checked(variance.total()? + lambda)?;
    let slope = covariances.iter().map(|s| checked(s.total()? / denominator))
        .collect::<Result<Vec<_>, _>>()?;
    let model = ReadPointLinear { x_mean, x_min, x_max, intercept, slope };
    model.validate()?;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(group: &str, feature: f64, a: f64, b: f64) -> ReadPointTrainRow {
        ReadPointTrainRow { group: group.into(), feature, targets: vec![a, b] }
    }

    fn close(value: f64, want: f64) {
        assert!((value-want).abs() < 1e-12, "{value} versus {want}");
    }

    #[test]
    fn normalized_groups_not_row_count_and_signed_multi_outputs() {
        let mut rows = vec![row("one", -1.0, 1.0, 3.0); 70];
        rows.push(row("two", 1.0, 5.0, -5.0));
        let m = fit_read_point_ridge(&rows, 1.0).unwrap();
        close(m.x_mean, 0.0);
        assert_eq!((m.x_min, m.x_max), (-1.0, 1.0));
        for (a, b) in m.intercept.into_iter().zip([3.0, -1.0]) {
            close(a, b);
        }
        for (a, b) in m.slope.into_iter().zip([1.0, -2.0]) {
            close(a, b);
        }
    }

    #[test]
    fn averages_within_each_group_and_clips_only_unsupported_features() {
        let rows = [row("a", 0.0, 0.0, 1.0), row("a", 2.0, 2.0, 3.0), row("b", 4.0, 4.0, 5.0)];
        let m = fit_read_point_ridge(&rows, 1.0).unwrap();
        close(m.x_mean, 2.5);
        close(m.slope[0], 2.75/3.75);
        let (p, clipped) = m.predict(20.0).unwrap();
        assert!(clipped);
        assert_eq!(p, m.predict(4.0).unwrap().0);
        assert!(!m.predict(4.0).unwrap().1);
        assert!(m.predict(-1.0).unwrap().1);
    }

    #[test]
    fn constant_feature_never_invents_extrapolation() {
        let m = fit_read_point_ridge(&[row("a", 0.3, -2.0, -1.0), row("b", 0.3, 4.0, 3.0)], 0.1).unwrap();
        assert_eq!(m.x_mean, 0.3);
        assert_eq!(m.slope, vec![0.0, 0.0]);
        assert_eq!(m.predict(0.5).unwrap(), (vec![1.0, 1.0], true));
        assert!(m.predict(f64::NAN).is_err());
    }

    #[test]
    fn rejects_malformed_inputs_and_overflow() {
        let mut r = row("a", 0.0, 0.0, 0.0);
        assert!(fit_read_point_ridge(&[], 1.0).is_err());
        assert!(fit_read_point_ridge(std::slice::from_ref(&r), 0.0).is_err());
        assert!(fit_read_point_ridge(std::slice::from_ref(&r), f64::INFINITY).is_err());
        r.targets.clear();
        assert!(fit_read_point_ridge(&[r], 0.1).is_err());
        assert!(fit_read_point_ridge(&[row(" ", 0.0, 0.0, 0.0)], 0.1).is_err());
        assert!(fit_read_point_ridge(&[row("a", -1e200, 0.0, 0.0), row("b", 1e200, 0.0, 0.0)], 0.1).is_err());
        let m = ReadPointLinear { x_mean: 0.0, x_min: -2.0, x_max: 2.0, intercept: vec![0.0], slope: vec![f64::MAX] };
        assert!(m.predict(2.0).is_err());
        assert!(ReadPointLinear { x_min: 0.0, x_max: 0.0, ..m }.validate().is_err());
    }
}
