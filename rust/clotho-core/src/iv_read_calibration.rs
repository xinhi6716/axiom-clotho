//! Simultaneous read-quantity calibration using whole physical groups.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub struct ReadResidualRow {
    pub group: String,
    pub point: Vec<f64>,
    pub observed: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReadRadius {
    pub group_count: usize,
    pub rank: usize,
    /// Absent when the finite-sample rank exceeds the calibration roster.
    pub radius: Option<f64>,
}

fn validate_values(values: &[f64], scales: &[f64]) -> Result<(), String> {
    if scales.is_empty() || scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err("read scales must be nonempty, finite and positive".into());
    }
    if values.len() != scales.len() || values.iter().any(|x| !x.is_finite()) {
        return Err("read values must match scale dimensions and be finite".into());
    }
    Ok(())
}

/// Use one maximum score per group, not one vote per coordinate or repeat.
/// Scales must be fixed without using the calibration outcomes.
pub fn fit_read_radius(
    rows: &[ReadResidualRow],
    scales: &[f64],
    alpha: [u64; 2],
) -> Result<ReadRadius, String> {
    validate_values(scales, scales)?;
    let mut maxima = BTreeMap::<&str, f64>::new();
    for row in rows {
        if row.group.trim().is_empty() {
            return Err("read calibration group must not be blank".into());
        }
        validate_values(&row.point, scales)?;
        validate_values(&row.observed, scales)?;
        let mut score: f64 = 0.0;
        for ((point, observed), scale) in row.point.iter().zip(&row.observed).zip(scales) {
            let component = (observed - point).abs() / scale;
            if !component.is_finite() {
                return Err("read standardized residual overflow".into());
            }
            score = score.max(component);
        }
        let maximum = maxima.entry(row.group.as_str()).or_default();
        *maximum = maximum.max(score);
    }
    let groups: Vec<_> = maxima.into_iter()
        .map(|(group, score)| crate::iv_tube_rank::GroupScore {
            group_id: group.to_owned(), scores: vec![Some(score)],
        }).collect();
    let out = crate::iv_tube_rank::calibrate_tube(&groups, alpha[0], alpha[1])?;
    Ok(ReadRadius { group_count: out.total_groups, rank: out.rank, radius: out.radius })

}

/// Project the same group-calibrated radius onto every read component.
pub fn read_bounds(
    point: &[f64],
    scales: &[f64],
    radius: &ReadRadius,
) -> Result<Option<(Vec<f64>, Vec<f64>)>, String> {
    validate_values(point, scales)?;
    if radius.rank == 0
        || radius.rank > radius.group_count.saturating_add(1)
        || (radius.rank <= radius.group_count) != radius.radius.is_some()
    {
        return Err("read radius does not match calibration rank".into());
    }
    let Some(q) = radius.radius else {
        return Ok(None);
    };
    if !q.is_finite() || q < 0.0 {
        return Err("read radius must be finite and nonnegative".into());
    }

    let mut lower = Vec::with_capacity(point.len());
    let mut upper = Vec::with_capacity(point.len());
    for (center, scale) in point.iter().zip(scales) {
        let delta = q * scale;
        let (lo, hi) = (center - delta, center + delta);
        if !lo.is_finite() || !hi.is_finite() {
            return Err("read interval overflow".into());
        }
        lower.push(lo);
        upper.push(hi);
    }
    Ok(Some((lower, upper)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(group: &str, gap: f64, power: f64) -> ReadResidualRow {
        ReadResidualRow {
            group: group.into(),
            point: vec![0.0, 0.0],
            observed: vec![gap, power],
        }
    }

    #[test]
    fn group_maxima_equal_weight_and_components_share_one_rank() {
        let low = row("A", 1.0, 1.0);
        let mut rows = vec![low.clone(); 200];
        rows.push(row("A", 0.0, -4.0));
        rows.push(row("B", -8.0, 1.0));
        rows.push(row(" A", 0.0, 10.0));
        let scales = [2.0, 1.0];
        let q = fit_read_radius(&rows, &scales, [1, 2]).unwrap();
        assert_eq!(q, ReadRadius { group_count: 3, rank: 2, radius: Some(4.0) });
        rows.reverse();
        assert_eq!(fit_read_radius(&rows, &scales, [1, 2]).unwrap(), q);
        assert_eq!(read_bounds(&[1.0, -5.0], &scales, &q).unwrap(), Some((vec![-7.0,-9.0],vec![9.0,-1.0])));
    }

    #[test]
    fn small_group_support_preserves_absent_bound() {
        let rows = [row("a", 0.0, 0.0), row("a", 1.0, 2.0)];
        let q = fit_read_radius(&rows, &[1.0, 1.0], [1, 10]).unwrap();
        assert_eq!(q, ReadRadius { group_count: 1, rank: 2, radius: None });
        assert_eq!(read_bounds(&[0.0, 0.0], &[1.0, 1.0], &q).unwrap(), None);
        assert!(fit_read_radius(&[], &[1.0], [1, 10]).is_err());
    }

    #[test]
    fn malformed_and_overflow_inputs_fail_closed() {
        for alpha in [[1, 0], [0, 1], [1, 1]] {
            assert!(fit_read_radius(&[], &[1.0], alpha).is_err());
        }
        assert!(fit_read_radius(&[], &[0.0], [1, 5]).is_err());
        assert!(fit_read_radius(&[row(" ", 0.0, 0.0)], &[1.0, 1.0], [1, 5]).is_err());
        assert!(fit_read_radius(&[row("a", 0.0, 0.0)], &[1.0], [1, 5]).is_err());
        assert!(fit_read_radius(&[row("a", f64::NAN, 0.0)], &[1.0, 1.0], [1, 5]).is_err());
        assert!(fit_read_radius(&[row("a", f64::MAX, 0.0)], &[0.5, 1.0], [1, 5]).is_err());
        for radius in [
            ReadRadius { group_count: 2, rank: 0, radius: Some(1.0) },
            ReadRadius { group_count: 2, rank: 2, radius: None },
            ReadRadius { group_count: 2, rank: 4, radius: None },
            ReadRadius { group_count: 2, rank: 3, radius: Some(1.0) },
            ReadRadius { group_count: 2, rank: 2, radius: Some(f64::MAX) },
        ] {
            assert!(read_bounds(&[1.0], &[2.0], &radius).is_err());
        }
    }
}
