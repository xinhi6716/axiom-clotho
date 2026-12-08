//! First acquired threshold hit under one positive scale shared by a sweep.
//!
//! Knots are in acquisition order, not sorted by current or voltage. The
//! threshold is positive, so nonpositive currents cannot hit. Ratio bounds
//! use exact comparisons of the provided binary64 operands.
use crate::iv_shared_scale_ratio::ScaleRatio;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirstScaleCell {
    pub lower: ScaleRatio,
    pub upper: ScaleRatio,
    pub lower_closed: bool,
    pub upper_closed: bool,
    /// Zero-based index, or None when the complete sweep never attains threshold.
    pub event: Option<usize>,
}

fn validate(
    currents: &[f64],
    threshold: f64,
    factor: [f64; 2],
) -> Result<[ScaleRatio; 2], String> {
    if currents.is_empty() || currents.iter().any(|x| !x.is_finite()) {
        return Err("Expected a complete nonempty finite acquired sweep".into());
    }
    if !threshold.is_finite() || threshold <= 0.0 {
        return Err("First-hit threshold must be finite and positive".into());
    }
    let lower = ScaleRatio::new(factor[0], 1.0)?;
    let upper = ScaleRatio::new(factor[1], 1.0)?;
    if lower > upper {
        return Err("Shared scale interval must be ordered".into());
    }
    Ok([lower, upper])
}

/// Partition the declared closed scale interval into exact first-hit cells.
/// Every record threshold is left-closed since equality counts as a hit.
pub fn first_scale_cells(
    currents: &[f64],
    threshold: f64,
    factor: [f64; 2],
) -> Result<Vec<FirstScaleCell>, String> {
    let [lo, hi] = validate(currents, threshold, factor)?;
    let mut cells = Vec::new();
    let mut record = 0.0;
    let mut right = hi;
    let mut right_closed = true;
    for (i, &current) in currents.iter().enumerate() {
        if current <= record {
            continue;
        }
        record = current;
        let cut = ScaleRatio::new(threshold, current)?;
        if cut > right || (cut == right && !right_closed) {
            continue;
        }
        cells.push(FirstScaleCell {
            lower: lo.max(cut),
            upper: right,
            lower_closed: true,
            upper_closed: right_closed,
            event: Some(i),
        });
        if cut <= lo {
            cells.reverse();
            return Ok(cells);
        }
        right = cut;
        right_closed = false;
    }
    cells.push(FirstScaleCell {
        lower: lo,
        upper: right,
        lower_closed: true,
        upper_closed: right_closed,
        event: None,
    });
    cells.reverse();
    Ok(cells)
}

/// Cartesian baseline: each acquired knot independently selects a positive
/// factor in the same closed interval. Returned slots follow acquisition order,
/// and the possible never outcome (if any) is last.
pub fn independent_first_support(
    currents: &[f64],
    threshold: f64,
    factor: [f64; 2],
) -> Result<Vec<Option<usize>>, String> {
    let [lo, hi] = validate(currents, threshold, factor)?;
    let mut support = Vec::new();
    for (i, &current) in currents.iter().enumerate() {
        if current <= 0.0 {
            continue;
        }
        let cut = ScaleRatio::new(threshold, current)?;
        if cut <= hi {
            support.push(Some(i));
        }
        if cut <= lo {
            return Ok(support);
        }
    }
    support.push(None);
    Ok(support)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descending_strict_records_yield_ascending_cells() {
        let scale = [1.0, 3.0];
        let a = [2.0, 2.0, 5.0, -1.0];
        let c = first_scale_cells(&a, 6.0, scale).unwrap();
        assert_eq!(c.iter().map(|x| x.event).collect::<Vec<_>>(), [None, Some(2), Some(0)]);
        assert_eq!(c[0].upper, ScaleRatio::new(6.0, 5.0).unwrap());
        assert_eq!(c[0].upper, c[1].lower);
        assert_eq!(c[1].upper, c[2].lower);
        assert_eq!(c[2].lower, c[2].upper);
        assert!(c[2].lower_closed && c[2].upper_closed);
        assert!(!c[0].upper_closed && !c[1].upper_closed);
        assert_eq!(independent_first_support(&a, 6.0, scale).unwrap(), [Some(0), Some(1), Some(2), None]);
    }

    #[test]
    fn single_factor_endpoint_is_attainment_even_if_rounded_arithmetic_lies() {
        let c = first_scale_cells(&[0., 2., 2.], 6., [3., 3.]).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].event, Some(1));
        assert!(c[0].lower_closed && c[0].upper_closed);
        let tiny = f64::from_bits(1);
        let c = first_scale_cells(&[-tiny, tiny], tiny, [tiny, tiny]).unwrap();
        assert_eq!(c[0].event, None);
    }

    #[test]
    fn never_and_invalid_inputs() {
        let a = [-1.0, -0.0, 0.0];
        let c = first_scale_cells(&a, 6.0, [1.0, 3.0]).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].event, None);
        assert_eq!(independent_first_support(&a, 6.0, [1., 3.]).unwrap(), [None]);
        assert!(first_scale_cells(&[], 6., [1., 3.]).is_err());
        assert!(first_scale_cells(&[f64::NAN], 6., [1., 3.]).is_err());
        assert!(first_scale_cells(&[1.], 0., [1., 3.]).is_err());
        assert!(independent_first_support(&a, 6., [3., 1.]).is_err());
        assert!(independent_first_support(&a, 6., [0., 3.]).is_err());
    }
}
