//! Conditional first-acquired-hit feasibility with one shared positive scale.
//!
//! The effective bounds are exact supplied binary64 thresholds: a knot can
//! hit if its scaled current is at least the lower threshold and can miss
//! if it is strictly below the upper threshold. Choices inside this overlap
//! are independent across knots, conditional on the scale. The resulting
//! cells are sensitivity sets, not a partition or a confidence statement.
use crate::{iv_shared_scale_first::FirstScaleCell, iv_shared_scale_ratio::ScaleRatio};

fn validate(
    currents: &[f64],
    effective: [f64; 2],
    factor: [f64; 2],
) -> Result<[ScaleRatio; 2], String> {
    if currents.is_empty() || currents.iter().any(|i| !i.is_finite()) {
        return Err("Expected a complete nonempty finite acquired sweep".into());
    }
    if effective.iter().any(|t| !t.is_finite() || *t <= 0.0) || effective[0] > effective[1] {
        return Err("Effective thresholds must be finite, positive and ordered".into());
    }
    let lo = ScaleRatio::new(factor[0], 1.0)?;
    let hi = ScaleRatio::new(factor[1], 1.0)?;
    if lo > hi {
        return Err("Scale interval must be ordered".into());
    }
    Ok([lo, hi])
}

/// Return one feasible interval per first-hit outcome, in acquisition order,
/// with a possible never outcome last. Different outcomes may overlap.
pub fn scale_band_first(
    currents: &[f64],
    effective: [f64; 2],
    factor: [f64; 2],
) -> Result<Vec<FirstScaleCell>, String> {
    let [lo, hi] = validate(currents, effective, factor)?;
    let mut cells = Vec::new();
    let mut upper = hi;
    let mut upper_closed = true;
    for (j, &current) in currents.iter().enumerate() {
        if current <= 0.0 {
            continue;
        }
        let lower = lo.max(ScaleRatio::new(effective[0], current)?);
        if lower < upper || (lower == upper && upper_closed) {
            cells.push(FirstScaleCell {
                lower,
                upper,
                lower_closed: true,
                upper_closed,
                event: Some(j),
            });
        }
        // All subsequent outcomes require this acquired knot to miss.
        let miss_cut = ScaleRatio::new(effective[1], current)?;
        if miss_cut <= lo {
            return Ok(cells);
        }
        if miss_cut <= upper {
            upper = miss_cut;
            upper_closed = false;
        }
    }
    cells.push(FirstScaleCell {
        lower: lo,
        upper,
        lower_closed: true,
        upper_closed,
        event: None,
    });
    Ok(cells)
}

/// Relaxation: independently choose a scale for every knot while retaining
/// the same effective threshold bounds. Output follows acquisition order.
pub fn independent_band_first(
    currents: &[f64],
    effective: [f64; 2],
    factor: [f64; 2],
) -> Result<Vec<Option<usize>>, String> {
    let [lo, hi] = validate(currents, effective, factor)?;
    let mut out = Vec::new();
    for (j, &current) in currents.iter().enumerate() {
        if current <= 0.0 {
            continue;
        }
        if ScaleRatio::new(effective[0], current)? <= hi {
            out.push(Some(j));
        }
        if ScaleRatio::new(effective[1], current)? <= lo {
            return Ok(out);
        }
    }
    out.push(None);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_shared_scale_first::{first_scale_cells, independent_first_support};

    #[test]
    fn band_can_overlap_without_erasing_open_upper_ties() {
        let a = [-1.0, 5.0, 5.0, 4.0];
        let f = [1., 2.];
        let c = scale_band_first(&a, [8., 10.], f).unwrap();
        assert_eq!(c.iter().map(|x| x.event).collect::<Vec<_>>(), [Some(1), Some(2), None]);
        assert_eq!(c[0].lower, ScaleRatio::new(8., 5.).unwrap());
        assert_eq!(c[0].upper, c[1].upper);
        assert!(c[0].upper_closed);
        assert!(!c[1].upper_closed);
        assert!(!c[2].upper_closed);
        assert_eq!(independent_band_first(&a, [8., 10.], f).unwrap(), [Some(1), Some(2), Some(3), None]);
    }

    #[test]
    fn equality_at_singleton_is_hit_and_cannot_miss() {
        let a = [-0., 1., 2., 4.];
        assert_eq!(scale_band_first(&a, [1., 2.], [2., 2.]).unwrap()
            .iter().map(|c| c.event).collect::<Vec<_>>(), [Some(1)]);
        assert_eq!(independent_band_first(&a, [1., 2.], [2., 2.]).unwrap(), [Some(1)]);
        assert_eq!(scale_band_first(&[1.], [1., 2.], [1., 1.]).unwrap()
            .iter().map(|c| c.event).collect::<Vec<_>>(), [Some(0), None]);
    }

    #[test]
    fn zero_width_matches_the_exact_legacy_support_and_cells() {
        let values = [-1.0, -0.0, f64::from_bits(1), 1., 2., 3., f64::MAX];
        for &a in &values {
            for &b in &values {
                for &c in &values {
                    let curve = [a, b, c];
                    for t in [1., 2., f64::MAX] {
                        for f in [[1., 1.], [1., 2.], [f64::from_bits(1), f64::MAX]] {
                            let expected: Vec<_> = first_scale_cells(&curve, t, f).unwrap().into_iter().rev().collect();
                            assert_eq!(scale_band_first(&curve, [t,t], f).unwrap(), expected);
                            assert_eq!(independent_band_first(&curve, [t,t], f).unwrap(),
                                independent_first_support(&curve, t, f).unwrap());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        for (y,t,f) in [
            (&[][..], [1.,2.], [1.,2.]),
            (&[f64::NAN], [1.,2.], [1.,2.]),
            (&[1.], [0.,1.], [1.,2.]),
            (&[1.], [2.,1.], [1.,2.]),
            (&[1.], [1.,2.], [0.,2.]),
            (&[1.], [1.,2.], [2.,1.]),
        ] {
            assert!(scale_band_first(y,t,f).is_err());
            assert!(independent_band_first(y,t,f).is_err());
        }
    }
}
