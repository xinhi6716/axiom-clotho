//! Fixed power-law geometry transport in physical, signed current units.
//!
//! Geometry assignments are declared by the caller; diameter is not proof of
//! a device mechanism. Each group contributes equal mass to the reference
//! current median; replicate rows only divide that group's mass.

use crate::iv_read_point_median::read_coordinate_medians;
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub struct GeometryTrainRow {
    pub group: String,
    pub diameter_um: f64,
    pub current_a: Vec<f64>,
}

/// Evaluate (target_um / reference_um)^exponent. Both diameters are positive
/// finite values in µm. Reject a non-representable nonzero multiplier, rather
/// than silently changing the extrapolation to zero or infinity.
pub fn diameter_multiplier(
    target_um: f64,
    reference_um: f64,
    exponent: f64,
) -> Result<f64, String> {
    if !target_um.is_finite()
        || !reference_um.is_finite()
        || target_um <= 0.0
        || reference_um <= 0.0
        || !(0.0..=2.0).contains(&exponent)
    {
        return Err("Expected positive finite diameters and an exponent in [0,2]".into());
    }
    if exponent == 0.0 || target_um == reference_um {
        return Ok(1.0);
    }
    let ratio = target_um / reference_um;
    let value = if ratio.is_normal() {
        match exponent {
            1.0 => ratio,
            2.0 => ratio * ratio,
            _ => ratio.powf(exponent),
        }
    } else {
        // The ratio can itself overflow or underflow even when an exponent
        // below one makes the final multiplier representable.
        ((target_um.ln() - reference_um.ln()) * exponent).exp()
    };
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err("Geometry multiplier overflow or underflow".into())
    }
}

fn scale_currents(current_a: &[f64], multiplier: f64) -> Result<Vec<f64>, String> {
    if current_a.is_empty() {
        return Err("Expected at least one current coordinate".into());
    }
    current_a
        .iter()
        .map(|&current| {
            let scaled = current * multiplier;
            if !scaled.is_finite() || (current != 0.0 && scaled == 0.0) {
                Err("Nonfinite current or geometry-scaled current overflow/underflow".into())
            } else {
                Ok(scaled)
            }
        })
        .collect()
}

/// Fit a vector of reference currents on the supplied exact coordinate order.
pub fn fit_geometry_current(
    rows: &[GeometryTrainRow],
    reference_um: f64,
    exponent: f64,
) -> Result<Vec<f64>, String> {
    diameter_multiplier(reference_um, reference_um, exponent)?;
    let mut sizes = BTreeMap::<&str, f64>::new();
    let mut normalized = Vec::with_capacity(rows.len());
    for row in rows {
        let multiplier = diameter_multiplier(reference_um, row.diameter_um, exponent)?;
        if sizes
            .insert(&row.group, row.diameter_um)
            .is_some_and(|old| old != row.diameter_um)
        {
            return Err("A declared group cannot have multiple diameters".into());
        }
        normalized.push((row.group.clone(), scale_currents(&row.current_a, multiplier)?));
    }
    read_coordinate_medians(&normalized)
}

/// Transport already-fitted reference currents, without access to fit rows.
pub fn predict_geometry_current(
    reference_current_a: &[f64],
    reference_um: f64,
    target_um: f64,
    exponent: f64,
) -> Result<Vec<f64>, String> {
    scale_currents(
        reference_current_a,
        diameter_multiplier(target_um, reference_um, exponent)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(group: &str, diameter_um: f64, x: f64) -> GeometryTrainRow {
        GeometryTrainRow { group: group.into(), diameter_um, current_a: vec![x, -x, -0.0] }
    }

    #[test]
    fn area_transport_preserves_signed_shape_and_zero() {
        let rows = [row("a", 25.0, 2.0), row("b", 50.0, 8.0), row("c", 100.0, 32.0)];
        let anchor = fit_geometry_current(&rows, 50.0, 2.0).unwrap();
        assert_eq!(anchor, vec![8.0, -8.0, -0.0]);
        let p = predict_geometry_current(&anchor, 50.0, 75.0, 2.0).unwrap();
        assert_eq!(p, vec![18.0, -18.0, -0.0]);
        assert!(p[2].is_sign_negative());
        assert_eq!(predict_geometry_current(&anchor, 50.0, 75.0, 1.0).unwrap(), vec![12.0, -12.0, -0.0]);
        assert_eq!(predict_geometry_current(&anchor, 50.0, 75.0, 0.0).unwrap(), anchor);
    }

    #[test]
    fn repeats_do_not_change_group_vote() {
        let mut rows = vec![row("a", 25.0, 1.0); 90];
        rows.extend([row("b", 50.0, 6.0), row("c", 100.0, 9.0)]);
        assert_eq!(fit_geometry_current(&rows, 50.0, 0.0).unwrap(), vec![6.0, -6.0, -0.0]);
        assert!(fit_geometry_current(&[row("a", 25.0, 1.0), row("a", 50.0, 2.0)], 50.0, 1.0).is_err());
    }

    #[test]
    fn validates_and_rejects_zero_or_infinite_nonzero_products() {
        for diameter in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(diameter_multiplier(diameter, 1.0, 0.0).is_err());
            assert!(diameter_multiplier(1.0, diameter, 0.0).is_err());
        }
        for p in [-0.1, 2.1, f64::NAN, f64::INFINITY] {
            assert!(diameter_multiplier(1.0, 1.0, p).is_err());
        }
        assert!(diameter_multiplier(1e300, 1e-300, 1.0).is_err());
        assert!(diameter_multiplier(1e-300, 1e300, 1.0).is_err());
        assert!(predict_geometry_current(&[f64::MAX], 1.0, 2.0, 1.0).is_err());
        assert!(predict_geometry_current(&[f64::from_bits(1)], 2.0, 1.0, 2.0).is_err());
        assert!(predict_geometry_current(&[f64::NAN], 1.0, 1.0, 1.0).is_err());
        assert!(predict_geometry_current(&[], 1.0, 1.0, 0.0).is_err());
        assert!(fit_geometry_current(&[], 1.0, 0.0).is_err());
    }

    #[test]
    fn sublinear_power_can_recover_from_an_unrepresentable_ratio() {
        let p = diameter_multiplier(1e250, 1e-250, 0.5).unwrap();
        let q = diameter_multiplier(1e-250, 1e250, 0.5).unwrap();
        assert!((p / 1e250 - 1.0).abs() < 1e-12);
        assert!((q / 1e-250 - 1.0).abs() < 1e-12);
    }
}
