//! Two invertible coordinates for a pair of signed branch currents.
//!
//! The midpoint/contrast representation ties the predicted gap to the
//! predicted branch currents. It does not assign a physical state to either
//! branch. Forward and inverse transforms use binary64 with ordinary
//! rounding; a small branch formed by cancellation can lose relative digits.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadCoordinates {
    /// One transformed value per branch, ordered outward then return.
    Branches,
    /// Transformed midpoint and signed return-minus-outward contrast.
    MidGap,
}

fn scale_ok(scale: f64) -> Result<(), String> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err("read coordinate scale must be finite and positive".into());
    }
    Ok(())
}

fn encode(current: f64, scale: f64) -> Result<f64, String> {
    if !current.is_finite() {
        return Err("unrepresentable read current coordinate".into());
    }
    if current != 0.0 && current / scale == 0.0 {
        return Err("read coordinate underflow".into());
    }
    // Share the same overflow-safe asinh arithmetic as the I–V tube.
    crate::iv_current_envelope::signed_residual(0.0, current, scale)
}

fn decode(z: f64, scale: f64) -> Result<f64, String> {
    if !z.is_finite() {
        return Err("read coordinate must be finite".into());
    }
    let out = if z.abs() < 700.0 {
        scale * z.sinh()
    } else {
        // At this magnitude exp(-|z|)/2 is negligible. Combining the
        // scale in log space avoids overflowing sinh before rescaling.
        (z.abs() + scale.ln() - std::f64::consts::LN_2)
            .exp()
            .copysign(z)
    };
    if !out.is_finite() || (z != 0.0 && out == 0.0) {
        return Err("unrepresentable decoded read current".into());
    }
    Ok(out)
}

pub fn encode_pair(
    up_ua: f64,
    down_ua: f64,
    scale_ua: f64,
    mode: ReadCoordinates,
) -> Result<[f64; 2], String> {
    scale_ok(scale_ua)?;
    if !up_ua.is_finite() || !down_ua.is_finite() {
        return Err("branch currents must be finite".into());
    }
    let [a, b] = match mode {
        ReadCoordinates::Branches => [up_ua, down_ua],
        ReadCoordinates::MidGap => [crate::preprocessing::midpoint(up_ua, down_ua), down_ua - up_ua],
    };
    Ok([encode(a, scale_ua)?, encode(b, scale_ua)?])
}

/// Decode both currents; derive powers and signed gap from this pair rather
/// than carrying inconsistent forecasts for the three quantities.
pub fn decode_pair(
    encoded: [f64; 2],
    scale_ua: f64,
    mode: ReadCoordinates,
) -> Result<[f64; 2], String> {
    scale_ok(scale_ua)?;
    let [a, b] = [decode(encoded[0], scale_ua)?, decode(encoded[1], scale_ua)?];
    let result = match mode {
        ReadCoordinates::Branches => [a, b],
        ReadCoordinates::MidGap => [a - 0.5 * b, a + 0.5 * b],
    };
    if result.iter().any(|v| !v.is_finite()) {
        return Err("decoded branch current overflowed".into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midgap_has_ordered_signed_contrast_and_reconstructs() {
        let z = encode_pair(4.0, -2.0, 2.0, ReadCoordinates::MidGap).unwrap();
        assert_eq!(z, [0.5_f64.asinh(), (-3.0_f64).asinh()]);
        let [u, d] = decode_pair(z, 2.0, ReadCoordinates::MidGap).unwrap();
        assert!((u - 4.0).abs() < 2e-15 && (d + 2.0).abs() < 2e-15);
        assert!((d - u + 6.0).abs() < 2e-15);
    }

    #[test]
    fn roundtrip_table_at_normal_scales() {
        for mode in [ReadCoordinates::Branches, ReadCoordinates::MidGap] {
            for u in [-1000.0_f64, -0.25, 0.0, 0.25, 1000.0] {
                for d in [-1000.0_f64, -0.25, 0.0, 0.25, 1000.0] {
                    for scale in [0.001, 1.0, 100.0] {
                        let z = encode_pair(u, d, scale, mode).unwrap();
                        let p = decode_pair(z, scale, mode).unwrap();
                        let magnitude = u.abs().max(d.abs()).max(1.0);
                        assert!((p[0] - u).abs() <= 6e-15 * magnitude);
                        assert!((p[1] - d).abs() <= 6e-15 * magnitude);
                    }
                }
            }
        }
    }

    #[test]
    fn very_small_scale_does_not_force_intermediate_sinh_overflow() {
        let x = 1e100;
        let s = 1e-300;
        let z = encode_pair(x, -x, s, ReadCoordinates::Branches).unwrap();
        assert!(z[0] > 710.0 && z[1] < -710.0);
        let p = decode_pair(z, s, ReadCoordinates::Branches).unwrap();
        assert!((p[0] / x - 1.0).abs() < 2e-13);
        assert!((p[1] / x + 1.0).abs() < 2e-13);
    }

    #[test]
    fn midpoint_avoids_sum_overflow_and_bad_inputs_fail() {
        let z = encode_pair(1e308, 1e308, 1e308, ReadCoordinates::MidGap).unwrap();
        assert_eq!(z, [1.0_f64.asinh(), 0.0]);
        assert!(encode_pair(-1e308, 1e308, 1.0, ReadCoordinates::MidGap).is_err());
        assert!(decode_pair([f64::INFINITY, 1.0], 1.0, ReadCoordinates::Branches).is_err());
        assert!(decode_pair([2000.0, 1.0], 1.0, ReadCoordinates::Branches).is_err());
        assert!(encode_pair(1.0, 1.0, f64::NAN, ReadCoordinates::Branches).is_err());
        assert!(encode_pair(f64::from_bits(1), 0.0, f64::MAX, ReadCoordinates::Branches).is_err());
        assert!(encode_pair(f64::NAN, 1.0, 1.0, ReadCoordinates::Branches).is_err());
    }
}
