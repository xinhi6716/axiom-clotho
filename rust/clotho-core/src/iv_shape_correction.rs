//! Bounded asinh-space corrections to already fitted signed current forecasts.
//! An absent knot remains absent. Output sign is not a switching diagnosis.

const LIMIT: usize = 200_000;
const MAX_WIDTH: usize = 128;
const LN2: f64 = std::f64::consts::LN_2;

// Decompose a strictly positive, finite binary64 into m * 2^e with .5 <= m < 1.
fn frexp(x: f64) -> (f64, i32) {
    const FRAC: u64 = (1 << 52) - 1;
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 2047) as i32;
    if biased == 0 {
        let (m, e) = frexp(x * ((1_u64 << 54) as f64));
        return (m, e - 54);
    }
    (f64::from_bits((bits & FRAC) | (1022_u64 << 52)), biased - 1022)
}

fn asinh_scaled(current: f64, scale: f64) -> f64 {
    let ratio = current / scale;
    if ratio.is_finite() {
        let z = ratio.asinh();
        if z.is_finite() { return z; }
    }
    // Rust 1.70 can overflow inside asinh even when the ratio itself is
    // finite. Reuse the same log-domain expansion as for ratio overflow.
    let (m, e) = frexp(current.abs());
    let (m_scale, e_scale) = frexp(scale);
    ((m / m_scale).ln() + f64::from(e - e_scale + 1) * LN2).copysign(current)
}

fn step_toward(x: f64, y: f64) -> f64 {
    if x == y {
        return y;
    }
    if x == 0.0 {
        return f64::from_bits(1).copysign(y);
    }
    let bits = x.to_bits();
    f64::from_bits(if (x < y) == (x > 0.0) { bits + 1 } else { bits - 1 })
}

fn sinh_scaled(z: f64, scale: f64) -> f64 {
    let x = z.abs();
    if x < 700.0 {
        return scale * z.sinh();
    }
    if x > 1600.0 || !x.is_finite() {
        return f64::INFINITY.copysign(z);
    }
    // The negligible exp(-x) term is below binary64 resolution here. Normalize
    // the exponential factor before scaling by the full signed exponent.
    let whole = (x / LN2) as i32;
    let frac = x - f64::from(whole) * LN2;
    let (m, e) = frexp(scale);
    let (f, extra) = frexp(m * frac.exp());
    let power = e + whole - 1 + extra;
    let a = if power > 1024 {
        f64::INFINITY
    } else if power == 1024 {
        (f * 2.0) * 2.0_f64.powi(1023)
    } else if power >= -1022 {
        f * 2.0_f64.powi(power)
    } else if power >= -1074 {
        (f * 2.0_f64.powi(power + 1022)) * f64::MIN_POSITIVE
    } else {
        0.0
    };
    a.copysign(z)
}

fn correct(base: f64, shift: f64, scale: f64, cap: f64) -> f64 {
    if shift == 0.0 {
        return base;
    }
    let origin = asinh_scaled(base, scale);
    let mut target = origin + shift;
    if target.is_finite() && (target - origin).abs() > cap {
        target = step_toward(target, origin);
    }
    if target == origin {
        return base;
    }
    let mut result = sinh_scaled(target, scale);
    if !result.is_finite() || (result == 0.0 && target != 0.0) {
        return base;
    }
    for _ in 0..4 {
        let realized = asinh_scaled(result, scale) - origin;
        if result == base || realized == 0.0 || (realized > 0.0) != (shift > 0.0) {
            break;
        }
        if realized.abs() <= cap {
            return result;
        }
        result = step_toward(result, base);
    }
    base
}

fn clipped_dot(row: &[f64], coeffs: &[f64], cap: f64) -> Option<f64> {
    let (mut sum, mut rem): (f64, f64) = (0.0, 0.0);
    for (&x, &y) in row.iter().zip(coeffs) {
        let p = x * y;
        let updated = sum + p;
        rem += if sum.abs() >= p.abs() {
            (sum - updated) + p
        } else {
            (p - updated) + sum
        };
        sum = updated;
    }
    let x = sum + rem;
    x.is_finite().then(|| x.clamp(-cap, cap))
}

/// Apply an already fitted correction to an aligned full signed grid.
/// Non-finite intermediate dot products roll back that knot. Unlike the
/// Python reference, this does not take an arbitrary-precision slow path.
/// The cap is checked after conversion back to current in binary64.
pub fn apply_shape_correction(
    baseline: &[Option<f64>], basis: &[Vec<f64>], coefficients: Option<&[f64]>,
    current_scale: f64, clip: f64,
) -> Result<Vec<Option<f64>>, String> {
    if !current_scale.is_finite() || current_scale <= 0.0 || !clip.is_finite() || clip < 0.0 {
        return Err("expected finite positive current scale and finite nonnegative clip".into());
    }
    if baseline.is_empty() || baseline.len() != basis.len() || baseline.len() > LIMIT {
        return Err("expected a matched nonempty bounded full grid".into());
    }
    let width = basis[0].len();
    if width == 0 || width > MAX_WIDTH ||
        coefficients.is_some_and(|c| c.len() != width || c.iter().any(|v| !v.is_finite())) {
        return Err("invalid coefficient or basis width or non-finite coefficients".into());
    }
    baseline.iter().zip(basis).map(|(&b, row)| {
        if row.len() != width || row.iter().any(|v| !v.is_finite()) ||
            b.is_some_and(|v| !v.is_finite()) {
            return Err("non-finite value or malformed aligned basis row".into());
        }
        match (b, coefficients) {
            (Some(v), Some(c)) if clip > 0.0 => {
                Ok(Some(clipped_dot(row, c, clip).map_or(v, |delta| correct(v, delta, current_scale, clip))))
            }
            _ => Ok(b),
        }
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_on_signed_currents_preserves_null_and_disabled_negative_zero() {
        let base = [Some(-3e-9), Some(3e-9), Some(-0.0), None];
        let rows = vec![vec![1.0]; 4];
        let out = apply_shape_correction(&base,&rows,Some(&[10.0]),1e-9,1.0).unwrap();
        assert_eq!(None, out[3]);
        for i in 0..3 {
            let a = asinh_scaled(base[i].unwrap(),1e-9);
            let b = asinh_scaled(out[i].unwrap(),1e-9);
            assert!(b > a && b - a <= 1.0);
        }
        let off = apply_shape_correction(&base,&rows,Some(&[10.0]),1e-9,-0.0).unwrap();
        assert_eq!(off[2].unwrap().to_bits(),(-0.0_f64).to_bits());
    }

    #[test]
    fn finite_extreme_ratio_can_still_move_toward_zero() {
        let out = apply_shape_correction(&[Some(2.0), Some(-2.0)], &[vec![-1.0], vec![1.0]],
            Some(&[0.25]), f64::MIN_POSITIVE, 0.5).unwrap();
        let expected = 2.0 * (-0.25_f64).exp();
        assert!((out[0].unwrap() - expected).abs() < 1e-12);
        assert_eq!(out[1], Some(-out[0].unwrap()));
    }

    #[test]
    fn enormous_ratios_remain_finite_and_overflowing_inverse_rolls_back() {
        let tiny = f64::from_bits(1);
        let v = asinh_scaled(1.0, tiny);
        assert!(v > 740.0 && v.is_finite());
        assert!((sinh_scaled(v,tiny)-1.0).abs() < 1e-12);
        let out = apply_shape_correction(&[Some(f64::MAX)],&[vec![1.0]],Some(&[1.0]),tiny,1.0).unwrap();
        assert_eq!(out,[Some(f64::MAX)]);
    }

    #[test]
    fn validates_missing_knots_and_fails_closed_on_intermediate_overflow() {
        assert!(apply_shape_correction(&[None], &[vec![f64::NAN]],None,1.0,1.0).is_err());
        assert!(apply_shape_correction(&[None], &[vec![1.0]],Some(&[]),1.0,1.0).is_err());
        let x = apply_shape_correction(&[Some(-0.0)], &[vec![2.0,2.0,1.0]],
                                       Some(&[f64::MAX,-f64::MAX,1.0]),1.0,1.0).unwrap();
        assert_eq!(x[0].unwrap().to_bits(),(-0.0_f64).to_bits());
    }
}
