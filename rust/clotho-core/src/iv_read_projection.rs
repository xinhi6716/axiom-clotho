//! Project a paired signed-current forecast and its Cartesian envelope to
//! branch contrast and electrical power at one positive read voltage.

/// Every array is ordered [down minus up (µA), up power (µW), down power (µW)].
/// Branch names describe the sweep direction, not a physical logic state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadProjection {
    pub point: [f64; 3],
    pub lower: [f64; 3],
    pub upper: [f64; 3],
}

fn scaled_sinh(x: f64, scale: f64) -> f64 {
    if x.abs() < 700.0 {
        scale * x.sinh()
    } else {
        // At this magnitude the omitted exp(-|x|)/2 term is below
        // floating-point precision relative to exp(|x|)/2. Scale first in
        // log space so raw sinh overflow need not discard a representable I.
        (x.abs() + scale.ln() - std::f64::consts::LN_2)
            .exp()
            .copysign(x)
    }
}

fn validate_current(point: f64, [lower, upper]: [f64; 2]) -> Result<(), String> {
    if [point, lower, upper].iter().any(|x| !x.is_finite()) {
        return Err("branch forecast and bounds must be finite".into());
    }
    if lower > upper || point < lower || point > upper {
        return Err("branch bounds must be ordered and contain the forecast".into());
    }
    Ok(())
}

/// Transform each monotone current endpoint before taking the Cartesian
/// extrema. This carries the original envelope through ordinary floating-point
/// arithmetic; it does not assume independent errors, and cannot tighten the
/// envelope based on correlation.
pub fn project_read(
    voltage_v: f64,
    current_scale_ua: f64,
    up_asinh: f64,
    down_asinh: f64,
    up_bounds: [f64; 2],
    down_bounds: [f64; 2],
) -> Result<ReadProjection, String> {
    if !voltage_v.is_finite() || voltage_v <= 0.0 {
        return Err("read voltage must be finite and positive".into());
    }
    if !current_scale_ua.is_finite() || current_scale_ua <= 0.0 {
        return Err("current scale in microamperes must be finite and positive".into());
    }
    validate_current(up_asinh, up_bounds)?;
    validate_current(down_asinh, down_bounds)?;

    let up = scaled_sinh(up_asinh, current_scale_ua);
    let down = scaled_sinh(down_asinh, current_scale_ua);
    let [up_low, up_high] = up_bounds.map(|x| scaled_sinh(x, current_scale_ua));
    let [down_low, down_high] = down_bounds.map(|x| scaled_sinh(x, current_scale_ua));
    project_current_read(voltage_v, up, down, [up_low, up_high], [down_low, down_high])
}

/// Project currents already expressed in microamperes, without an asinh round trip.
pub fn project_current_read(
    voltage_v: f64,
    up: f64,
    down: f64,
    up_bounds: [f64; 2],
    down_bounds: [f64; 2],
) -> Result<ReadProjection, String> {
    if !voltage_v.is_finite() || voltage_v <= 0.0 {
        return Err("read voltage must be finite and positive".into());
    }
    validate_current(up, up_bounds)?;
    validate_current(down, down_bounds)?;
    let [up_low, up_high] = up_bounds;
    let [down_low, down_high] = down_bounds;
    let at = |gap_down: f64, gap_up: f64, power_up: f64, power_down: f64| {
        [gap_down - gap_up, voltage_v * power_up, voltage_v * power_down]
    };
    let point = at(down, up, up, down);
    let lower = at(down_low, up_high, up_low, down_low);
    let upper = at(down_high, up_low, up_high, down_high);

    if [up, down, up_low, up_high, down_low, down_high]
        .into_iter()
        .chain(point)
        .chain(lower)
        .chain(upper)
        .any(|x| !x.is_finite())
    {
        return Err("projected current, branch contrast, or power overflowed".into());
    }
    if (0..3).any(|i| lower[i] > point[i] || point[i] > upper[i]) {
        return Err("projected bounds do not contain the forecast".into());
    }
    Ok(ReadProjection { point, lower, upper })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: [f64; 3], expect: [f64; 3]) {
        for i in 0..3 {
            assert!((actual[i] - expect[i]).abs() <= 1e-12, "{actual:?} != {expect:?}");
        }
    }

    #[test]
    fn signed_gap_and_power_match_cartesian_corners() {
        let z = |i: f64| (i / 2.0).asinh();
        let p = project_read(0.25, 2.0, z(-2.0), z(6.0), [z(-4.0), z(2.0)], [z(3.0), z(9.0)]).unwrap();
        close(p.point, [8.0, -0.5, 1.5]);
        close(p.lower, [1.0, -1.0, 0.75]);
        close(p.upper, [13.0, 0.5, 2.25]);
    }

    #[test]
    fn preserves_negative_gap_and_point_intervals() {
        let a = 2.0_f64.asinh();
        let b = (-3.0_f64).asinh();
        let p = project_read(2.0, 1.0, a, b, [a, a], [b, b]).unwrap();
        close(p.point, [-5.0, 4.0, -6.0]);
        assert_eq!(p.lower, p.point);
        assert_eq!(p.upper, p.point);
    }

    #[test]
    fn each_cartesian_corner_is_contained_and_extrema_are_attained() {
        let up: [f64; 2] = [-0.75, 1.2];
        let down: [f64; 2] = [-0.5, 1.0];
        let base = project_read(0.1, 3.0, 0.0, 0.0, up, down).unwrap();
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for u in up {
            for d in down {
                let p = project_read(0.1, 3.0, u, d, [u, u], [d, d]).unwrap();
                for i in 0..3 {
                    min[i] = min[i].min(p.point[i]);
                    max[i] = max[i].max(p.point[i]);
                }
            }
        }
        assert_eq!(base.lower, min);
        assert_eq!(base.upper, max);
    }

    #[test]
    fn rejects_invalid_inputs_and_all_three_overflow_paths() {
        let z = [0.0; 2];
        for invalid in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(project_read(invalid, 1.0, 0.0, 0.0, z, z).is_err());
            assert!(project_read(1.0, invalid, 0.0, 0.0, z, z).is_err());
        }
        assert!(project_read(1.0, 1.0, 0.0, f64::NAN, z, z).is_err());
        assert!(project_read(1.0, 1.0, 0.0, 0.0, z, [0.0, f64::INFINITY]).is_err());
        assert!(project_read(1.0, 1.0, 0.0, 0.0, [1.0, -1.0], z).is_err());
        assert!(project_read(1.0, 1.0, 0.0, 0.0, [0.1, 1.0], z).is_err());
        assert!(project_read(1.0, f64::MAX, 3.0, 0.0, [3.0; 2], z).is_err());
        assert!(project_read(1.0, 1.1e308, -1.0, 1.0, [-1.0; 2], [1.0; 2]).is_err());
        assert!(project_read(f64::MAX, 1.0, 2.0, 0.0, [2.0; 2], z).is_err());
    }

    #[test]
    fn rescales_before_raw_sinh_can_overflow() {
        let p = project_read(0.5, 1e-300, 800.0, 0.0, [800.0; 2], [0.0; 2]).unwrap();
        let expect = (800.0 - 300.0 * 10.0_f64.ln()).exp() / 2.0;
        assert!((p.point[0] / -expect - 1.0).abs() < 1e-12);
        assert_eq!(p.point[1], -p.point[0] / 2.0);
        assert_eq!(p.point[2], 0.0);
    }
}
