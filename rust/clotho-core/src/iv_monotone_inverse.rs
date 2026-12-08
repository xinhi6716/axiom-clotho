//! Conditional voltage bounds for a signed current on one static, co-oriented
//! monotone branch. No linear interpolation, derivative or resistance is fitted.

/// Closed bounds on the true terminal voltage (V) and signed current (A)
/// of one sample. Both pairs must be finite and ordered low to high.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonotoneSample {
    pub voltage_v: [f64; 2],
    pub current_a: [f64; 2],
}

fn closed(x: [f64; 2]) -> bool {
    x[0].is_finite() && x[1].is_finite() && x[0] <= x[1]
}

/// Return closed outer bounds `[lower, upper]` on **any** voltage giving any
/// current in the closed target band, **if** that current is attained. An
/// absent bound is `None`. Two finite bounds do not imply existence: a
/// monotone function may jump across the target.
///
/// The caller asserts the samples come, in the provided order, from a single
/// static, single-valued branch `I(V)` with nondecreasing real V and signed I.
/// Do not pool different sweep directions, devices or histories or sort noisy
/// midpoints to manufacture this order. Magnitudes are not substituted for
/// signed currents. A different coordinate orientation must be handled by the
/// caller. Intervals constrain the latent real coordinates, not just a grid.
///
/// Lower endpoints are tightened left-to-right and upper endpoints
/// right-to-left in *both* coordinates. Samples forced to the very same V
/// must admit a common I. Inconsistent observations are errors, not missing
/// voltage bounds. A finite lower bound requires a sample whose complete
/// tightened current interval is **strictly below** the target; an upper
/// bound requires one **strictly above**. Equality alone is not a witness:
/// a plateau can extend past that sample in either direction. For a missing
/// side no endpoint or extrapolated value is substituted. This is a
/// deterministic enclosure, not an estimate, probability or confidence band.
///
/// Time and auxiliary storage are linear in the number of samples.
pub fn inverse_monotone_bracket(
    samples: &[MonotoneSample],
    target_a: [f64; 2],
) -> Result<[Option<f64>; 2], String> {
    if !closed(target_a) {
        return Err("target current must be a finite closed interval in amperes".into());
    }
    if samples.is_empty() {
        return Err("at least one monotone sample is required".into());
    }
    for (k, s) in samples.iter().enumerate() {
        if !closed(s.voltage_v) || !closed(s.current_a) {
            return Err(format!("sample {k} has a nonfinite or reversed interval"));
        }
    }

    let mut rows = Vec::new();
    rows.try_reserve_exact(samples.len())
        .map_err(|_| "cannot allocate ordered monotone sample bounds".to_owned())?;
    rows.extend_from_slice(samples);
    for i in 1..rows.len() {
        let prev = rows[i - 1];
        let row = &mut rows[i];
        row.voltage_v[0] = row.voltage_v[0].max(prev.voltage_v[0]);
        row.current_a[0] = row.current_a[0].max(prev.current_a[0]);
    }
    for i in (0..rows.len() - 1).rev() {
        let next = rows[i + 1];
        let row = &mut rows[i];
        row.voltage_v[1] = row.voltage_v[1].min(next.voltage_v[1]);
        row.current_a[1] = row.current_a[1].min(next.current_a[1]);
    }
    for (k, s) in rows.iter().enumerate() {
        if s.voltage_v[0] > s.voltage_v[1] || s.current_a[0] > s.current_a[1] {
            return Err(format!("sample {k}: no feasible ordered voltage/current sequence"));
        }
    }

    // Forced equal adjacent voltages occur exactly when the first tightened
    // lower equals the second tightened upper: then both boxes are that same
    // singleton. Every other adjacent pair admits a strict increase. All
    // such increases are simultaneously possible over the reals by averaging
    // their order-feasible witnesses (a convex set). Thus no optional tie
    // needs to be forced when checking single-valuedness.
    let mut i = 0;
    while i < rows.len() {
        let [vlo, vhi] = rows[i].voltage_v;
        let mut end = i + 1;
        if vlo == vhi {
            while end < rows.len() && rows[end].voltage_v == [vlo, vlo] {
                end += 1;
            }
        }
        if end - i > 1 {
            // Both current envelopes are nondecreasing after tightening.
            let common = [rows[end - 1].current_a[0], rows[i].current_a[1]];
            if common[0] > common[1] {
                return Err(format!(
                    "samples {i}..{}: forced equal voltage has no common current",
                    end - 1
                ));
            }
            for s in &mut rows[i..end] {
                s.current_a = common;
            }
        }
        i = end;
    }

    // Nondecreasing lower and upper voltage envelopes: the last below and
    // first above yield the strongest of these closed sample-based bounds.
    let low = rows
        .iter()
        .rfind(|s| s.current_a[1] < target_a[0])
        .map(|s| s.voltage_v[0]);
    let high = rows
        .iter()
        .find(|s| s.current_a[0] > target_a[1])
        .map(|s| s.voltage_v[1]);
    Ok([low, high])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(voltage_v: [f64; 2], current_a: [f64; 2]) -> MonotoneSample {
        MonotoneSample { voltage_v, current_a }
    }
    fn p(v: f64, i: f64) -> MonotoneSample {
        s([v; 2], [i; 2])
    }
    fn query(rows: &[MonotoneSample], a: [f64; 2]) -> [Option<f64>; 2] {
        inverse_monotone_bracket(rows, a).unwrap()
    }

    #[test]
    fn signed_band_is_not_magnitude_or_midpoint() {
        let rows = [
            s([-5.0, -4.0], [-12.0, -10.0]),
            s([-3.5, -3.0], [-8.0, -6.0]),
            s([-2.0, -1.0], [-5.0, -3.0]),
            s([0.0, 1.0], [0.0, 1.0]),
        ];
        assert_eq!(query(&rows, [-6.0, -5.0]), [Some(-5.0), Some(1.0)]);
        assert_eq!(query(&rows, [-5.5; 2]), [Some(-3.5), Some(-1.0)]);
    }

    #[test]
    fn exact_plateau_and_target_endpoint_touches_do_not_shrink_inverse() {
        let rows = [p(-8.0, -1.0), p(-6.0, 0.0), p(3.0, 0.0), p(9.0, 1.0)];
        assert_eq!(query(&rows, [0.0; 2]), [Some(-8.0), Some(9.0)]);
        assert_eq!(query(&rows, [-1.0, 0.0]), [None, Some(9.0)]);
        assert_eq!(query(&rows, [0.0, 1.0]), [Some(-8.0), None]);
        assert_eq!(query(&rows[1..3], [0.0; 2]), [None, None]);
    }

    #[test]
    fn one_sided_and_whole_target_band_return_no_invented_endpoint() {
        let rows = [s([1.0, 2.0], [3.0, 4.0]), p(6.0, 9.0)];
        assert_eq!(query(&rows, [12.0, 13.0]), [Some(6.0), None]);
        assert_eq!(query(&rows, [-2.0, 2.0]), [None, Some(2.0)]);
        assert_eq!(query(&rows, [2.0, 10.0]), [None, None]);
        assert_eq!(query(&rows[..1], [3.0, 4.0]), [None, None]);
    }

    #[test]
    fn order_tightens_uncertain_voltage_without_sorting_noisy_midpoints() {
        let rows = [
            s([2.0, 9.0], [-20.0, -10.0]),
            s([-5.0, 8.0], [-1.0, -0.5]),
            s([3.0, 12.0], [0.5, 1.0]),
            s([1.0, 5.0], [10.0, 20.0]),
        ];
        assert_eq!(query(&rows, [-0.1, 0.1]), [Some(2.0), Some(5.0)]);
        // Midpoint order can fail in both dimensions while the boxes coexist.
        let overlapping = [s([0.0, 9.0], [0.0, 9.0]), s([1.0, 2.0], [1.0, 2.0])];
        assert_eq!(query(&overlapping, [1.5; 2]), [None, None]);
    }

    #[test]
    fn nonlocal_coordinate_order_conflicts_are_errors() {
        let v = [s([3.0, 4.0], [0.0; 2]), s([0.0, 5.0], [1.0; 2]), p(2.0, 2.0)];
        let a = [s([0.0; 2], [3.0, 4.0]), s([1.0; 2], [0.0, 5.0]), p(2.0, 2.0)];
        assert!(inverse_monotone_bracket(&v, [1.0; 2]).is_err());
        assert!(inverse_monotone_bracket(&a, [1.0; 2]).is_err());
    }

    #[test]
    fn forced_static_ties_need_a_common_current_even_after_order_tightening() {
        let tied = [
            s([1.0, 2.0], [0.0; 2]),
            s([0.0, 4.0], [0.0, 2.0]),
            s([0.0, 1.0], [1.0, 2.0]),
        ];
        assert!(inverse_monotone_bracket(&tied, [1.0; 2]).is_err());
        let agreed = [s([1.0, 2.0], [0.0, 1.0]), tied[1], tied[2]];
        assert_eq!(query(&agreed, [1.0; 2]), [None, None]);
        assert_eq!(query(&agreed, [0.5; 2]), [None, Some(1.0)]);
        // Overlap at one V is not a forced tie; V1 < V2 is feasible.
        assert_eq!(query(&[s([0.0, 1.0], [0.0; 2]), p(1.0, 3.0)], [1.0; 2]),
                   [Some(0.0), Some(1.0)]);
    }

    #[test]
    fn no_roundoff_padding_or_artificial_strictness_for_neighbors_and_zeros() {
        let next = f64::from_bits(1.0_f64.to_bits() + 1);
        let adjacent = [p(0.0, 1.0), p(7.0, next)];
        assert_eq!(query(&adjacent, [1.0; 2]), [None, Some(7.0)]);
        assert_eq!(query(&adjacent, [next; 2]), [Some(0.0), None]);
        assert!(inverse_monotone_bracket(&[p(-0.0, 0.0), p(0.0, 1.0)], [0.0; 2]).is_err());
        // No midpoint sum or subtraction (even across the full finite range).
        assert_eq!(query(&[p(-f64::MAX, -f64::MAX), p(f64::MAX, f64::MAX)], [0.0; 2]),
                   [Some(-f64::MAX), Some(f64::MAX)]);
    }

    #[test]
    fn empty_nonfinite_and_reversed_queries_or_rows_are_rejected() {
        assert!(inverse_monotone_bracket(&[], [0.0; 2]).is_err());
        for bad in [
            [1.0, 0.0], [f64::NEG_INFINITY, 0.0], [0.0, f64::INFINITY],
            [f64::NAN, 0.0], [0.0, f64::NAN],
        ] {
            assert!(inverse_monotone_bracket(&[p(0.0, 0.0)], bad).is_err());
            assert!(inverse_monotone_bracket(&[s(bad, [0.0; 2])], [0.0; 2]).is_err());
            assert!(inverse_monotone_bracket(&[s([0.0; 2], bad)], [0.0; 2]).is_err());
        }
    }
}
