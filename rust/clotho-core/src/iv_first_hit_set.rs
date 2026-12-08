//! Exact first-hit support on an ordered, Cartesian box of acquired samples.
//! The result does not interpolate between samples, assume monotonicity, or
//! assign probabilities. If true values obey additional dependence constraints,
//! their exact support can be smaller than this box-based support.

#[derive(Debug, PartialEq, Eq)]
pub struct HitSupport {
    /// Zero-based acquisition indices, ordered and without duplicates.
    pub acquired_indices: Vec<usize>,
    /// The rectangle contains a path staying strictly below the threshold.
    pub no_hit: bool,
}

/// Return all possibilities for the first acquired value at or above
/// `threshold`. An unknown interval (`None`) retains its place in the
/// acquisition order and allows both hitting and not hitting at that sample.
/// Finite intervals are closed and their endpoints must be in ascending order.
pub fn first_hit_support(
    bounds: &[Option<[f64; 2]>],
    threshold: f64,
) -> Result<HitSupport, String> {
    if bounds.is_empty() {
        return Err("first-hit grid must not be empty".into());
    }
    if !threshold.is_finite() {
        return Err("first-hit threshold must be finite".into());
    }
    let mut acquired_indices = Vec::new();
    let mut no_hit = true;
    for (i, bound) in bounds.iter().enumerate() {
        let (can_hit, can_miss) = match *bound {
            Some([lo, hi]) => {
                if !lo.is_finite() || !hi.is_finite() || lo > hi {
                    return Err(format!(
                        "invalid first-hit bounds at acquisition index {i}"
                    ));
                }
                (hi >= threshold, lo < threshold)
            }
            None => (true, true),
        };
        if no_hit && can_hit {
            acquired_indices.push(i);
        }
        no_hit &= can_miss;
    }
    Ok(HitSupport {
        acquired_indices,
        no_hit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supports_disconnected_outcomes_and_unknown_samples_without_skipping() {
        let support = first_hit_support(
            &[
                Some([-1.0, 0.0]),
                Some([-3.0, -2.0]),
                None,
                Some([0.0, 1.0]),
                Some([100.0, 101.0]),
            ],
            0.0,
        )
        .unwrap();
        assert_eq!(
            support,
            HitSupport {
                acquired_indices: vec![0, 2, 3],
                no_hit: false,
            }
        );
    }

    #[test]
    fn inclusive_threshold_can_be_already_active_at_sample_zero() {
        assert_eq!(
            first_hit_support(&[Some([-0.0, 0.0]), None], 0.0).unwrap(),
            HitSupport {
                acquired_indices: vec![0],
                no_hit: false,
            }
        );
        assert_eq!(
            first_hit_support(&[Some([-1.0, -1.0]), None], f64::MAX).unwrap(),
            HitSupport {
                acquired_indices: vec![1],
                no_hit: true,
            }
        );
    }

    #[test]
    fn rejects_invalid_input_even_after_a_forced_hit() {
        for bad in [
            [2.0, 1.0],
            [f64::NEG_INFINITY, 1.0],
            [0.0, f64::INFINITY],
            [f64::NAN, 0.0],
        ] {
            let error = first_hit_support(&[Some([0.0, 0.0]), Some(bad)], 0.0);
            assert!(error.unwrap_err().contains("index 1"));
        }
        assert!(first_hit_support(&[], 0.0).is_err());
        assert!(first_hit_support(&[None], f64::NAN).is_err());
        assert!(first_hit_support(&[None], f64::INFINITY).is_err());
    }

    #[test]
    fn matches_exhaustive_independent_path_enumeration() {
        let intervals = [
            None,
            Some([-1.0, -1.0]),
            Some([-1.0, 0.0]),
            Some([-1.0, 1.0]),
            Some([0.0, 0.0]),
            Some([0.0, 1.0]),
            Some([1.0, 1.0]),
        ];
        let samples = [-2.0, -1.0, 0.0, 1.0, 2.0];
        // The sample set includes every finite interval endpoint and a
        // value on each side of zero for unknown intervals.
        for mut code in 0..intervals.len().pow(4) {
            let mut rectangle = [None; 4];
            for interval in &mut rectangle {
                *interval = intervals[code % intervals.len()];
                code /= intervals.len();
            }
            let mut got = [false; 5];
            for mut path in 0..samples.len().pow(4) {
                let mut first = 4;
                let mut eligible = true;
                for (i, interval) in rectangle.iter().enumerate() {
                    let x = samples[path % samples.len()];
                    path /= samples.len();
                    if let Some([lo, hi]) = *interval {
                        eligible &= lo <= x && x <= hi;
                    }
                    if first == 4 && x >= 0.0 {
                        first = i;
                    }
                }
                if eligible {
                    got[first] = true;
                }
            }
            let support = first_hit_support(&rectangle, 0.0).unwrap();
            assert_eq!(
                support,
                HitSupport {
                    acquired_indices: (0..4).filter(|&i| got[i]).collect(),
                    no_hit: got[4],
                },
                "{rectangle:?}",
            );
        }
    }
}
