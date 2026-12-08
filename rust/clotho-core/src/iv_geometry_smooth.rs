//! Train-only smoothing of signed-geometry power exponents on acquisition runs.
//!
//! Direction changes and unavailable exponent slots are barriers. The kernel
//! works on the original ordered knots and never uses a query waveform.
use std::collections::BTreeSet;

/// Smooth a bounded exponent profile and optionally shrink toward perimeter
/// scaling (exponent one). Each observed center has weight two; an available
/// immediate neighbor on the same branch has weight one. Missing centers stay
/// missing, and available weights are renormalized independently per center.
/// Branch identifiers must each occupy one contiguous run in acquisition order.
pub fn smooth_geometry_exponents(
    branch_keys: &[String],
    raw: &[Option<f64>],
    shrink: f64,
) -> Result<Vec<Option<f64>>, String> {
    if raw.is_empty() || raw.len() != branch_keys.len() {
        return Err("Geometry smoothing requires matching nonempty branch keys and exponents".into());
    }
    if !shrink.is_finite() || !(0.0..=1.0).contains(&shrink) {
        return Err("Geometry smoothing shrink must be finite and in [0, 1]".into());
    }
    let mut runs = BTreeSet::new();
    let mut previous = None;
    for key in branch_keys {
        if key.trim().is_empty() {
            return Err("Blank geometry smoothing branch key".into());
        }
        if previous != Some(key.as_str()) && !runs.insert(key.as_str()) {
            return Err("Geometry smoothing branch key appears in disjoint runs".into());
        }
        previous = Some(key.as_str());
    }
    if raw.iter().flatten().any(|&p| !p.is_finite() || !(0.0..=2.0).contains(&p)) {
        return Err("Geometry smoothing requires each available exponent to lie in [0, 2]".into());
    }

    Ok(raw
        .iter()
        .enumerate()
        .map(|(i, p)| {
            p.map(|p| {
                let mut sum = p * 2.0;
                let mut weight = 2.0;
                if let Some(left) = i.checked_sub(1) {
                    if branch_keys[left] == branch_keys[i] {
                        if let Some(x) = raw[left] {
                            sum += x;
                            weight += 1.0;
                        }
                    }
                }
                if let Some(right) = i.checked_add(1).filter(|&j| j < raw.len()) {
                    if branch_keys[right] == branch_keys[i] {
                        if let Some(x) = raw[right] {
                            sum += x;
                            weight += 1.0;
                        }
                    }
                }
                let smooth = sum / weight;
                (1.0 - shrink) * smooth + shrink
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|&x| x.into()).collect()
    }

    #[test]
    fn uses_center_weight_two_and_normalizes_edges() {
        let b = keys(&["out", "out", "out"]);
        let raw = [Some(0.0), Some(0.0), Some(2.0)];
        assert_eq!(
            smooth_geometry_exponents(&b, &raw, 0.0).unwrap(),
            [Some(0.0), Some(0.5), Some(4.0 / 3.0)]
        );
        assert_eq!(
            smooth_geometry_exponents(&b, &raw, 0.5).unwrap(),
            [Some(0.5), Some(0.75), Some(4.0 / 3.0 * 0.5 + 0.5)]
        );
    }

    #[test]
    fn never_fills_missing_centers_or_crosses_them() {
        let b = keys(&["out", "out", "out", "out"]);
        let raw = [Some(0.0), None, Some(2.0), Some(2.0)];
        assert_eq!(smooth_geometry_exponents(&b, &raw, 0.0).unwrap(), raw);
        assert_eq!(
            smooth_geometry_exponents(&b, &raw, 1.0).unwrap(),
            [Some(1.0), None, Some(1.0), Some(1.0)]
        );
        assert_eq!(
            smooth_geometry_exponents(&b, &[None; 4], 0.5).unwrap(),
            [None; 4]
        );
    }

    #[test]
    fn does_not_blend_adjacent_branches() {
        let b = keys(&["outer", "outer", "return"]);
        let raw = [Some(0.0), Some(0.0), Some(2.0)];
        assert_eq!(smooth_geometry_exponents(&b, &raw, 0.0).unwrap(), raw);
    }

    #[test]
    fn uses_only_immediate_neighbors_in_original_profile() {
        let b = keys(&["out", "out", "out", "out"]);
        let raw = [Some(2.0), Some(0.0), Some(0.0), Some(0.0)];
        let p = smooth_geometry_exponents(&b, &raw, 0.0).unwrap();
        assert_eq!(p, [Some(4.0 / 3.0), Some(0.5), Some(0.0), Some(0.0)]);
    }

    #[test]
    fn rejects_nonfinite_out_of_domain_and_invalid_rosters() {
        assert!(smooth_geometry_exponents(&[], &[], 0.0).is_err());
        assert!(smooth_geometry_exponents(&keys(&["a"]), &[], 0.0).is_err());
        assert!(smooth_geometry_exponents(&keys(&[" "]), &[None], 0.0).is_err());
        assert!(smooth_geometry_exponents(&keys(&["a", "b", "a"]), &[None; 3], 0.0).is_err());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 2.01] {
            assert!(smooth_geometry_exponents(&keys(&["a"]), &[Some(bad)], 0.0).is_err());
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 1.01] {
            assert!(smooth_geometry_exponents(&keys(&["a"]), &[Some(1.0)], bad).is_err());
        }
    }
}
