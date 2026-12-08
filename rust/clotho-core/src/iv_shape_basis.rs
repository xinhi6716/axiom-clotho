//! Branch-local signed Legendre basis on an explicitly frozen I–V grid.
use std::collections::{HashMap, HashSet};

/// A resolved branch identifier in the portable signed-grid contract.
pub fn canonical_shape_id(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 80
        && b[0].is_ascii_alphanumeric()
        && b.iter().all(|x| x.is_ascii_alphanumeric() || b"_.:-".contains(x))
        && !matches!(
            s.to_ascii_lowercase().as_str(),
            "unknown" | "unreported" | "not_reported" | "n/a" | "na" | "null" | "none"
        )
}

fn voltage_key(v: f64) -> u64 {
    // IEEE 754 signed zeros represent one signed voltage knot.
    if v == 0.0 {
        0
    } else {
        v.to_bits()
    }
}

struct Branch {
    low: f64,
    high: f64,
    unique: HashSet<u64>,
    normalized: HashSet<u64>,
}

impl Branch {
    fn new(v: f64) -> Self {
        Self { low: v, high: v, unique: HashSet::new(), normalized: HashSet::new() }
    }

    fn coordinate(&self, v: f64) -> f64 {
        let span = self.high - self.low;
        let fraction = if span.is_finite() {
            (v - self.low) / span
        } else {
            (v * 0.5 - self.low * 0.5) / (self.high * 0.5 - self.low * 0.5)
        };
        2.0 * fraction - 1.0
    }
}

/// Return coefficient rows in declared grid order with one block per branch.
///
/// Branch blocks follow first occurrence. Each branch uses its own signed
/// voltage extrema and P0 through Pdegree. Callers must retain the complete
/// fitted grid; rebuilding a shortened grid changes the basis coordinates.
pub fn shape_basis(grid: &[(String, f64)], degree: usize) -> Result<Vec<Vec<f64>>, String> {
    if !(1..=3).contains(&degree) {
        return Err("branch shape degree must be 1, 2, or 3".into());
    }
    if grid.is_empty() || grid.len() > 12_000 {
        return Err("expected a nonempty bounded voltage grid".into());
    }
    let width = degree + 1;
    let mut indices = HashMap::new();
    let mut branches = Vec::<Branch>::new();
    let mut row_branches = Vec::with_capacity(grid.len());
    for (name, v) in grid {
        if !canonical_shape_id(name) || !v.is_finite() {
            return Err("expected a canonical branch and finite signed voltage pair".into());
        }
        let id = match indices.get(name.as_str()) {
            Some(&id) => id,
            None => {
                let id = branches.len();
                if id == 32 {
                    return Err("grid exceeds the branch budget".into());
                }
                indices.insert(name.as_str(), id);
                branches.push(Branch::new(*v));
                id
            }
        };
        let branch = &mut branches[id];
        if !branch.unique.insert(voltage_key(*v)) {
            return Err("repeated branch/voltage knot".into());
        }
        branch.low = branch.low.min(*v);
        branch.high = branch.high.max(*v);
        row_branches.push(id);
    }
    if branches.iter().any(|branch| branch.unique.len() < width) {
        return Err("not enough distinct knots for the branch shape degree".into());
    }
    let row_width = branches.len() * width;
    let mut rows = Vec::with_capacity(grid.len());
    for ((_, v), id) in grid.iter().zip(row_branches) {
        let branch = &mut branches[id];
        let x = branch.coordinate(*v);
        if !x.is_finite() || !(-1.0..=1.0).contains(&x) {
            return Err("branch voltage normalization is out of range".into());
        }
        branch.normalized.insert(voltage_key(x));
        let mut row = vec![0.0; row_width];
        let p = &mut row[id * width..(id + 1) * width];
        p[0] = 1.0;
        p[1] = x;
        for n in 2..width {
            p[n] = ((2 * n - 1) as f64 * x * p[n - 1] - (n - 1) as f64 * p[n - 2]) / n as f64;
        }
        rows.push(row);
    }
    if branches.iter().any(|branch| branch.normalized.len() < width) {
        return Err("branch voltage normalization collapses the shape rank".into());
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(sample: &[(&str, f64)]) -> Vec<(String, f64)> {
        sample.iter().map(|(name, v)| ((*name).into(), *v)).collect()
    }

    #[test]
    fn signed_interleaved_branches_follow_first_seen_and_preserve_rows() {
        let data = grid(&[("Z", -1.0), ("A", 3.0), ("Z", -2.0), ("A", 2.0), ("Z", -3.0), ("A", 1.0)]);
        assert_eq!(shape_basis(&data, 2).unwrap(), vec![
            vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![1.0, 0.0, -0.5, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0, 0.0, -0.5],
            vec![1.0, -1.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0, -1.0, 1.0],
        ]);
    }

    #[test]
    fn extreme_span_keeps_signed_geometry_and_rejects_normalized_rank_loss() {
        let m = f64::MAX;
        let data = grid(&[("a", -m), ("a", 0.0), ("a", m)]);
        assert_eq!(shape_basis(&data, 2).unwrap(),
                   vec![vec![1.0, -1.0, 1.0], vec![1.0, 0.0, -0.5], vec![1.0, 1.0, 1.0]]);
        let lost = grid(&[("a", -m), ("a", 0.0), ("a", f64::MIN_POSITIVE), ("a", m)]);
        assert!(shape_basis(&lost, 3).unwrap_err().contains("collapses"));
        let degree3 = grid(&[("a", -1.0), ("a", -0.5), ("a", 0.5), ("a", 1.0)]);
        assert_eq!(shape_basis(&degree3, 3).unwrap()[1], vec![1.0, -0.5, -0.125, 0.4375]);
    }

    #[test]
    fn rejects_unresolved_duplicate_nonfinite_and_inadequate_grids() {
        assert!(canonical_shape_id("A.1:-_"));
        assert!(canonical_shape_id(&"a".repeat(80)));
        assert!(!canonical_shape_id(&"a".repeat(81)));
        for invalid in ["Unknown", "noNe", "é", "..", " b", "a\t", "na", "not_reported"] {
            assert!(!canonical_shape_id(invalid), "{invalid:?}");
        }
        for invalid in [
            vec![],
            grid(&[("a", -0.0), ("a", 0.0)]),
            grid(&[("a", 0.0), ("a", f64::NAN)]),
            grid(&[("a", 0.0), ("b", 1.0)]),
        ] {
            assert!(shape_basis(&invalid, 1).is_err());
        }
        assert!(shape_basis(&grid(&[("a", 0.0), ("a", 1.0)]), 0).is_err());
        let repeated_voltage_on_other_branch = grid(&[("a", 0.0), ("b", 0.0), ("a", 1.0), ("b", 1.0)]);
        assert!(shape_basis(&repeated_voltage_on_other_branch, 1).is_ok());
        let excessive: Vec<_> = (0..33).flat_map(|i| [(format!("b{i}"),0.0),(format!("b{i}"),1.0)]).collect();
        assert!(shape_basis(&excessive, 1).unwrap_err().contains("branch budget"));
    }
}
