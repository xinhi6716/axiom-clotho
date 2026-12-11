//! Fixed output-space shrinkage for complete signed, branch-keyed curve predictors.
//! No labels, current-dependent breakpoints, extra features, or unregistered voltages.
use crate::iv_complete_grid_ridge::MAX_KNOTS;
use crate::iv_shape_basis::canonical_shape_id;

/// Intervals are consecutive half-open grid slices. Degree is 0 (constant) or
/// 1 (affine in actual registered voltage); 1_000_000 ppm is full projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub end: usize,
    pub degree: u8,
    pub shrink_ppm: u32,
}

#[derive(Clone, Debug)]
struct Kernel {
    end: usize,
    shrink: f64,
    // None means constant; empty vector is reserved for exact no-op kernels.
    centered: Option<Vec<f64>>,
    norm2: f64,
}

#[derive(Clone, Debug)]
pub struct FrozenBasis {
    kernels: Vec<Kernel>,
    width: usize,
}

// Compensated summation on bounded, normalized operands. Keep residuals from
// vanishing solely because the largest positive and negative terms cancel.
fn sum(xs: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut e): (f64, f64) = (0.0, 0.0);
    for x in xs {
        let next = s + x;
        e += if s.abs() >= x.abs() {
            (s - next) + x
        } else {
            (x - next) + s
        };
        s = next;
    }
    s + e
}

impl FrozenBasis {
    /// Commit a disjoint, exhaustive partition to an externally registered
    /// acquisition order. A block cannot cross a named branch, 0 V, or polarity.
    pub fn register(grid: &[(&str, i64)], blocks: &[Block]) -> Result<Self, &'static str> {
        if grid.is_empty()
            || grid.len() > MAX_KNOTS
            || blocks.is_empty()
            || blocks.len() > grid.len()
        {
            return Err("invalid basis grid/partition size");
        }
        let mut start = 0;
        let mut kernels = Vec::with_capacity(blocks.len());
        for b in blocks {
            if b.end <= start || b.end > grid.len() || b.degree > 1 || b.shrink_ppm > 1_000_000 {
                return Err("invalid basis endpoint, degree or shrinkage");
            }
            let knots = &grid[start..b.end];
            let (name, first) = knots[0];
            if !canonical_shape_id(name)
                || knots
                    .iter()
                    .any(|&(n, v)| n != name || v.signum() != first.signum())
            {
                return Err("basis block crosses branch, zero, or polarity");
            }
            let n = knots.len();
            if n < b.degree as usize + 1 {
                return Err("insufficient distinct knots for registered basis degree");
            }
            if n > 1 {
                let up = knots[1].1 > first;
                if knots
                    .windows(2)
                    .any(|p| p[1].1 == p[0].1 || (p[1].1 > p[0].1) != up)
                {
                    return Err("basis block must follow strictly monotone registered voltages");
                }
            }
            let shrink = b.shrink_ppm as f64 / 1_000_000.0;
            let (centered, norm2) = if shrink == 0.0 || n == b.degree as usize + 1 {
                (Some(Vec::new()), 0.0)
            } else if b.degree == 0 {
                (None, 0.0)
            } else {
                // Subtract in i128 *before* converting to f64: adjacent very
                // large signed integer microvolt keys must not alias by casting.
                let span = (i128::from(knots[n - 1].1) - i128::from(first)) as f64;
                let t: Vec<f64> = knots
                    .iter()
                    .map(|k| ((i128::from(k.1) - i128::from(first)) as f64) / span)
                    .collect();
                if t.windows(2).any(|p| p[0] >= p[1]) {
                    return Err("distinct basis abscissae collapse after normalization");
                }
                let mean = sum(t.iter().copied()) / n as f64;
                let x: Vec<f64> = t.into_iter().map(|v| v - mean).collect();
                if x.windows(2).any(|p| p[0] >= p[1]) {
                    return Err("distinct basis abscissae collapse after centering");
                }
                let norm2 = sum(x.iter().map(|v| v * v));
                (Some(x), norm2)
            };
            kernels.push(Kernel {
                end: b.end,
                shrink,
                centered,
                norm2,
            });
            start = b.end;
        }
        if start != grid.len() {
            return Err("basis partition does not cover the full registered grid");
        }
        Ok(Self {
            kernels,
            width: grid.len(),
        })
    }

    /// At each original knot return (1-lambda)y + lambda P y, where P is the
    /// unweighted least-squares projector onto the registered block basis.
    /// Sample weights are equal per knot, NOT voltage-step quadrature weights.
    pub fn apply(&self, direct: &[f64]) -> Result<Vec<f64>, &'static str> {
        if direct.len() != self.width || direct.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite prediction at every registered knot");
        }
        let mut out = Vec::with_capacity(self.width);
        let mut start = 0;
        for k in &self.kernels {
            let ys = &direct[start..k.end];
            start = k.end;
            if k.centered.as_ref().map(|v| v.is_empty()).unwrap_or(false)
                || ys.iter().all(|v| *v == ys[0])
            {
                out.extend_from_slice(ys);
                continue;
            }
            let scale = ys.iter().map(|v| v.abs()).fold(0.0, f64::max);
            let scaled: Vec<_> = ys.iter().map(|v| v / scale).collect();
            // Under extreme dynamic range, a nonzero component can vanish
            // before cancellation of much larger currents. Do not report a
            // manufactured zero even if the final mean would be representable.
            if ys
                .iter()
                .zip(&scaled)
                .any(|(&raw, &z)| raw != 0.0 && z.abs() < f64::MIN_POSITIVE)
            {
                return Err("basis_numeric_range");
            }
            let mean = sum(scaled.iter().copied()) / ys.len() as f64;
            let slope = k.centered.as_ref().map_or(0.0, |x| {
                sum(x.iter().zip(&scaled).map(|(u, y)| u * (y - mean))) / k.norm2
            });
            for (j, y) in ys.iter().enumerate() {
                let projected = mean + k.centered.as_ref().map_or(0.0, |x| slope * x[j]);
                // Preserve the direct contribution at its own scale. Fall back
                // to normalized blending if an intermediate overflows before
                // cancellation with the opposite-sign direct contribution.
                let mut v = (1.0 - k.shrink) * y + (k.shrink * projected) * scale;
                if !v.is_finite() || v == 0.0 {
                    let normalized = (1.0 - k.shrink) * scaled[j] + k.shrink * projected;
                    v = normalized * scale;
                    if !v.is_finite() || (v == 0.0 && normalized != 0.0) {
                        return Err("basis_numeric_range");
                    }
                }
                out.push(v);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn b(end: usize, degree: u8, shrink_ppm: u32) -> Block {
        Block {
            end,
            degree,
            shrink_ppm,
        }
    }
    fn near(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (&x, &y) in a.iter().zip(b) {
            assert!((x - y).abs() < 5e-13, "{} != {}", x, y);
        }
    }
    #[test]
    fn affine_projection_uses_voltage_not_index_and_preserves_branch_residual_moments() {
        // For knots 1,2,4 the residual space is span((2,-3,1)).
        // P (1,0,0) = (5,3,-1)/7. Descending branch is separate.
        let grid = [
            ("up", 1),
            ("up", 2),
            ("up", 4),
            ("ret", 4),
            ("ret", 2),
            ("ret", 1),
        ];
        let basis = FrozenBasis::register(&grid, &[b(3, 1, 1_000_000), b(6, 0, 500_000)]).unwrap();
        near(
            &basis.apply(&[1., 0., 0., 2., -4., 8.]).unwrap(),
            &[5. / 7., 3. / 7., -1. / 7., 2., -1., 5.],
        );
        let huge = [("a", i64::MAX - 3), ("a", i64::MAX - 2), ("a", i64::MAX)];
        near(
            &FrozenBasis::register(&huge, &[b(3, 1, 1_000_000)])
                .unwrap()
                .apply(&[1., 0., 0.])
                .unwrap(),
            &[5. / 7., 3. / 7., -1. / 7.],
        );
        let tiny = [("a", i64::MIN + 3), ("a", i64::MIN + 2), ("a", i64::MIN)];
        near(
            &FrozenBasis::register(&tiny, &[b(3, 1, 1_000_000)])
                .unwrap()
                .apply(&[1., 0., 0.])
                .unwrap(),
            &[5. / 7., 3. / 7., -1. / 7.],
        );
    }
    #[test]
    fn ambiguous_normalization_never_invents_a_zero_or_merges_integer_voltages() {
        let grid = [("a", 1), ("a", 2), ("a", 3)];
        let k = FrozenBasis::register(&grid, &[b(3, 0, 1_000_000)]).unwrap();
        // The exact projected mean is a representable 1e-300 / 3, NOT zero.
        assert_eq!(
            k.apply(&[1e300, 1e-300, -1e300]).unwrap_err(),
            "basis_numeric_range"
        );
        let smallest = f64::from_bits(1);
        assert_eq!(
            k.apply(&[smallest, 0., 0.]).unwrap_err(),
            "basis_numeric_range"
        );
        assert!(
            FrozenBasis::register(&[("a", 1), ("a", 2), ("a", i64::MAX)], &[b(3, 1, 1)]).is_err()
        );
    }
    #[test]
    fn switching_feature_is_not_guaranteed_even_on_both_complete_signed_curves() {
        let grid = [
            ("plus", 1),
            ("plus", 2),
            ("plus", 3),
            ("minus", -1),
            ("minus", -2),
            ("minus", -3),
        ];
        let p = FrozenBasis::register(&grid, &[b(3, 1, 1_000_000), b(6, 1, 1_000_000)]).unwrap();
        let d = [0., 3., 0., -1., -2., -3.];
        let s = p.apply(&d).unwrap();
        near(&s, &[1., 1., 1., -1., -2., -3.]);
        // If the hidden target is flat at 1, smoothing removes a disturbance.
        // If the local peak is real, direct is perfect and smoothing loses it.
        let mse3 = |a: &[f64], b: &[f64]| {
            a[..3]
                .iter()
                .zip(&b[..3])
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f64>()
                / 3.
        };
        assert!((mse3(&d, &s) - 2.).abs() < 1e-12);
        assert!(s[1] - s[0] < 2. && d[1] - d[0] > 2.);
        let q = FrozenBasis::register(&grid, &[b(3, 1, 500_000), b(6, 1, 0)]).unwrap();
        near(&q.apply(&d).unwrap(), &[0.5, 2., 0.5, -1., -2., -3.]);
    }
    #[test]
    fn validates_bounds_sign_and_precision_and_is_exact_for_noop() {
        let grid = [("a", -1), ("a", 0), ("a", 1), ("b", 1), ("b", 2)];
        for bad in [
            vec![],
            vec![b(5, 0, 1)],
            vec![b(1, 0, 1), b(2, 1, 1), b(5, 0, 1)],
            vec![b(1, 0, 1), b(2, 0, 1), b(4, 0, 1), b(5, 0, 1)],
            vec![b(1, 0, 1), b(2, 0, 1), b(3, 0, 1), b(4, 0, 1)],
            vec![b(1, 0, 1), b(2, 0, 1), b(3, 0, 1), b(5, 2, 0)],
            vec![b(1, 0, 1), b(2, 0, 1), b(3, 0, 1), b(5, 0, 1_000_001)],
        ] {
            assert!(FrozenBasis::register(&grid, &bad).is_err());
        }
        let direct = [-0.0, -9., f64::MIN_POSITIVE, f64::MAX, -f64::MAX];
        let id = FrozenBasis::register(
            &grid,
            &[b(1, 0, 1), b(2, 0, 1), b(3, 0, 1), b(5, 1, 1_000_000)],
        )
        .unwrap();
        assert_eq!(
            id.apply(&direct)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            direct.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(id.apply(&[1.; 4]).is_err());
        assert!(id.apply(&[f64::NAN; 5]).is_err());
        assert!(FrozenBasis::register(
            &[("a", 1), ("a", i64::MAX - 1), ("a", i64::MAX)],
            &[b(3, 1, 1)]
        )
        .is_err());
        let p =
            FrozenBasis::register(&[("a", 1), ("a", 2), ("a", 3)], &[b(3, 1, 1_000_000)]).unwrap();
        assert!(p.apply(&[-f64::MAX, f64::MAX, f64::MAX]).is_err());
        assert_eq!(p.apply(&[f64::MAX; 3]).unwrap(), vec![f64::MAX; 3]);
    }
}
