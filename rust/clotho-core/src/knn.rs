//! Dependency-free, numeric-only k-nearest-neighbor regression baseline.
//! Scaling is fitted on training features only. This is not a scientific
//! validation or a replacement for grouped evaluation/model selection.
use std::fmt;

const MAX_FEATURES: usize = 100;

#[path = "knn_exact_mean.rs"]
pub(crate) mod exact_mean;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KnnError {
    Empty,
    Shape,
    NonFinite,
    InvalidK,
    Capacity,
    NumericOverflow,
}
impl fmt::Display for KnnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Empty => "Training and prediction tables must not be empty.",
            Self::Shape => "Feature widths and target lengths must match.",
            Self::NonFinite => "Features and targets must be finite.",
            Self::InvalidK => "k must be between one and the training row count.",
            Self::Capacity => "At most 20,000 rows and 100 features are supported.",
            Self::NumericOverflow => "Values exceed the numeric range supported by fitted scaling.",
        })
    }
}
impl std::error::Error for KnnError {}

/// Uniform-neighbor regression with training-only maximum-absolute scaling.
///
/// Feature order and units must match between fit and predict. No missing-value
/// imputation, category encoding, extrapolation guarantee, or uncertainty estimate
/// is provided. Distance ties use training-row order deterministically.
#[derive(Clone)]
pub struct KnnRegressor {
    // Keep raw coordinates: separately rounded scaled values can erase a
    // real difference and invent a nearest-neighbor tie.
    // Row-major storage shares one allocation across all fitted coordinates.
    training: Vec<f64>,
    targets: Vec<f64>,
    scales: Vec<f64>,
    k: usize,
}
impl fmt::Debug for KnnRegressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Preserve the logical row view rather than exposing storage layout.
        struct Rows<'a>(std::slice::ChunksExact<'a, f64>);
        impl fmt::Debug for Rows<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_list().entries(self.0.clone()).finish()
            }
        }
        f.debug_struct("KnnRegressor")
            .field("training", &Rows(self.training.chunks_exact(self.scales.len())))
            .field("targets", &self.targets)
            .field("scales", &self.scales)
            .field("k", &self.k)
            .finish()
    }
}

impl KnnRegressor {
    pub fn fit(x: &[Vec<f64>], y: &[f64], k: usize) -> Result<Self, KnnError> {
        let width = x.first().ok_or(KnnError::Empty)?.len();
        validate(x, width)?;
        if y.len() != x.len() {
            return Err(KnnError::Shape);
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(KnnError::NonFinite);
        }
        if k == 0 || k > x.len() {
            return Err(KnnError::InvalidK);
        }
        let mut scales = vec![0.0_f64; width];
        for row in x {
            for (s, v) in scales.iter_mut().zip(row) {
                *s = s.max(v.abs());
            }
        }
        for s in &mut scales {
            if *s == 0.0 {
                *s = 1.0;
            }
        }
        if training_scale_underflows(x, &scales) {
            return Err(KnnError::NumericOverflow);
        }
        let mut training = Vec::with_capacity(x.len() * width);
        for row in x {
            training.extend_from_slice(row);
        }
        Ok(Self {
            training,
            targets: y.to_vec(),
            scales,
            k,
        })
    }
    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>, KnnError> {
        validate(x, self.scales.len())?;
        if self.k == self.targets.len() {
            // The whole roster always contributes, but distance guards
            // remain part of prediction and still run for every query.
            let mut rows = x.iter();
            let first = rows.next().ok_or(KnnError::Empty)?;
            self.validate_query_scaling(first)?;
            self.validate_all_neighbor_distances(first)?;
            let mean = exact_mean::checked_mean(self.targets.iter().copied(), self.k)?;
            for row in rows {
                self.validate_query_scaling(row)?;
                self.validate_all_neighbor_distances(row)?;
            }
            return Ok(vec![mean; x.len()]);
        }
        if self.k == 1 {
            return x
                .iter()
                .map(|row| {
                    self.validate_query_scaling(row)?;
                    let mut best_distance = f64::INFINITY;
                    let mut best_index = 0;
                    // Still validate every distance, even after a perfect
                    // match. Strict improvement preserves the first-row tie.
                    self.visit_distances(row, |index, distance| {
                        if distance < best_distance {
                            best_distance = distance;
                            best_index = index;
                        }
                    })?;
                    exact_mean::checked_mean(std::iter::once(self.targets[best_index]), 1)
                })
                .collect();
        }
        if self.k == 2 && self.targets.len() >= 8 {
            return self.predict_two(x);
        }
        // Long 1D rosters favor a small, fixed-size selection over storing
        // the entire distance list. Wider and short rosters use the existing
        // general selector.
        if self.scales.len() == 1 && self.targets.len() >= 64 {
            match self.k {
                3 => return self.predict_small::<3>(x),
                4 => return self.predict_small::<4>(x),
                _ => {}
            }
        }
        // Every query needs fresh distances, but their capacity depends only
        // on training size. Allocate lazily after the first scaling check.
        let mut distance_workspace = None;
        x.iter()
            .map(|row| {
                self.validate_query_scaling(row)?;
                let distances = distance_workspace
                    .get_or_insert_with(|| Vec::with_capacity(self.targets.len()));
                distances.clear();
                // Finite Euclidean distances are nonnegative and use +0.
                // Binary64 bits therefore have exactly the same order.
                self.visit_distances(row, |i, d| distances.push((d.to_bits(), i)))?;
                let neighbors = nearest_subset(distances, self.k);
                exact_mean::checked_mean(neighbors.iter().map(|(_, i)| self.targets[*i]), self.k)
            })
            .collect()
    }

    #[inline(never)]
    fn predict_two(&self, x: &[Vec<f64>]) -> Result<Vec<f64>, KnnError> {
        x.iter()
            .map(|row| {
                self.validate_query_scaling(row)?;
                let mut first = (f64::INFINITY, 0);
                let mut second = first;
                // All visits still run, including distances unable to win.
                // Strict comparisons keep older rows ahead on exact ties.
                self.visit_distances(row, |index, distance| {
                    if distance < first.0 {
                        second = first;
                        first = (distance, index);
                    } else if distance < second.0 {
                        second = (distance, index);
                    }
                })?;
                exact_mean::checked_mean([self.targets[first.1], self.targets[second.1]].into_iter(), 2)
            })
            .collect()
    }

    #[inline(never)]
    fn predict_small<const K: usize>(&self, rows: &[Vec<f64>]) -> Result<Vec<f64>, KnnError> {
        rows.iter()
            .map(|row| {
                self.validate_query_scaling(row)?;
                let mut best = [(f64::INFINITY, 0); K];
                self.visit_distances(row, |index, distance| {
                    if distance < best[K - 1].0 {
                        let mut slot = K - 1;
                        while slot != 0 && distance < best[slot - 1].0 {
                            best[slot] = best[slot - 1];
                            slot -= 1;
                        }
                        // Strict insertion leaves equal distances in original
                        // row order, even across a tie at the final position.
                        best[slot] = (distance, index);
                    }
                })?;
                exact_mean::checked_mean(best.into_iter().map(|(_, i)| self.targets[i]), K)
            })
            .collect()
    }

    #[inline(never)]
    fn validate_all_neighbor_distances(&self, row: &[f64]) -> Result<(), KnnError> {
        if self.targets.len() >= 16 && all_distances_safe_in_fitted_box(row, &self.scales) {
            Ok(())
        } else {
            self.visit_distances(row, |_, _| {})
        }
    }

    fn validate_query_scaling(&self, row: &[f64]) -> Result<(), KnnError> {
        for (&value, &scale) in row.iter().zip(&self.scales) {
            let scaled = value / scale;
            if !scaled.is_finite() || (value != 0.0 && scaled == 0.0) {
                return Err(KnnError::NumericOverflow);
            }
        }
        Ok(())
    }

    fn visit_distances(
        &self,
        row: &[f64],
        mut visit: impl FnMut(usize, f64),
    ) -> Result<(), KnnError> {
        for (i, train) in self.training.chunks_exact(self.scales.len()).enumerate() {
            // For a finite first component, hypot(0, delta) is exactly
            // abs(delta). Start there; remaining components retain hypot's
            // scaling and evaluation order.
            let mut d = distance_component(row[0], train[0], self.scales[0])?.abs();
            for ((&a, &b), &scale) in row[1..].iter().zip(&train[1..]).zip(&self.scales[1..]) {
                d = d.hypot(distance_component(a, b, scale)?);
            }
            if !d.is_finite() {
                return Err(KnnError::NumericOverflow);
            }
            visit(i, d);
        }
        Ok(())
    }
}
// Called only with finite, validated query and positive fitted scales.
fn all_distances_safe_in_fitted_box(row: &[f64], scales: &[f64]) -> bool {
    row.iter().zip(scales).all(|(&query, &scale)| {
        let magnitude = query.abs();
        if magnitude > scale {
            return false;
        }
        // Both endpoints have magnitude <= scale. Therefore, if raw
        // subtraction is finite, scaling is bounded near ±2; otherwise
        // the existing difference of individually scaled operands is
        // also bounded by 2. A hypot over <=100 such axes cannot overflow.
        // For nonzero differences the smallest possible rounded magnitude
        // is at least the nearest adjacent spacing. At zero that spacing
        // is the minimum subnormal. Adjacent subtraction is exact, and
        // correctly rounded division is monotone. Preserve the standard
        // distance scan if a distinct point might cancel down to zero.
        if scale <= 1.0 { return true; }
        let spacing = if magnitude == 0.0 {
            f64::from_bits(1)
        } else {
            // Positive finite binary64 encodings increase in numeric order.
            magnitude - f64::from_bits(magnitude.to_bits() - 1)
        };
        spacing / scale != 0.0
    })
}

fn distance_component(a: f64, b: f64, scale: f64) -> Result<f64, KnnError> {
    let direct = a - b;
    let delta = if direct.is_finite() {
        direct / scale
    } else {
        // Opposite extreme values may overflow subtraction even though
        // the scaled difference remains representable.
        a / scale - b / scale
    };
    if !delta.is_finite() || (a != b && delta == 0.0) {
        return Err(KnnError::NumericOverflow);
    }
    Ok(delta)
}

// Only membership matters: the exact mean and its normalization check
// are independent of target order. Distances arrive in original row order.
fn nearest_subset(distances: &mut [(u64, usize)], k: usize) -> &[(u64, usize)] {
    if k == distances.len() {
        return distances;
    }
    // Fit guarantees 1 <= k; the shorter request leaves at least two rows.
    if distances[0].0 <= distances[1].0 {
        // Equal distances already follow the training index tie-break.
        if distances.windows(2).all(|w| w[0].0 <= w[1].0) {
            return &distances[..k];
        }
    } else if distances.windows(2).all(|w| w[0].0 > w[1].0) {
        // Strict decrease only: a reversed tied run would change membership.
        return &distances[distances.len() - k..];
    }
    distances.select_nth_unstable(k - 1);
    &distances[..k]
}

fn training_scale_underflows(x: &[Vec<f64>], scales: &[f64]) -> bool {
    // The straight check is cheaper on very small tables.
    if x.len() < 32 && scales.len() < 8 {
        return x.iter().any(|row| row.iter().zip(scales).any(|(&v, &s)| v != 0.0 && v / s == 0.0));
    }
    if scales.iter().all(|&scale| scale <= 1.0) {
        // Dividing a finite nonzero value by a fit scale <= 1 cannot round to zero.
        return false;
    }

    let unit = f64::from_bits(1);
    let mut bounds = [0.0; MAX_FEATURES];
    for (bound, &scale) in bounds.iter_mut().zip(scales) {
        if scale > 1.0 {
            // Let t be the exact scale * unit. A normal t is exact; a
            // subnormal t rounds with error <= unit/2. Since t > unit,
            // either result is strictly greater than t/2, the zero-rounding
            // boundary. A magnitude >= bound therefore cannot underflow.
            *bound = scale * unit;
        }
    }
    x.iter().any(|row| {
        row.iter().zip(scales.iter().zip(&bounds)).any(|(&value, (&scale, &bound))| {
            value != 0.0 && value.abs() < bound && value / scale == 0.0
        })
    })
}

fn validate(x: &[Vec<f64>], width: usize) -> Result<(), KnnError> {
    if x.is_empty() {
        return Err(KnnError::Empty);
    }
    if width == 0 || x.iter().any(|r| r.len() != width) {
        return Err(KnnError::Shape);
    }
    if x.len() > 20_000 || width > MAX_FEATURES {
        return Err(KnnError::Capacity);
    }
    if x.iter().flatten().any(|v| !v.is_finite()) {
        return Err(KnnError::NonFinite);
    }
    Ok(())
}

#[cfg(test)]
mod stable_two_tests {
    use super::*;

    #[test]
    fn all_neighbor_certificate_keeps_extreme_numeric_guards() {
        let min = f64::from_bits(1);
        let ordinary = vec![vec![0.0, f64::MAX]; 32];
        let mut targets = vec![1.0; 32];
        targets[1] = 33.0;
        let fitted = KnnRegressor::fit(&ordinary, &targets, ordinary.len()).unwrap();
        // Raw MAX minus -MAX overflows, but scaled distance is finite.
        let row = vec![-0.0, -f64::MAX];
        assert!(all_distances_safe_in_fitted_box(&row, &fitted.scales));
        assert_eq!(fitted.predict(&[row]).unwrap(), [2.0]);

        let mut close = vec![vec![1.0]; 32];
        close[0][0] = 0.0;
        close[1][0] = 2.0;
        let fitted = KnnRegressor::fit(&close, &targets, close.len()).unwrap();
        assert!(!all_distances_safe_in_fitted_box(&[min], &fitted.scales));
        assert_eq!(fitted.predict(&[vec![min]]), Err(KnnError::NumericOverflow));

        let mut near_zero = vec![vec![1.0]; 32];
        near_zero[0][0] = min * 2.0;
        near_zero[1][0] = min * 3.0;
        near_zero[2][0] = 2.0;
        let fitted = KnnRegressor::fit(&near_zero, &targets, near_zero.len()).unwrap();
        let query = [min * 3.0];
        // Both values have nonzero scaled coordinates, but their difference
        // rounds to zero when scaled. The fallback must catch it.
        assert!(fitted.validate_query_scaling(&query).is_ok());
        assert!(!all_distances_safe_in_fitted_box(&query, &fitted.scales));
        assert_eq!(fitted.predict(&[query.to_vec()]), Err(KnnError::NumericOverflow));

        let opposite = vec![vec![-1.0, -1.0]; 32];
        let fitted = KnnRegressor::fit(&opposite, &targets, opposite.len()).unwrap();
        assert!(!all_distances_safe_in_fitted_box(&[f64::MAX; 2], &fitted.scales));
        assert_eq!(fitted.predict(&[vec![f64::MAX; 2]]), Err(KnnError::NumericOverflow));
    }

    #[test]
    fn all_neighbor_certificate_matches_scans_across_float_scales() {
        let mut seed = 0x36f5_000c_1998_715au64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for i in 0..640 {
            let scale = f64::from_bits(match i % 8 {
                0 => 1,
                1 => 1.0f64.to_bits(),
                2 => 2.0f64.to_bits(),
                3 => f64::MAX.to_bits(),
                _ => (random() & 0x7fef_ffff_ffff_ffff).max(1),
            });
            let width = 1 + i % 9;
            let n = [15, 16, 33, 64][i % 4];
            let mut x = vec![vec![scale; width]; n];
            for row in &mut x[1..] {
                for a in row {
                    let s = if random() & 1 != 0 { -1.0 } else { 1.0 };
                    *a = s * (random() % 17) as f64 / 16.0;
                    *a *= scale;
                }
            }
            let y = (0..n).map(|j| j as f64 - 5.0).collect::<Vec<_>>();
            let Ok(fitted) = KnnRegressor::fit(&x, &y, n) else { continue; };
            let mut queries = x.iter().step_by(3).cloned().collect::<Vec<_>>();
            queries.push(vec![0.0; width]);
            queries.push(vec![f64::from_bits(1); width]);
            queries.push(vec![f64::MAX; width]);
            for row in queries {
                let direct = fitted.validate_query_scaling(&row)
                    .and_then(|()| fitted.visit_distances(&row, |_, _| {}))
                    .and_then(|()| exact_mean::checked_mean(y.iter().copied(), n))
                    .map(f64::to_bits);
                let applied = fitted.predict(&[row]).map(|p| p[0].to_bits());
                assert_eq!(applied, direct, "case {i}");
            }
        }
    }

    #[test]
    fn compact_fitted_rows_preserve_coordinate_order_and_owned_values() {
        let mut training = [[2.0, -0.0, 1.0], [-2.0, 3.0, 1.0], [2.0, 3.0, -1.0]].map(Vec::from);
        let model = KnnRegressor::fit(&training, &[10.0, 20.0, 30.0], 1).unwrap();
        let cloned = model.clone();
        training[1].fill(0.0);
        let query = [[-2.0, 3.0, 1.0], [2.0, -0.0, 1.0], [2.0, 3.0, -1.0]].map(Vec::from);
        assert_eq!(cloned.predict(&query).unwrap(), [20.0, 10.0, 30.0]);
        assert_eq!(format!("{cloned:?}"), "KnnRegressor { training: [[2.0, -0.0, 1.0], [-2.0, 3.0, 1.0], [2.0, 3.0, -1.0]], targets: [10.0, 20.0, 30.0], scales: [2.0, 3.0, 1.0], k: 1 }");
    }

    #[test]
    fn fit_underflow_guard_matches_direct_rounding_at_subnormal_ties() {
        let unit = f64::from_bits(1);
        let mut scales = vec![1.0, f64::from_bits(2.0_f64.to_bits() - 1), 2.0, f64::MAX];
        scales.extend((1024..2047).step_by(5).map(|e| f64::from_bits((e as u64) << 52)));
        for scale in scales {
            let bound = scale * unit;
            for bits in [1, 2, (bound.to_bits() / 2).max(1), bound.to_bits().max(1), bound.to_bits() + 1] {
                let value = f64::from_bits(bits);
                let mut rows = vec![vec![scale]; 33];
                rows[32][0] = -value;
                assert_eq!(training_scale_underflows(&rows, &[scale]), value / scale == 0.0);
            }
        }
        let mut rows = vec![vec![2.0]; 33];
        rows[32][0] = unit;
        assert!(matches!(KnnRegressor::fit(&rows, &[0.0; 33], 2), Err(KnnError::NumericOverflow)));
        rows[32][0] = f64::from_bits(2);
        assert!(KnnRegressor::fit(&rows, &[0.0; 33], 2).is_ok());
    }

    #[test]
    fn small_streaming_matches_full_stable_distance_sort_with_signed_ties() {
        let mut state = 42263_u64;
        for n in [64_usize, 65, 103, 1024] {
            let train: Vec<_> = (0..n).map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                vec![((state >> 32) % 41) as f64 - 20.0]
            }).collect();
            let targets: Vec<_> = (0..n).map(|i| match i % 7 {
                0 => -0.0,
                1 => f64::MAX,
                2 => -f64::MAX,
                3 => f64::from_bits(3),
                _ => i as f64,
            }).collect();
            let query: Vec<_> = (-52..=52).map(|i| vec![i as f64 / 2.0]).collect();
            for k in [3, 4] {
                let model = KnnRegressor::fit(&train, &targets, k).unwrap();
                for row in &query {
                    let mut all = Vec::new();
                    model.visit_distances(row, |i, d| all.push((d.to_bits(), i))).unwrap();
                    all.sort_unstable();
                    let expected = exact_mean::checked_mean(
                        all[..k].iter().map(|&(_, i)| targets[i]), k,
                    ).map(f64::to_bits);
                    assert_eq!(model.predict(&[row.clone()]).map(|v| v[0].to_bits()), expected);
                }
            }
        }
    }

    #[test]
    fn small_streaming_checks_every_distance_even_after_perfect_matches() {
        let query = 1e-23_f64;
        let late = f64::from_bits(query.to_bits() + 1);
        let mut training = vec![vec![query]; 64];
        training[61][0] = 1e300;
        training[63][0] = late;
        for k in [3, 4] {
            let model = KnnRegressor::fit(&training, &[1.0; 64], k).unwrap();
            assert_eq!(model.predict(&[vec![query]]), Err(KnnError::NumericOverflow));
        }
    }

    #[test]
    fn streaming_pair_keeps_training_order_on_ties_and_checks_late_distances() {
        let training = [[-1.0], [1.0], [1.0], [-1.0], [-1.0], [1.0], [1.0], [-1.0]].map(Vec::from);
        let model = KnnRegressor::fit(&training, &[2.0, 4.0, 100.0, 8.0, 9.0, 10.0, 11.0, 12.0], 2).unwrap();
        assert_eq!(model.predict(&[vec![0.0]]).unwrap(), [3.0]);

        let query = 1e-23_f64;
        let late = f64::from_bits(query.to_bits() + 1);
        let training = [[query], [query], [1e300], [query], [query], [query], [query], [late]].map(Vec::from);
        let model = KnnRegressor::fit(&training, &[1.0; 8], 2).unwrap();
        assert_eq!(model.predict(&[vec![query]]), Err(KnnError::NumericOverflow));
    }
}
