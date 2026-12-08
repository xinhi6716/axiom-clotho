//! Conditional forward current bounds from inverse anchors on one static branch.
//!
//! Each box must contain a *jointly attained* (terminal voltage, signed
//! current) point on the same single-valued, nondecreasing I(V) and in the
//! same parameter cell. A projected inverse interval alone does not establish
//! attainment: a monotone branch can jump across an entire density band.
//! These are outer bounds, not fitted values or evidence that a branch exists.

/// Closed finite intervals in amperes (signed) and volts, respectively.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InverseAnchorBand {
    pub current_a: [f64; 2],
    pub voltage_v: [f64; 2],
}

fn ordered([lo, hi]: [f64; 2]) -> bool {
    lo.is_finite() && hi.is_finite() && lo <= hi
}

// Avoid representing the same physical zero differently after a permutation.
fn canonical_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Reusable index for external voltage queries on a single parameter cell.
/// Build in O(n log n) time and O(n) space; then query in O(log n) time.
#[derive(Clone, Debug)]
pub struct ForwardCurrentEnvelope {
    // Sorted upper voltage endpoints and prefix maxima of lower currents.
    below: Vec<(f64, f64)>,
    // Sorted lower voltage endpoints and suffix minima of upper currents.
    above: Vec<(f64, f64)>,
}

impl ForwardCurrentEnvelope {
    /// No sample order is assumed. Check finite ordered boxes, then reject
    /// pairs whose voltage order is forced but whose current order is
    /// impossible. Touching anchor boxes also cannot force different currents
    /// in the *wrong* order at one shared voltage on a single-valued graph.
    /// This check is not a certificate of a joint physical parameter fit.
    pub fn new(anchors: &[InverseAnchorBand]) -> Result<Self, String> {
        let mut below = Vec::with_capacity(anchors.len());
        let mut above = Vec::with_capacity(anchors.len());
        for (index, row) in anchors.iter().enumerate() {
            if !ordered(row.current_a) || !ordered(row.voltage_v) {
                return Err(format!("inverse anchor {index}: nonfinite or reversed interval"));
            }
            below.push((row.voltage_v[1], row.current_a[0]));
            above.push((row.voltage_v[0], row.current_a[1]));
        }
        // Sort only the two endpoint indices, never a presumed physical
        // order of overlapping rows. No midpoint, subtraction, or epsilon.
        below.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        above.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for j in 1..below.len() {
            below[j].1 = below[j].1.max(below[j - 1].1);
        }
        let mut ends = 0;
        for &(v_lo, i_hi) in &above {
            while ends < below.len() && below[ends].0 <= v_lo {
                ends += 1;
            }
            if ends > 0 && below[ends - 1].1 > i_hi {
                return Err("inverse anchors force conflicting currents on one monotone branch".into());
            }
        }
        for j in (1..above.len()).rev() {
            above[j - 1].1 = above[j - 1].1.min(above[j].1);
        }
        Ok(Self { below, above })
    }

    /// Bound the signed current at any realized voltage in the entire query
    /// band. Only a box *strictly* below/above that band tightens its lower/
    /// upper side. Touching or overlapping boxes supply neither witness.
    /// An absent side is None; no input endpoint is carried into that side.
    pub fn bracket(&self, query_v: [f64; 2]) -> Result<[Option<f64>; 2], String> {
        if !ordered(query_v) {
            return Err("query voltage must be a finite ordered interval in volts".into());
        }
        let n_below = self.below.partition_point(|&(upper_v, _)| upper_v < query_v[0]);
        let first_above = self.above.partition_point(|&(lower_v, _)| lower_v <= query_v[1]);
        let low = n_below.checked_sub(1).map(|j| canonical_zero(self.below[j].1));
        let high = self.above.get(first_above).map(|&(_, cap)| canonical_zero(cap));
        if matches!((low, high), (Some(l), Some(h)) if l > h) {
            return Err("empty intersection of simultaneous forward current bounds".into());
        }
        Ok([low, high])
    }
}

/// One-shot version of [`ForwardCurrentEnvelope::bracket`]. Empty anchors
/// mean no finite evidence on either side, not zero current.
pub fn forward_current_bracket(
    anchors: &[InverseAnchorBand],
    query_v: [f64; 2],
) -> Result<[Option<f64>; 2], String> {
    ForwardCurrentEnvelope::new(anchors)?.bracket(query_v)
}

/// Outer hull over *alternative* surviving parameter cells. The hull loses
/// possible interior gaps. A side is finite only if every cell bounds that
/// side. Do not drop a cell just because its current band is incomplete.
/// No surviving alternatives is an error, not an unrestricted prediction.
pub fn combine_forward_brackets(
    points: &[[Option<f64>; 2]],
) -> Result<[Option<f64>; 2], String> {
    let (first, rest) = points.split_first().ok_or("no alternative forward cells")?;
    for (index, &[lo, hi]) in points.iter().enumerate() {
        if lo.is_some_and(|x| !x.is_finite())
            || hi.is_some_and(|x| !x.is_finite())
            || matches!((lo, hi), (Some(l), Some(h)) if l > h)
        {
            return Err(format!("alternative forward cell {index}: nonfinite or reversed current bounds"));
        }
    }
    let [mut low, mut high] = *first;
    for &[lo, hi] in rest {
        low = low.zip(lo).map(|(a, b)| a.min(b));
        high = high.zip(hi).map(|(a, b)| a.max(b));
    }
    Ok([low.map(canonical_zero), high.map(canonical_zero)])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(v: [f64; 2], i: [f64; 2]) -> InverseAnchorBand {
        InverseAnchorBand { voltage_v: v, current_a: i }
    }

    fn p(v: f64, i: f64) -> InverseAnchorBand {
        b([v; 2], [i; 2])
    }

    #[test]
    fn signed_intervals_and_permutations_use_outer_endpoints() {
        let mut row = [
            b([-6., -5.], [-11., -8.]),
            b([-4.8, -4.], [-9., -4.]),
            b([-2.9, -2.], [-6., -2.]),
            p(0., 0.),
        ];
        for _ in 0..4 {
            let env = ForwardCurrentEnvelope::new(&row).unwrap();
            assert_eq!(env.bracket([-3.2, -3.]).unwrap(), [Some(-9.), Some(-2.)]);
            // Both near anchor boxes touch the query; their midpoints are
            // strictly outside and would give two unjustified improvements.
            assert_eq!(env.bracket([-4., -2.9]).unwrap(), [Some(-11.), Some(0.)]);
            row.rotate_left(1);
        }
    }

    #[test]
    fn endpoint_contact_overlap_and_singleton_are_not_query_witnesses() {
        let rows = [p(-3., -9.), b([-2., 1.], [-6., 3.]), p(2., 6.), p(4., 8.)];
        assert_eq!(forward_current_bracket(&rows, [1., 2.]).unwrap(), [Some(-9.), Some(8.)]);
        assert_eq!(forward_current_bracket(&rows, [-3., 4.]).unwrap(), [None, None]);
        assert_eq!(forward_current_bracket(&[p(0., 2.)], [0.; 2]).unwrap(), [None, None]);
        // Two strictly separated equal-current witnesses can enclose zero
        // width; this is not imputing the current at an equal voltage.
        assert_eq!(forward_current_bracket(&[p(-1., 3.), p(1., 3.)], [0.; 2]).unwrap(),
                   [Some(3.), Some(3.)]);
    }

    #[test]
    fn no_extrapolated_current_on_missing_side() {
        let rows = [b([-2., -1.], [-7., -2.]), b([1., 3.], [1., 6.])];
        assert_eq!(forward_current_bracket(&rows, [4., 5.]).unwrap(), [Some(1.), None]);
        assert_eq!(forward_current_bracket(&rows, [-5., -3.]).unwrap(), [None, Some(-2.)]);
        assert_eq!(forward_current_bracket(&[], [0.; 2]).unwrap(), [None, None]);
    }

    #[test]
    fn contradictions_are_not_converted_to_predictions() {
        let bad = [p(-3., 3.), b([-2., 2.], [-10., 10.]), p(3., -3.)];
        assert!(forward_current_bracket(&bad, [0.; 2]).is_err()); // lower > upper
        assert!(forward_current_bracket(&bad, [10.; 2]).is_err()); // still inconsistent
        let tied = [b([-1., 0.], [5., 7.]), b([0., 2.], [1., 2.])];
        assert!(ForwardCurrentEnvelope::new(&tied).is_err());
        assert!(ForwardCurrentEnvelope::new(&[p(-0., 1.), p(0., 2.)]).is_err());
        // Overlap permits reversed noisy midpoint order: it is not a forced
        // order, and must not generate a contradiction.
        assert!(ForwardCurrentEnvelope::new(&[
            b([0., 8.], [0., 10.]), b([0., 2.], [9., 11.])
        ]).is_ok());
        assert!(ForwardCurrentEnvelope::new(&[b([0., 1.], [2., 4.]), p(1., 3.)]).is_ok());
    }

    #[test]
    fn invalid_rows_queries_and_alternatives_fail_closed() {
        assert!(forward_current_bracket(&[b([1., 2.], [4., 3.])], [-8.; 2]).is_err());
        assert!(forward_current_bracket(&[b([2., 1.], [1., 3.])], [0.; 2]).is_err());
        assert!(forward_current_bracket(&[b([0., f64::INFINITY], [0.; 2])], [0.; 2]).is_err());
        assert!(forward_current_bracket(&[b([0.; 2], [f64::NAN, 0.])], [0.; 2]).is_err());
        for q in [[1., 0.], [0., f64::INFINITY], [f64::NAN, 0.]] {
            assert!(forward_current_bracket(&[], q).is_err());
        }
        assert!(combine_forward_brackets(&[]).is_err());
        for bad in [
            [Some(1.), Some(0.)], [Some(f64::NEG_INFINITY), None], [None, Some(f64::NAN)]
        ] {
            // The second row must still be validated after an unbounded cell.
            assert!(combine_forward_brackets(&[[None, None], bad]).is_err());
        }
    }

    #[test]
    fn adjacent_floats_extremes_and_zero_have_no_tolerance_or_overflow() {
        let eps = f64::from_bits(1);
        let rows = [p(-eps, -f64::MAX), p(0., 0.), p(eps, f64::MAX)];
        assert_eq!(forward_current_bracket(&rows, [-0., 0.]).unwrap(),
                   [Some(-f64::MAX), Some(f64::MAX)]);
        let z = forward_current_bracket(&[p(-1., -0.), p(1., 0.)], [0.; 2]).unwrap();
        assert_eq!(z.map(|i| i.unwrap().to_bits()), [0, 0]);
    }

    #[test]
    fn alternatives_hull_keeps_gaps_unasserted_and_missing_sides_open() {
        let a = [Some(-5.), Some(-4.)];
        let b = [Some(4.), Some(5.)];
        assert_eq!(combine_forward_brackets(&[a, b]).unwrap(), [Some(-5.), Some(5.)]);
        assert_eq!(combine_forward_brackets(&[b, [None, Some(-4.)]]).unwrap(), [None, Some(5.)]);
        assert_eq!(combine_forward_brackets(&[[Some(-5.), None], b]).unwrap(), [Some(-5.), None]);
        assert_eq!(combine_forward_brackets(&[[None, Some(-4.)], [Some(4.), None]]).unwrap(),
                   [None, None]);
        assert_eq!(combine_forward_brackets(&[a, [None, None], b]).unwrap(), [None, None]);
    }

    #[test]
    fn independent_pair_feasibility_oracle_including_touching_and_ties() {
        // All rectangles with endpoints in {-1,0,1}. Enumerate their possible
        // joint witnesses on the finer half-grid, rather than applying the
        // algorithm's endpoint contradiction rule.
        let small = [-1., 0., 1.];
        let fine = [-1., -0.5, 0., 0.5, 1.];
        let mut boxes = Vec::new();
        for &v in &small {
            for &w in &small {
                for &i in &small {
                    for &j in &small {
                        if v <= w && i <= j {
                            let pts: Vec<_> = fine.iter().flat_map(|&x| fine.map(|y| (x, y)))
                                .filter(|&(x, y)| v <= x && x <= w && i <= y && y <= j).collect();
                            boxes.push((b([v, w], [i, j]), pts));
                        }
                    }
                }
            }
        }
        let mut checks = 0;
        for (one, pts1) in &boxes {
            for (two, pts2) in &boxes {
                let exists = pts1.iter().any(|&(x, y)| pts2.iter().any(|&(u, z)| {
                    (x < u && y <= z) || (x > u && y >= z) || (x == u && y == z)
                }));
                assert_eq!(ForwardCurrentEnvelope::new(&[*one, *two]).is_ok(), exists);
                checks += 1;
            }
        }
        assert_eq!(checks, 1_296);
    }

    #[test]
    fn constructed_monotone_worlds_enclose_every_realized_query_knot() {
        // 126 discrete signed, nondecreasing shapes; arbitrary plateaus and
        // jumps, no fitted functional form. Omit the queried anchor, widen the
        // other V/I boxes independently by mask, reverse input order, and
        // test both single voltages and bands including neighbouring knots.
        let grid = [-4., -2., 0., 2., 4.];
        let mut checks = 0;
        for code in 0..3125 {
            let mut t = code;
            let ys: [f64; 5] = std::array::from_fn(|_| {
                let y = (t % 5) as f64 - 2.;
                t /= 5;
                y
            });
            if ys.windows(2).any(|pair| pair[0] > pair[1]) { continue; }
            for mask in 0..32 {
                let bit = |j: usize| ((mask >> (j % 5)) & 1) as f64;
                for (omit, &center) in grid.iter().enumerate() {
                    let anchors: Vec<_> = (0..5).rev().filter(|&j| j != omit).map(|j| {
                        let (v, i) = (grid[j], ys[j]);
                        b([v - 2. * bit(j), v + 2. * bit(j + 2)],
                          [i - bit(j + 1), i + bit(j + 3)])
                    }).collect();
                    let env = ForwardCurrentEnvelope::new(&anchors).unwrap();
                    for width in [0., 1., 2.] {
                        let q = [center - width, center + width];
                        let [lo, hi] = env.bracket(q).unwrap();
                        for (&v, &i) in grid.iter().zip(&ys) {
                            if q[0] <= v && v <= q[1] {
                                assert!(lo.map_or(true, |x| x <= i) && hi.map_or(true, |x| i <= x));
                            }
                        }
                        // No side is finite without a strict separated-voltage witness.
                        assert_eq!(lo.is_some(), anchors.iter().any(|r| r.voltage_v[1] < q[0]));
                        assert_eq!(hi.is_some(), anchors.iter().any(|r| r.voltage_v[0] > q[1]));
                        checks += 1;
                    }
                }
            }
        }
        assert_eq!(checks, 60_480);
    }
}
