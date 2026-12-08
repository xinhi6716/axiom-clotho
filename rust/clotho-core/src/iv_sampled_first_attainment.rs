//! First **sampled** signed-current threshold attainment on one declared,
//! nonempty branch in acquisition order. The knot roster and threshold are
//! fixed before observing the held curve. This is not an interpolated crossing,
//! a physical SET/RESET event, or a confidence region.

/// Outer support for one parameter alternative. A feasible no-hit is a
/// separate outcome, not the last ordinal. Gaps in the ordinal set matter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FirstAttainment {
    /// Zero-based positions in the supplied acquisition order, sorted and unique.
    pub candidate_ordinals: Vec<usize>,
    pub no_hit_possible: bool,
}

impl FirstAttainment {
    /// Membership in the computed outer support. `None` denotes **no hit
    /// on this roster**, not a missing observed outcome. Positive membership
    /// need not be physically attainable in a correlated model.
    pub fn contains(&self, first_hit: Option<usize>) -> bool {
        match first_hit {
            Some(k) => self.candidate_ordinals.binary_search(&k).is_ok(),
            None => self.no_hit_possible,
        }
    }
}

/// Returns all first-hit indices for the Cartesian product of the supplied
/// closed current intervals. `I >= threshold_a` is applied to signed amperes:
/// there is no absolute value or automatic reversal for a negative threshold.
/// A missing endpoint means the real current is unbounded on that side.
///
/// Index `k` is possible iff its interval contains some qualifying current
/// and every previous interval contains a strictly subthreshold value.
/// No-hit remains possible iff all intervals have a subthreshold value.
/// These conditions are exact for independent current choices, and are only
/// necessary when knots share a physical parameter, monotone law, or history.
/// Apply *per shared parameter alternative*, not to a pointwise hull over
/// alternatives. Empty branch rosters are not observed no-hits. O(n) time.
pub fn first_attainment(
    bounds: &[[Option<f64>; 2]],
    threshold_a: f64,
) -> Result<FirstAttainment, String> {
    if !threshold_a.is_finite() {
        return Err("sampled current threshold must be finite".into());
    }
    if bounds.is_empty() {
        return Err("sampled first attainment requires a nonempty knot roster".into());
    }

    let mut candidate_ordinals = Vec::new();
    let mut prefix_can_miss = true;
    for (k, &[lo, hi]) in bounds.iter().enumerate() {
        // Do not stop validating after a forced hit: malformed trailing input
        // is not evidence for any prediction on the declared branch.
        validate_current([lo, hi], k)?;
        if prefix_can_miss && hi.map_or(true, |x| x >= threshold_a) {
            candidate_ordinals.push(k);
        }
        prefix_can_miss &= lo.map_or(true, |x| x < threshold_a);
    }

    Ok(FirstAttainment {
        candidate_ordinals,
        no_hit_possible: prefix_can_miss,
    })
}

fn validate_current([lo, hi]: [Option<f64>; 2], k: usize) -> Result<(), String> {
    if lo.is_some_and(|x| !x.is_finite())
        || hi.is_some_and(|x| !x.is_finite())
        || matches!((lo, hi), (Some(l), Some(h)) if l > h)
    {
        return Err(format!("current interval at ordinal {k} is nonfinite or reversed"));
    }
    Ok(())
}

// The missing side is nonrestrictive under max of lower / min of upper bounds.
fn restrict(
    a: Option<f64>, b: Option<f64>, combine: fn(f64, f64) -> f64,
) -> Option<f64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(combine(x, y)),
        _ => a.or(b),
    }
}

/// First sampled attainment on one *static nondecreasing* branch, with current
/// bands and registered voltage windows in acquisition order. The only order
/// imposed is `I_i <= I_j` whenever `q_i.upper <= q_j.lower`. In particular,
/// repeated *fixed* voltages have the same current. Overlapping windows do not
/// permit a midpoint order. No continuity or slew/history transfer is assumed.
///
/// Exact for this forced-order model; still outer for a specific physical law
/// or common parameter cell. `Ok(None)` means no ordered current assignment
/// respects all bands, not "no first hit". A no-hit is carried by a
/// nonempty support. Malformed inputs are errors. O(n log n) time, O(n) space.
pub fn first_attainment_static(
    query_v: &[[f64; 2]],
    bounds: &[[Option<f64>; 2]],
    threshold_a: f64,
) -> Result<Option<FirstAttainment>, String> {
    if !threshold_a.is_finite() || query_v.is_empty() || query_v.len() != bounds.len() {
        return Err("static attainment requires a finite threshold and a shared nonempty roster".into());
    }

    // At lower voltage collect all predecessor lower currents. At higher
    // voltage collect all successor upper currents. The forced interval order
    // is transitive already, so one pair of endpoint indices suffices.
    let mut pred: Vec<(f64, Option<f64>)> = Vec::with_capacity(bounds.len());
    let mut succ: Vec<(f64, Option<f64>)> = Vec::with_capacity(bounds.len());
    for (k, (&[vl, vh], &current)) in query_v.iter().zip(bounds).enumerate() {
        if !vl.is_finite() || !vh.is_finite() || vl > vh {
            return Err(format!("query voltage interval at ordinal {k} is nonfinite or reversed"));
        }
        validate_current(current, k)?;
        pred.push((vh, current[0]));
        succ.push((vl, current[1]));
    }
    pred.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    succ.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    for i in 1..pred.len() {
        pred[i].1 = restrict(pred[i - 1].1, pred[i].1, f64::max);
    }
    for i in (1..succ.len()).rev() {
        succ[i - 1].1 = restrict(succ[i].1, succ[i - 1].1, f64::min);
    }

    let mut out = FirstAttainment { candidate_ordinals: Vec::new(), no_hit_possible: true };
    let mut largest_earlier_lower_v = f64::NEG_INFINITY;
    for (k, (&[vl, vh], &[own_lo, own_hi])) in query_v.iter().zip(bounds).enumerate() {
        let p = pred.partition_point(|&(v, _)| v <= vl);
        let s = succ.partition_point(|&(v, _)| v < vh);
        let lo = restrict(own_lo, p.checked_sub(1).and_then(|j| pred[j].1), f64::max);
        let hi = restrict(own_hi, succ.get(s).and_then(|entry| entry.1), f64::min);
        if matches!((lo, hi), (Some(l), Some(h)) if l > h) {
            return Ok(None);
        }

        // For first hit k, set k and its upward closure at least to t.
        // No earlier sample may lie in that closure. The propagated minima
        // otherwise witness all earlier misses (missing lower = sufficiently
        // small real value). Feasible propagated bands handle the other knots.
        if out.no_hit_possible && hi.map_or(true, |h| h >= threshold_a)
            && vh > largest_earlier_lower_v
        {
            out.candidate_ordinals.push(k);
        }
        out.no_hit_possible &= lo.map_or(true, |l| l < threshold_a);
        largest_earlier_lower_v = largest_earlier_lower_v.max(vl);
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    type Bound = [Option<f64>; 2];

    fn b(lo: f64, hi: f64) -> Bound {
        [Some(lo), Some(hi)]
    }

    #[test]
    fn preserve_holes_no_hit_ambiguity_and_actual_acquisition_order() {
        // Ordinals one and three cannot be the first hit; the prefix at
        // ordinal two can either have hit already, or still be below.
        let mut branch = [b(-5., 2.), b(-9., -8.), [None, Some(4.)], b(-8., -4.)];
        let a = first_attainment(&branch, 2.).unwrap();
        assert_eq!(a.candidate_ordinals, [0, 2]);
        assert!(a.contains(None) && a.contains(Some(2)) && !a.contains(Some(1)));
        branch.reverse();
        let a = first_attainment(&branch, 2.).unwrap();
        assert_eq!(a.candidate_ordinals, [1, 3]);
        assert!(a.contains(None));
    }

    #[test]
    fn a_closed_equality_forces_a_hit_and_blocks_only_later_positions() {
        let branch = [b(-9., -6.), [None, Some(-4.)], b(-4., -4.), [None, None]];
        let a = first_attainment(&branch, -4.).unwrap();
        assert_eq!(a.candidate_ordinals, [1, 2]);
        assert!(!a.contains(None) && !a.contains(Some(0)) && !a.contains(Some(3)));
        assert_eq!(first_attainment(&[b(-9., -8.)], -4.).unwrap(),
                   FirstAttainment { candidate_ordinals: vec![], no_hit_possible: true });
    }

    #[test]
    fn absent_sides_are_unbounded_not_implicit_zeros() {
        let a = first_attainment(&[[None, None], [Some(2.), None]], 1.).unwrap();
        assert_eq!(a.candidate_ordinals, [0, 1]);
        assert!(!a.no_hit_possible);
        let a = first_attainment(&[[None, None], [None, Some(-5.)]], -4.).unwrap();
        assert_eq!(a.candidate_ordinals, [0]);
        assert!(a.no_hit_possible);
        let a = first_attainment(&[[None, None]; 3], f64::MAX).unwrap();
        assert_eq!(a.candidate_ordinals, [0, 1, 2]);
        assert!(a.no_hit_possible);
    }

    #[test]
    fn adjacent_floats_and_signed_zero_use_no_tolerance() {
        let up = f64::from_bits(1);
        let branch = [b(-up, -up), b(-0., 0.), b(up, up)];
        for zero in [-0., 0.] {
            assert_eq!(first_attainment(&branch, zero).unwrap(),
                       FirstAttainment { candidate_ordinals: vec![1], no_hit_possible: false });
        }
        assert_eq!(first_attainment(&branch, up).unwrap().candidate_ordinals, [2]);
        assert_eq!(first_attainment(&branch, -up).unwrap().candidate_ordinals, [0]);
    }

    #[test]
    fn validate_every_ordinal_even_after_guaranteed_attainment() {
        assert!(first_attainment(&[], 0.).is_err());
        for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert!(first_attainment(&[b(0., 0.)], x).is_err());
            for invalid in [[Some(x), None], [None, Some(x)]] {
                assert!(first_attainment(&[b(1., 1.), invalid], 1.).is_err());
            }
        }
        assert!(first_attainment(&[b(1., 1.), b(3., 2.)], 1.).is_err());
    }

    #[test]
    fn exhaustively_matches_enumerated_signed_waveforms() {
        // Integer endpoints -1..1 and the real-valued unbounded wings are
        // represented by -2..2. This witness lattice realizes every relevant
        // hit/miss state at the three registered thresholds on every interval.
        let grid = [-2., -1., 0., 1., 2.];
        let mut possible_bounds = vec![[None, None]];
        for x in [-1., 0., 1.] {
            possible_bounds.extend([[None, Some(x)], [Some(x), None]]);
            for y in [-1., 0., 1.] {
                if x <= y {
                    possible_bounds.push(b(x, y));
                }
            }
        }
        assert_eq!(possible_bounds.len(), 13);
        let mut checked = 0usize;
        for &b0 in &possible_bounds {
            for &b1 in &possible_bounds {
                for &b2 in &possible_bounds {
                    for t in [-1., 0., 1.] {
                        let intervals = [b0, b1, b2];
                        let mut witnessed = [false; 4];
                        for &a in &grid {
                            for &b in &grid {
                                for &c in &grid {
                                    let path = [a, b, c];
                                    if path.iter().zip(intervals).all(|(&x, [l, h])| {
                                        l.map_or(true, |v| x >= v) && h.map_or(true, |v| x <= v)
                                    }) {
                                        let idx = path.iter().position(|&x| x >= t).unwrap_or(3);
                                        witnessed[idx] = true;
                                    }
                                }
                            }
                        }
                        let got = first_attainment(&intervals, t).unwrap();
                        let want: Vec<_> = (0..3).filter(|&k| witnessed[k]).collect();
                        assert_eq!(got.candidate_ordinals, want, "{intervals:?} at {t}");
                        assert_eq!(got.no_hit_possible, witnessed[3], "{intervals:?} at {t}");
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 6591);
    }
    #[test]
    fn fixed_revisits_touching_and_ambiguous_windows_are_distinct() {
        let all = [[None, None]; 3];
        let q = [[-0., 0.], [2., 2.], [0., -0.]];
        assert_eq!(first_attainment(&all, 0.).unwrap().candidate_ordinals, [0, 1, 2]);
        let static_hits = first_attainment_static(&q, &all, 0.).unwrap().unwrap();
        assert_eq!(static_hits.candidate_ordinals, [0, 1]);
        assert!(static_hits.no_hit_possible);
        // A contradiction is not a no-hit, and is detected even after index
        // zero would itself have been a certain hit.
        let conflict = [b(3., 3.), [None, None], b(2., 2.)];
        assert_eq!(first_attainment_static(&q, &conflict, 0.).unwrap(), None);

        // Upper of later = lower of earlier: a later hit would force
        // the earlier sample to qualify, despite nonidentical windows.
        let q = [[1., 2.], [-2., 1.]];
        assert_eq!(first_attainment_static(&q, &all[..2], 0.).unwrap().unwrap().candidate_ordinals, [0]);
        // Changing one bound to create actual overlap removes that order.
        let q = [[1., 2.], [-2., f64::from_bits(1.0f64.to_bits() + 1)]];
        assert_eq!(first_attainment_static(&q, &all[..2], 0.).unwrap().unwrap().candidate_ordinals, [0, 1]);
    }

    #[test]
    fn propagated_closed_currents_and_infeasibility_across_acquisition_order() {
        // A future lower-voltage sample already requires current at least t;
        // it forces an earlier higher-voltage sample to hit at t or above.
        let q = [[1., 1.], [0., 0.], [2., 2.]];
        let i = [[None, None], [Some(-1.), None], [None, None]];
        assert_eq!(first_attainment_static(&q, &i, -1.).unwrap().unwrap(),
                   FirstAttainment { candidate_ordinals: vec![0], no_hit_possible: false });
        // A higher-voltage cap contradicts a remote lower bound.
        let incompatible = [[None, Some(-2.)], [Some(-1.), None], [None, None]];
        assert_eq!(first_attainment_static(&q, &incompatible, -1.).unwrap(), None);
        for bad in [[1., 0.], [f64::NEG_INFINITY, 0.], [0., f64::NAN]] {
            assert!(first_attainment_static(&[q[0], q[1], bad], &incompatible, 0.).is_err());
        }
        assert!(first_attainment_static(&q, &[i[0], i[1], [Some(f64::INFINITY), None]], -1.).is_err());
        assert!(first_attainment_static(&q, &i[..2], -1.).is_err());
        assert!(first_attainment_static(&[], &[], -1.).is_err());
        assert!(first_attainment_static(&q, &i, f64::NAN).is_err());
    }

    #[test]
    fn static_support_matches_exhaustive_order_compatible_waveforms() {
        let volts = [[-1.,-1.], [0.,0.], [1.,1.], [-1.,0.], [0.,1.], [-1.,1.]];
        let currents = [[None,None], [None,Some(-1.)], [Some(1.),None],
                        b(-1.,0.), b(0.,1.), b(0.,0.)];
        let thresholds = [-1.,0.,1.];
        let mut paths = Vec::new();
        let mut hit_masks = [[0u128; 4]; 3];
        for x in [-2.,-1.,0.,1.,2.] {
            for y in [-2.,-1.,0.,1.,2.] {
                for z in [-2.,-1.,0.,1.,2.] {
                    let path = [x,y,z];
                    let bit = 1u128 << paths.len();
                    for (k, &t) in thresholds.iter().enumerate() {
                        let first = path.iter().position(|&v| v >= t).unwrap_or(3);
                        hit_masks[k][first] |= bit;
                    }
                    paths.push(path);
                }
            }
        }
        let mut boxes = Vec::new();
        for a in currents { for b in currents { for c in currents {
            let bounds = [a,b,c];
            let mut mask = 0u128;
            for (j, path) in paths.iter().enumerate() {
                if path.iter().zip(bounds).all(|(&v,[l,h])|
                    l.map_or(true, |lo| lo <= v) && h.map_or(true, |hi| v <= hi)) {
                    mask |= 1u128 << j;
                }
            }
            boxes.push((bounds,mask));
        }}}
        let mut checked = 0usize;
        for a in volts { for b in volts { for c in volts {
            let q = [a,b,c];
            let mut order_mask = 0u128;
            for (j, path) in paths.iter().enumerate() {
                if (0..3).all(|r| (0..3).all(|s| q[r][1] > q[s][0] || path[r] <= path[s])) {
                    order_mask |= 1u128 << j;
                }
            }
            for &(bounds, mask) in &boxes {
                let witnesses = mask & order_mask;
                for (ti,&t) in thresholds.iter().enumerate() {
                    let got = first_attainment_static(&q, &bounds, t).unwrap();
                    let want = (witnesses != 0).then(|| FirstAttainment {
                        candidate_ordinals: (0..3).filter(|&k| witnesses & hit_masks[ti][k] != 0).collect(),
                        no_hit_possible: witnesses & hit_masks[ti][3] != 0,
                    });
                    assert_eq!(got, want, "voltage={q:?} current={bounds:?} threshold={t}");
                    checked += 1;
                }
            }
        }}}
        assert_eq!(checked, 139_968);
    }
}
