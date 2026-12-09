//! Held-triple prediction from three hard pair-conductance boxes on a passive
//! three-leaf tree. Single-branch terminal conductances are fixed points.
//! All observations refer to one corrected port, one bias, unchanged ohmic
//! leaves and open inactive branches. This is a deterministic feasible set,
//! not a statistical confidence interval. Unknown singleton uncertainty,
//! shared measurement errors, or different inactive branch conditions need a
//! different model; no midpoint, independent Gaussian error or tolerance fit
//! is substituted here.
use crate::iv_shared_lead_heterogeneous::PairFitBox;
use crate::iv_shared_lead_tree::TREE_PAIR_ARMS;
use std::cmp::Ordering;

/// A bracket for each end of a real closed interval: [[floor(L),ceil(L)],
/// [floor(U),ceil(U)]]. The true endpoints L,U are attained; their binary64
/// roundings need not be. A missing upper rounding means the finite value
/// exceeds f64::MAX, not that the physical range is unbounded.
pub type TreeBoxRange = [[Option<f64>; 2]; 2];

#[derive(Clone, Debug, PartialEq)]
pub struct ThreePairOrientation {
    /// The designated pair can have a strictly deeper split in at least one
    /// witness. If false, only the zero-extra-length star is possible here.
    pub positive_extra_possible: bool,
    /// Admissible trunk resistance for this designation.
    pub common_resistance_ohm: TreeBoxRange,
    /// Sharp conditional range of the unobserved all-on conductance.
    pub triple_s: TreeBoxRange,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThreePairBoxForecast {
    /// Slots are [AB, AC, BC]. A designation includes its zero-length
    /// refinement of the star; absence means no witness for that slot.
    pub orientations: [Option<ThreePairOrientation>; 3],
    pub star_compatible: bool,
    /// Union of all realizable orientations. None means no joint tree,
    /// although all three input boxes may qualify separately.
    pub triple_s: Option<TreeBoxRange>,
}

// Min or max of extended-positive values, preserving None=above MAX.
// Applying the same extremum separately to floors and ceils gives the exact
// directed bracket of min/max of the underlying values, even for a common bin.
fn extremal(x: Option<f64>, y: Option<f64>, min: bool) -> Option<f64> {
    let (a, b) = (x.unwrap_or(f64::INFINITY), y.unwrap_or(f64::INFINITY));
    if (min && a <= b) || (!min && a >= b) { x } else { y }
}

fn union_range(x: TreeBoxRange, y: TreeBoxRange) -> TreeBoxRange {
    std::array::from_fn(|side| {
        std::array::from_fn(|direction| extremal(x[side][direction], y[side][direction], side == 0))
    })
}

fn remaining_single(slot: usize) -> usize {
    let [i, j] = TREE_PAIR_ARMS[slot];
    3 - i - j
}

/// Interpret all inputs as exact binary64 numbers in siemens. Each closed
/// pair interval must lie fully inside (max(a,b), a+b] for its two fixed
/// singles. Invalid or partly outside boxes are rejected, not clipped;
/// this rejection alone is not evidence against a physical circuit.
///
/// For pair i, invert its box monotonically to I_i=[L_i,U_i] in ohms. In
/// orientation h the two cross pairs j,k must share the same trunk r in
/// [max(L_j,L_k), min(U_0,U_1,U_2)]. Its deeper pair path t lies in
/// [max(r,L_h),U_h]. These constraints are necessary and sufficient:
/// resistances r, t-r and positive private legs realize every witness.
/// The all-on value is H_r(P_h(t), c) where c is the third singleton.
/// H decreases in r and grows in either conductance; P_h decreases in t.
/// The sharp extrema thus have coordinates (r_max,U_h) for minimum and
/// (r_min,max(r_min,L_h)) for maximum. The convex coordinate domain and
/// continuous forward map give the entire closed interval between them.
///
/// If two different designations are feasible, the star is feasible too:
/// a designation different from an index attaining max(L_i) can exist only
/// if max(L_i)<=min(U_i). All orientation images then overlap at a star
/// witness. Consequently the overall interval contains no artificial gap.
pub fn forecast_three_pair_boxes(
    singles_s: [f64; 3],
    pairs_s: [[f64; 2]; 3],
) -> Result<ThreePairBoxForecast, String> {
    let fit = |i: usize| {
        let [a, b] = TREE_PAIR_ARMS[i];
        PairFitBox::new(singles_s[a], singles_s[b], pairs_s[i])
            .map_err(|e| format!("invalid tree pair box {}: {e}", ["AB", "AC", "BC"][i]))
    };
    let b = [fit(0)?, fit(1)?, fit(2)?];
    let mut min_hi = 0;
    let mut max_lo = 0;
    for i in 1..3 {
        if b[i].hi.cmp_root(&b[min_hi].hi) == Ordering::Less { min_hi = i; }
        if b[i].lo.cmp_root(&b[max_lo].lo) == Ordering::Greater { max_lo = i; }
    }
    let upper_trunk = &b[min_hi].hi;
    let mut out = ThreePairBoxForecast {
        orientations: [None, None, None],
        star_compatible: b[max_lo].lo.cmp_root(upper_trunk) != Ordering::Greater,
        triple_s: None,
    };
    for h in 0..3 {
        let (j, k) = ((h + 1) % 3, (h + 2) % 3);
        let active = if b[j].lo.cmp_root(&b[k].lo) == Ordering::Less { k } else { j };
        let lower_trunk = &b[active].lo;
        if lower_trunk.cmp_root(upper_trunk) == Ordering::Greater { continue; }
        let c = singles_s[remaining_single(h)];
        let min = upper_trunk.merged(b[h].pair_s[0], c)?;
        let max = if b[h].lo.cmp_root(lower_trunk) != Ordering::Less {
            lower_trunk.merged(b[h].pair_s[1], c)?
        } else {
            // At t=r the maximizer is a star. The cross-pair reading that
            // defines lower_trunk is already an input endpoint: collapsing
            // that measured pair avoids rounding P_h(r) or mixing radicals.
            lower_trunk.merged(b[active].pair_s[1], singles_s[remaining_single(active)])?
        };
        let range = [min, max];
        out.orientations[h] = Some(ThreePairOrientation {
            positive_extra_possible: b[h].hi.cmp_root(lower_trunk) == Ordering::Greater,
            common_resistance_ohm: [lower_trunk.resistance(), upper_trunk.resistance()],
            triple_s: range,
        });
        out.triple_s = Some(match out.triple_s {
            None => range,
            Some(previous) => union_range(previous, range),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Adjacent bracket of a positive, normal rational, certified by exact
    // integer comparison to the returned binary64 values on this fixture.
    fn check_rational(b: [Option<f64>; 2], n: u64, d: u64) {
        let [lo, hi] = b.map(Option::unwrap);
        let cmp = |x: f64| {
            let bits = x.to_bits();
            let shift = 1075 - (bits >> 52);
            assert!((1..=70).contains(&shift));
            let mant = (bits & ((1 << 52) - 1)) | (1 << 52);
            (u128::from(mant) * u128::from(d)).cmp(&(u128::from(n) << shift))
        };
        assert_ne!(cmp(lo), Ordering::Greater);
        assert_ne!(cmp(hi), Ordering::Less);
        if lo != hi {
            assert_eq!(lo.to_bits() + 1, hi.to_bits());
            assert_eq!(cmp(lo), Ordering::Less);
            assert_eq!(cmp(hi), Ordering::Greater);
        }
    }

    #[test]
    fn only_one_orientation_and_extrema_on_different_active_constraints() {
        let boxes = [[23./16., 1.5], [1.75, 2.], [27./16., 29./16.]];
        for perm in [[0,1,2],[1,2,0],[2,0,1],[0,2,1],[1,0,2],[2,1,0]] {
            let r = forecast_three_pair_boxes([1.; 3], perm.map(|i| boxes[i])).unwrap();
            assert!(!r.star_compatible);
            let h = perm.iter().position(|i| *i == 0).unwrap();
            for i in 0..3 { assert_eq!(r.orientations[i].is_some(), i == h); }
            let h = r.orientations[h].as_ref().unwrap();
            assert!(h.positive_extra_possible);
            check_rational(h.common_resistance_ohm[0], 3, 29);
            check_rational(h.common_resistance_ohm[1], 1, 7);
            check_rational(h.triple_s[0], 1589, 761);
            check_rational(h.triple_s[1], 3683, 1655);
            assert_eq!(r.triple_s, Some(h.triple_s));
        }
    }

    #[test]
    fn feasible_zero_length_refinement_does_not_identify_a_deeper_path() {
        let r = forecast_three_pair_boxes([1.; 3], [[1.25, 1.5], [1.5; 2], [1.5; 2]]).unwrap();
        assert!(r.star_compatible);
        let x = r.orientations.map(Option::unwrap);
        assert_eq!(std::array::from_fn::<_, 3, _>(|i| x[i].positive_extra_possible), [true, false, false]);
        check_rational(r.triple_s.unwrap()[0], 51, 31);
        check_rational(r.triple_s.unwrap()[1], 9, 5);
        for arm in &x[1..] {
            assert_eq!(arm.triple_s[0], arm.triple_s[1]);
            check_rational(arm.triple_s[0], 9, 5);
        }
    }

    #[test]
    fn all_three_closed_boxes_are_individually_valid_but_no_joint_tree_exists() {
        let r = forecast_three_pair_boxes([1.; 3], [[2.; 2], [1.5; 2], [1.25; 2]]).unwrap();
        assert!(!r.star_compatible && r.orientations.iter().all(Option::is_none));
        assert_eq!(r.triple_s, None);
    }

    #[test]
    fn one_ulp_bracketing_rescues_independently_rounded_pair_points_only() {
        // Exact star with trunk 1/2 ohm at *exact* dyadic singles. Its
        // pair projections are rounded separately; the three point roots
        // are distinct, but the adjacent floats include the exact pairs.
        let singles = [0.5, 0.75, 0.25];
        let p: [f64; 3] = [28./29., 20./31., 52./61.];
        let point = forecast_three_pair_boxes(singles, p.map(|x| [x; 2])).unwrap();
        assert!(point.triple_s.is_none());
        let boxes = p.map(|x| [f64::from_bits(x.to_bits() - 1), f64::from_bits(x.to_bits() + 1)]);
        let r = forecast_three_pair_boxes(singles, boxes).unwrap();
        assert!(r.star_compatible);
        let b = r.triple_s.unwrap();
        let truth = 113./109.; // nearest f64, for this coarse display sanity check only
        assert!(b[0][0].unwrap() <= truth && truth <= b[1][1].unwrap());
        assert!(b[1][1].unwrap() - b[0][0].unwrap() < 8e-16);
    }

    #[test]
    fn partial_or_reversed_domains_fail_without_silent_clipping() {
        for pair in [[1.,1.5],[1.5,2.25],[1.75,1.5],[f64::NAN,1.5],[1.5,f64::INFINITY]] {
            assert!(forecast_three_pair_boxes([1.;3], [pair,[1.5;2],[1.5;2]]).is_err());
        }
        // At zero common R all masks add. No branch is strictly nested.
        let r = forecast_three_pair_boxes([0.125,0.25,0.5], [[0.375;2],[0.625;2],[0.75;2]]).unwrap();
        assert!(r.star_compatible);
        assert!(r.orientations.iter().all(|h| !h.as_ref().unwrap().positive_extra_possible));
        assert_eq!(r.triple_s, Some([[Some(0.875);2];2]));
    }

    #[test]
    fn positive_overflow_is_not_an_empty_physical_projection() {
        // Three perfectly additive exact powers of two, with each pair
        // finite but their total above the representable binary64 range.
        let x = 0.75 * 2f64.powi(1023);
        let r = forecast_three_pair_boxes([x;3], [[2.*x;2];3]).unwrap();
        assert_eq!(r.triple_s, Some([[Some(f64::MAX),None];2]));
        assert!(r.star_compatible);
    }
}
