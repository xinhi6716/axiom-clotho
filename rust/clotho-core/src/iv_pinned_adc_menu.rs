//! Minimize physical target width when a one-probe ADC can program only a
//! finite, predeclared menu of exact raw thresholds. Every arm uses exactly
//! k codes, saturating tails, the same signed sensor error and closed ties.
//! Programming resolution alone does not qualify threshold accuracy or receipt.
//!
//! Treat available thresholds as ordered vertices with two infinite bookends.
//! An edge is the exact worst width for that raw bin. Each k-edge path is
//! one legal comparator selection, so a bottleneck dynamic program is exact.
//! Recover the lexicographically first *globally* optimal complete sequence
//! using suffix feasibility at its common optimal width. A locally best
//! prefix can have the wrong tie-break once a later edge sets the bottleneck.
//!
//! The comparator minimizes the sum of absolute displacements from the frozen
//! ideal continuous cuts, under a strictly increasing injective assignment to
//! the same menu. It cannot win by reusing two codes or reducing their count.
use crate::iv_forecast_adc_threshold::{AdcExact, AdcRange};
use crate::iv_forest_rational::Rat;
use crate::iv_pinned_forecast_adc::{plan_with_bridge, Bridge, PinnedAdcPartition};
use crate::iv_square_joint_exact_triplet::cf;

pub const MAX_MENU: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MenuPlan {
    pub status: &'static str,
    pub cold_target_cf: Option<AdcRange>,
    pub ideal: Option<PinnedAdcPartition>,
    pub optimal: Option<PinnedAdcPartition>,
    pub projected: Option<PinnedAdcPartition>,
    pub optimal_indices: Option<Vec<usize>>,
    pub projected_indices: Option<Vec<usize>>,
    pub projection_cost_cf: Option<AdcExact>,
    pub deadline_worst_width_cf: Option<AdcExact>,
    pub projected_deadline_worst_width_cf: Option<AdcExact>,
    pub strict_gain_over_projection: Option<bool>,
}
impl MenuPlan {
    fn hold(status: &'static str) -> Self {
        Self {
            status,
            cold_target_cf: None,
            ideal: None,
            optimal: None,
            projected: None,
            optimal_indices: None,
            projected_indices: None,
            projection_cost_cf: None,
            deadline_worst_width_cf: None,
            projected_deadline_worst_width_cf: None,
            strict_gain_over_projection: None,
        }
    }
}

/// Compressed exact cost ranks. Widths are compared in signal units, never
/// rounded to display numbers. Bookends 0 and n+1 are -infinity, +infinity.
fn edges(bridge: &Bridge, menu: &[Rat]) -> Vec<Vec<usize>> {
    let end = menu.len() + 1;
    let left = |i: usize| if i == 0 { None } else { menu.get(i - 1) };
    let right = |j: usize| menu.get(j - 1);
    let mut values = Vec::with_capacity(end * (end + 1) / 2);
    for i in 0..end {
        for j in i + 1..=end {
            values.push((bridge.width(left(i), right(j)), i, j));
        }
    }
    values.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut index = vec![vec![usize::MAX; end + 1]; end + 1];
    let mut rank = 0;
    for k in 0..values.len() {
        if k > 0 && values[k - 1].0 != values[k].0 {
            rank += 1;
        }
        index[values[k].1][values[k].2] = rank;
    }
    index
}
/// Lexicographically first path among all complete bottleneck minimizers,
/// including when one later saturation bin dominates several prefix paths.
fn bottleneck(edges: &[Vec<usize>], bins: usize) -> Vec<usize> {
    let end = edges.len() - 1;
    let inf = usize::MAX;
    let mut suffix = vec![vec![inf; end + 1]; bins + 1];
    suffix[0][end] = 0;
    for b in 1..=bins {
        for i in 0..=end - b {
            suffix[b][i] = (i + 1..=end - b + 1)
                .map(|j| edges[i][j].max(suffix[b - 1][j]))
                .min()
                .unwrap_or(inf);
        }
    }
    let optimum = suffix[bins][0];
    let mut from = 0;
    let mut out = Vec::with_capacity(bins - 1);
    for b in (1..bins).rev() {
        let j = (from + 1..end)
            .find(|&j| edges[from][j] <= optimum && suffix[b][j] <= optimum)
            .expect("a minimizing path has exactly the requested number of remaining edges");
        out.push(j - 1);
        from = j;
    }
    out
}
fn abs(x: Rat) -> Rat {
    if x.sign() == std::cmp::Ordering::Less {
        Rat::from_i64(0).sub(&x)
    } else {
        x
    }
}
/// Suffix DP minimizes total absolute physical cut displacement, not target
/// loss. On a tie, taking the current smallest index is lexicographically first.
fn project(ideal: &[Rat], menu: &[Rat]) -> (Vec<usize>, Rat) {
    let n = menu.len();
    let m = ideal.len();
    let mut next = vec![Some(Rat::from_i64(0)); n + 1];
    let mut take = vec![vec![false; n]; m];
    for k in (0..m).rev() {
        let mut row: Vec<Option<Rat>> = vec![None; n + 1];
        for i in (0..n).rev() {
            let using = next[i + 1]
                .as_ref()
                .map(|v| v.add(&abs(menu[i].sub(&ideal[k]))));
            if using
                .as_ref()
                .map_or(false, |x| row[i + 1].as_ref().map_or(true, |y| x <= y))
            {
                take[k][i] = true;
                row[i] = using;
            } else {
                row[i] = row[i + 1].clone();
            }
        }
        next = row;
    }
    let mut out = Vec::with_capacity(m);
    let mut i = 0;
    for flags in &take {
        while !flags[i] {
            i += 1;
        }
        out.push(i);
        i += 1;
    }
    (
        out,
        next[0].clone().expect("menu cardinality already validated"),
    )
}
fn path_cost(edges: &[Vec<usize>], indices: &[usize]) -> usize {
    let mut from = 0;
    let mut worst = 0;
    for to in indices
        .iter()
        .map(|i| i + 1)
        .chain(std::iter::once(edges.len() - 1))
    {
        worst = worst.max(edges[from][to]);
        from = to;
    }
    worst
}

/// `menu_qualified` attests that the sorted nominal raw comparator values, as
/// well as their registration before probing, are known. Nonzero or uncertain
/// programming tolerance is not covered by this model. A false qualification
/// produces no inferred thresholds. No received code or target label is input.
#[allow(clippy::too_many_arguments)]
pub fn plan_pinned_adc_menu(
    times: [f64; 4],
    pins: [f64; 2],
    rate: f64,
    error: [f64; 2],
    bins: usize,
    design_time: f64,
    issue_time: f64,
    qualified: bool,
    guaranteed_timely: bool,
    menu: &[f64],
    menu_qualified: bool,
) -> Result<MenuPlan, String> {
    if menu.len() > MAX_MENU {
        return Err("Physical ADC menu exceeds supported size".into());
    }
    let (base, geometry) = plan_with_bridge(
        times,
        pins,
        rate,
        error,
        bins,
        design_time,
        issue_time,
        qualified && menu_qualified,
        guaranteed_timely,
    )?;
    let Some((bridge,ideal_cuts))=geometry else {return Ok(MenuPlan::hold(base.status));};
    if !menu.iter().all(|v| v.is_finite()) || menu.windows(2).any(|a| a[0] >= a[1]) {
        return Err(
            "ADC menu must be finite, already strictly increasing and duplicate-free".into(),
        );
    }
    if menu.len() < bins - 1 {
        return Ok(MenuPlan::hold("HOLD_MENU_TOO_SMALL"));
    }
    let menu: Vec<_> = menu.iter().copied().map(Rat::from_f64).collect();
    let e = edges(&bridge, &menu);
    let best = bottleneck(&e, bins);
    let (baseline, dist) = project(&ideal_cuts, &menu);
    let partition = |ix: &[usize], basis| {
        let cuts: Vec<_> = ix.iter().map(|&i| menu[i].clone()).collect();
        bridge.partition_cuts(&cuts, basis)
    };
    let opt = partition(&best, "EXACT_MENU_MINIMAX_TARGET_WIDTH");
    let proj = partition(&baseline, "MONOTONE_INJECTIVE_MIN_TOTAL_IDEAL_DISPLACEMENT");
    let deadline = |p: &PinnedAdcPartition| {
        if guaranteed_timely {
            Some(p.worst_width_cf.clone())
        } else {
            base.deadline_worst_width_cf.clone()
        }
    };
    let a = deadline(&opt);
    let b = deadline(&proj);
    let gain = path_cost(&e, &best) < path_cost(&e, &baseline);
    Ok(MenuPlan {
        status: "QUALIFIED_MENU_PLAN",
        cold_target_cf: base.cold_target_cf,
        ideal: base.optimal,
        optimal: Some(opt),
        projected: Some(proj),
        optimal_indices: Some(best),
        projected_indices: Some(baseline),
        projection_cost_cf: Some(cf(&dist)),
        deadline_worst_width_cf: a,
        projected_deadline_worst_width_cf: b,
        strict_gain_over_projection: Some(gain),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q(n: i64, d: i64) -> AdcExact {
        cf(&Rat::from_i64(n).div(&Rat::from_i64(d)))
    }
    fn example(menu: &[f64], bins: usize, timely: bool) -> MenuPlan {
        plan_pinned_adc_menu(
            [0., 3., 4., 7.],
            [0., 0.],
            1.,
            [0., 0.],
            bins,
            0.,
            3.5,
            true,
            timely,
            menu,
            true,
        )
        .unwrap()
    }
    #[test]
    fn joint_menu_choice_beats_strong_injective_projection_on_same_hardware_menu() {
        let m = [-1.75, -1.5, 0., 0.25];
        let p = example(&m, 3, true);
        assert_eq!(p.ideal.unwrap().worst_width_cf, q(10, 3));
        assert_eq!(p.optimal_indices, Some(vec![1, 3]));
        assert_eq!(p.projected_indices, Some(vec![2, 3]));
        assert_eq!(p.optimal.unwrap().worst_width_cf, q(15, 4));
        assert_eq!(p.projected.unwrap().worst_width_cf, q(4, 1));
        assert_eq!(p.strict_gain_over_projection, Some(true));
        let miss = example(&m, 3, false);
        assert_eq!(miss.deadline_worst_width_cf, Some(q(6, 1)));
        assert_eq!(miss.projected_deadline_worst_width_cf, Some(q(6, 1)));
    }
    #[test]
    fn dominated_prefix_still_has_global_lexicographic_tie_priority() {
        // First two edges through index 0 cost 9; through index 1 cost 4.
        // The last edge costs 10 regardless, so retaining only the cheapest
        // prefix loses the lexicographically correct solution.
        let mut e = vec![vec![100; 5]; 5];
        e[0][1] = 9;
        e[1][3] = 9;
        e[0][2] = 4;
        e[2][3] = 4;
        e[3][4] = 10;
        assert_eq!(bottleneck(&e, 3), vec![0, 2]);
    }
    #[test]
    fn exhaustive_small_menus_match_original_raw_path_lattice() {
        // Raw grids include every cut, noise endpoint and polytope vertex for this bridge.
        // Scales below are fourths. Enumerate original (X,T,E) instead of reusing the DP.
        let candidates = [-7, -5, -2, 0, 1, 4, 7];
        for mask in 0u32..(1 << 7) {
            let raw: Vec<i32> = candidates
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1_u32 << *i) != 0)
                .map(|(_, v)| *v)
                .collect();
            if raw.len() < 2 {
                continue;
            }
            let menu: Vec<f64> = raw.iter().map(|x| *x as f64 / 4.).collect();
            let p = example(&menu, 3, true);
            let mut all = Vec::new();
            for i in 0..raw.len() {
                for j in i + 1..raw.len() {
                    let mut low = [i32::MAX; 3];
                    let mut hi = [i32::MIN; 3];
                    for x in -12_i32..=12 {
                        for t in -12_i32..=12 {
                            if (t - x).abs() > 4 {
                                continue;
                            }
                            for bin in 0..3 {
                                if (bin == 0 || x >= [raw[i], raw[j]][bin - 1])
                                    && (bin == 2 || x <= [raw[i], raw[j]][bin])
                                {
                                    low[bin] = low[bin].min(t);
                                    hi[bin] = hi[bin].max(t);
                                }
                            }
                        }
                    }
                    let worst = (0..3)
                        .filter(|&b| low[b] <= hi[b])
                        .map(|b| hi[b] - low[b])
                        .max()
                        .unwrap();
                    // Ideal thresholds in twelfths are -8,+8. Candidate raw values are fourths.
                    let ds = (3 * raw[i] + 8).abs() + (3 * raw[j] - 8).abs();
                    all.push((worst, ds, vec![i, j]));
                }
            }
            let best = all
                .iter()
                .min_by(|a, b| (a.0, &a.2).cmp(&(b.0, &b.2)))
                .unwrap();
            let proj = all
                .iter()
                .min_by(|a, b| (a.1, &a.2).cmp(&(b.1, &b.2)))
                .unwrap();
            assert_eq!(p.optimal_indices.as_ref(), Some(&best.2));
            assert_eq!(p.projected_indices.as_ref(), Some(&proj.2));
            assert_eq!(p.optimal.unwrap().worst_width_cf, q(best.0 as i64, 4));
            assert_eq!(p.projection_cost_cf, Some(q(proj.1 as i64, 12)));
        }
    }
    #[test]
    fn boundaries_budget_signed_noise_no_false_gains_and_guards() {
        let only = example(&[], 1, true);
        assert_eq!(only.optimal_indices, Some(vec![]));
        assert_eq!(only.optimal.unwrap().worst_width_cf, q(6, 1));
        assert_eq!(example(&[0.], 3, true).status, "HOLD_MENU_TOO_SMALL");
        let sat = example(&[-99., 99.], 3, true).optimal.unwrap();
        assert!(sat.sections[0].witnesses_cf.is_none() && sat.sections[2].witnesses_cf.is_none());
        assert_eq!(sat.worst_width_cf, q(6, 1));
        let run = |m: &[f64], ok| {
            plan_pinned_adc_menu(
                [0., 3., 4., 7.],
                [0., 0.],
                1.,
                [-0.5, 0.25],
                3,
                0.,
                3.5,
                true,
                true,
                m,
                ok,
            )
        };
        assert!(run(&[1., 0.], true).is_err());
        assert!(run(&[0., -0.], true).is_err());
        assert!(run(&[0., f64::INFINITY], true).is_err());
        assert!(run(&[0.; MAX_MENU + 1], true).is_err());
        let hold = run(&[1., 0.], false).unwrap();
        assert_eq!(hold.status, "HOLD_UNQUALIFIED");
        assert!(hold.optimal.is_none());
        let p = run(&[-1.5, 0., 0.25], true).unwrap();
        assert_eq!(p.ideal.unwrap().worst_width_cf, q(23, 6));
    }
}
