//! Minimax selection of finite references under a fixed acquisition budget.
//!
//! A scenario is the **joint** counterfactual set of reports available by a
//! common deadline if all controls were requested. For a requested subset S,
//! the delivered set is its intersection with that scenario. This requires
//! exhaustive, exogenous, subset-stable delivery and compatible concurrent
//! acquisition; a state-dependent delay, shared queue with subset-dependent
//! timing, inconsistent clocks or unqualified prior invalidates this model.
//! Delivery time is not an extra voltage observation. No independence of
//! arrivals, probabilities, or inference from absence is assumed.
//!
//! For each realizable receipt set the fused policy uses the **actual common-
//! report joint width**. Its comparator may request exactly the same kinds of
//! controls under the same budget and scenarios, but use at most one by
//! receipt IDs alone. Each policy optimizes its portfolio independently. A
//! minimum over single-report widths is not a substitute for the joint width.
//! Both may use the unchanged prior if no report arrives. Counts are controls,
//! not dollars, seconds or independent measurement channels.

use crate::iv_finite_reference_fusion::{fuse_finite_references, FiniteReferenceRow, FusionWidth};
use std::collections::{BTreeMap, BTreeSet};

/// At most 8 controls, at most 3 concurrent requests, at most 64 distinct
/// externally qualified joint masks. A zero budget also permits a prior-only
/// check. At these limits at most 93 distinct sharp widths are needed.
pub const MAX_CONTROLS: usize = 8;
pub const MAX_BUDGET: usize = 3;
pub const MAX_SCENARIOS: usize = 64;

#[derive(Clone, Debug)]
pub struct FusedReceiptScenario {
    pub id: String,
    pub arrived_ids: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct FusedDeadlineQualification {
    /// The path prior, including both endpoint constraints, was known before
    /// acquiring the controls. A later observed target is not a valid prior.
    pub prior_known_by_plan: bool,
    /// All masks describe receipt by the same declared deadline on a qualified
    /// common clock, not simply an acquisition start time or schedule.
    pub as_of_deadline_on_common_clock: bool,
    pub exhaustive_exogenous_subset_stable: bool,
    pub concurrent_operators_qualified: bool,
    /// Optional independent timing facts. Every scenario must obey them.
    pub guaranteed_ids: Vec<String>,
    pub impossible_ids: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedScenarioAction<W> {
    pub id: String,
    /// For the fused policy, all timely requested reports. For its comparator,
    /// zero or one report, chosen by IDs, not by reported voltage.
    pub used_ids: Vec<String>,
    /// Worst diameter over common voltage reports conditional on this mask;
    /// not an interval issued after observing particular calibration values.
    pub width: W,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedPolicy<W> {
    pub selected_ids: Vec<String>,
    /// Number of equal-best, minimum-cardinality improving portfolios.
    /// Zero means no issued improvement (or unqualified).
    pub tied_minimal_portfolios: usize,
    pub worst_width: Option<W>,
    pub actions: Vec<FusedScenarioAction<W>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedDeadlinePlan<W> {
    pub status: &'static str,
    pub prior_width: Option<W>,
    pub fused: FusedPolicy<W>,
    pub best_one: FusedPolicy<W>,
    /// Strictly better robust width than the *optimized* best-one policy.
    pub strict_fusion_gain: Option<bool>,
}

fn unissued_policy<W>() -> FusedPolicy<W> {
    FusedPolicy {
        selected_ids: Vec::new(),
        tied_minimal_portfolios: 0,
        worst_width: None,
        actions: Vec::new(),
    }
}

fn hold<W>(status: &'static str) -> FusedDeadlinePlan<W> {
    FusedDeadlinePlan {
        status,
        prior_width: None,
        fused: unissued_policy(),
        best_one: unissued_policy(),
        strict_fusion_gain: None,
    }
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 160 && id.trim() == id && !id.chars().any(char::is_control)
}

fn ids_mask(names: &[String], indices: &BTreeMap<&str, usize>) -> Result<usize, String> {
    if names.len() > indices.len() {
        return Err("receipt list exceeds candidate roster".into());
    }
    let mut mask = 0;
    for name in names {
        let i = indices
            .get(name.as_str())
            .ok_or("unknown receipt/control ID")?;
        let bit = 1usize << i;
        if mask & bit != 0 {
            return Err("duplicate receipt/control ID".into());
        }
        mask |= bit;
    }
    Ok(mask)
}

fn bits(mask: usize, n: usize) -> Vec<usize> {
    (0..n).filter(|&i| mask & (1 << i) != 0).collect()
}

#[derive(Clone)]
struct Choice {
    mask: usize,
    /// Score index in an exact width ordering; never a floating estimate.
    rank: usize,
    /// Sorted lexical positions, for stable tie-breaks even if caller reorders rows.
    indices: Vec<usize>,
    ties: usize,
}

fn choose(
    n: usize,
    budget: usize,
    ranks: &[Option<usize>],
    states: &[(String, usize)],
    prior_rank: usize,
) -> Choice {
    let mut best = Choice {
        mask: 0,
        rank: prior_rank,
        indices: Vec::new(),
        ties: 0,
    };
    for m in 1..(1usize << n) {
        let count = m.count_ones() as usize;
        if count > budget {
            continue;
        }
        let rank = states
            .iter()
            .map(|(_, state)| ranks[m & state].expect("reachable mask was evaluated"))
            .max()
            .expect("nonempty scenario roster");
        if rank >= prior_rank
            || rank > best.rank
            || (rank == best.rank && count > best.indices.len())
        {
            continue;
        }
        let indices = bits(m, n);
        if rank < best.rank || count < best.indices.len() {
            best = Choice {
                mask: m,
                rank,
                indices,
                ties: 1,
            };
        } else {
            best.ties += 1;
            if indices < best.indices {
                best.indices = indices;
                best.mask = m;
            }
        }
    }
    best
}

fn policy<W: Clone>(
    choice: Choice,
    states: &[(String, usize)],
    sorted_ids: &[&str],
    use_masks: &[usize],
    rank: &[Option<usize>],
    ordered: &[W],
) -> FusedPolicy<W> {
    let names = |m| {
        bits(m, sorted_ids.len())
            .into_iter()
            .map(|i| sorted_ids[i].to_owned())
            .collect::<Vec<_>>()
    };
    let actions = states
        .iter()
        .map(|(id, m)| {
            let received = choice.mask & m;
            FusedScenarioAction {
                id: id.clone(),
                used_ids: names(use_masks[received]),
                width: ordered[rank[received].expect("reachable mask")].clone(),
            }
        })
        .collect();
    FusedPolicy {
        selected_ids: names(choice.mask),
        tied_minimal_portfolios: choice.ties,
        worst_width: Some(ordered[choice.rank].clone()),
        actions,
    }
}

/// Cache one sharp exact width per realizable timely subset. The callback
/// gets original input indices in original roster order; an empty slice asks
/// for the **same** uncertainty model's unconditional prior. Its type must
/// order widths numerically, e.g. `FusionWidth`, not by serialized fractions.
/// `Ok(None)` means the reference solver cannot certify this case: do not
/// discard it, choose a lucky portfolio or silently replace fusion by the
/// best-one policy. Caller-supplied generic oracles must return genuine
/// nonnegative worst common-report widths on the same fixed prior and noise
/// law. The independent finite path adapter below obtains them directly.
/// Output is deterministic: minimize worst width, then requests, then IDs.
/// If no strict improvement over the prior is guaranteed, request nothing.
pub fn plan_fused_deadline<W: Clone + Ord>(
    candidate_ids: &[String],
    budget: usize,
    scenarios: &[FusedReceiptScenario],
    qualification: &FusedDeadlineQualification,
    mut width: impl FnMut(&[usize]) -> Result<Option<W>, String>,
) -> Result<FusedDeadlinePlan<W>, String> {
    let n = candidate_ids.len();
    if n > MAX_CONTROLS
        || budget > n
        || budget > MAX_BUDGET
        || scenarios.is_empty()
        || scenarios.len() > MAX_SCENARIOS
    {
        return Err(
            "need <=8 controls, equal-unit budget <=min(3,n), and 1..64 joint deadline masks"
                .into(),
        );
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by_key(|&i| candidate_ids[i].as_str());
    let sorted_ids: Vec<_> = order.iter().map(|&i| candidate_ids[i].as_str()).collect();
    let index: BTreeMap<_, _> = sorted_ids
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    if index.len() != n || sorted_ids.iter().any(|s| !valid_id(s)) {
        return Err("need distinct valid candidate IDs".into());
    }
    let must = ids_mask(&qualification.guaranteed_ids, &index)?;
    let excluded = ids_mask(&qualification.impossible_ids, &index)?;
    if must & excluded != 0 {
        return Err("conflicting hard receipt facts".into());
    }
    let mut unique_names = BTreeSet::new();
    let mut unique_masks = BTreeSet::new();
    let mut states = Vec::with_capacity(scenarios.len());
    for s in scenarios {
        let m = ids_mask(&s.arrived_ids, &index)?;
        if !valid_id(&s.id) || !unique_names.insert(s.id.as_str()) || !unique_masks.insert(m) {
            return Err("invalid/duplicate scenario name or duplicate joint deadline mask".into());
        }
        if m & must != must || m & excluded != 0 {
            return Err("scenario contradicts hard receipt facts".into());
        }
        states.push((s.id.clone(), m));
    }
    states.sort_by(|a, b| a.0.cmp(&b.0));
    if !qualification.prior_known_by_plan {
        return Ok(hold("unqualified_prior_timing"));
    }
    if !qualification.as_of_deadline_on_common_clock {
        return Ok(hold("unqualified_receipt_clock"));
    }
    if !qualification.exhaustive_exogenous_subset_stable {
        return Ok(hold("unqualified_joint_delivery_scenarios"));
    }
    if !qualification.concurrent_operators_qualified {
        return Ok(hold("unqualified_concurrent_operators"));
    }

    let limit = 1usize << n;
    // A receipt set R is reachable for some permissible request iff R is a
    // subset of some admissible mask and fits the budget (request R itself).
    // Consequently every subset of a reachable set is also reachable.
    let mut values = vec![None; limit];
    for mask in 0..limit {
        if (mask.count_ones() as usize) > budget || !states.iter().any(|(_, m)| mask & m == mask) {
            continue;
        }
        let mut original: Vec<_> = bits(mask, n).iter().map(|&i| order[i]).collect();
        original.sort_unstable();
        let Some(w) = width(&original)? else {
            return Ok(hold("uncertified_reachable_joint_width"));
        };
        // Adding a simultaneous report to the same fixed model cannot widen
        // its worst conditional diameter. Reject mismatched/noisy oracles.
        for i in bits(mask, n) {
            let parent = mask ^ (1 << i);
            if w > *values[parent].as_ref().expect("evaluated proper subset") {
                return Err("joint reference width violates nesting under the same prior".into());
            }
        }
        values[mask] = Some(w);
    }
    let prior = values[0]
        .as_ref()
        .expect("empty receipt set is reachable")
        .clone();
    let mut ordered: Vec<_> = values.iter().flatten().cloned().collect();
    ordered.sort();
    ordered.dedup();
    let prior_rank = ordered.binary_search(&prior).expect("included prior");
    let ranks: Vec<_> = values
        .iter()
        .map(|w| {
            w.as_ref()
                .map(|x| ordered.binary_search(x).expect("included joint width"))
        })
        .collect();
    let mut one_ranks = vec![None; limit];
    let mut one_use = vec![0; limit];
    for m in 0..limit {
        if ranks[m].is_none() {
            continue;
        }
        let mut best = prior_rank;
        for i in bits(m, n) {
            let r = ranks[1 << i].expect("reachable singleton");
            if r < best {
                best = r;
                one_use[m] = 1 << i;
            }
        }
        one_ranks[m] = Some(best);
    }
    let fuse_choice = choose(n, budget, &ranks, &states, prior_rank);
    let one_choice = choose(n, budget, &one_ranks, &states, prior_rank);
    let strict_gain = fuse_choice.rank < one_choice.rank;
    let status = if fuse_choice.mask == 0 {
        "no_guaranteed_gain"
    } else {
        "issued"
    };
    let used: Vec<_> = (0..limit).collect();
    Ok(FusedDeadlinePlan {
        status,
        prior_width: Some(prior),
        fused: policy(fuse_choice, &states, &sorted_ids, &used, &ranks, &ordered),
        best_one: policy(
            one_choice,
            &states,
            &sorted_ids,
            &one_use,
            &one_ranks,
            &ordered,
        ),
        strict_fusion_gain: Some(strict_gain),
    })
}

/// Direct bridge to the exact independent-error joint finite-increment solver.
/// Every control and the target are on the same increment basis and the same
/// pinned prior. No continuous boxcar or future measurement is approximated.
#[allow(clippy::too_many_arguments)]
pub fn plan_independent_fused_deadline(
    caps: &[f64],
    end_change: f64,
    target: &[f64],
    target_offset: f64,
    rows: &[FiniteReferenceRow],
    independently_qualified: bool,
    candidate_ids: &[String],
    budget: usize,
    scenarios: &[FusedReceiptScenario],
    qualification: &FusedDeadlineQualification,
) -> Result<FusedDeadlinePlan<FusionWidth>, String> {
    if rows.len() != candidate_ids.len() {
        return Err("one registered finite operator per candidate ID is required".into());
    }
    // Validate dormant as well as reachable controls, without solving the
    // combinatorial full unrequested bank.
    let _ = fuse_finite_references(caps, end_change, target, target_offset, rows, false)?;
    plan_fused_deadline(candidate_ids, budget, scenarios, qualification, |indices| {
        let selected = indices.iter().map(|&i| rows[i].clone()).collect::<Vec<_>>();
        let answer = fuse_finite_references(
            caps,
            end_change,
            target,
            target_offset,
            &selected,
            independently_qualified,
        )?;
        Ok(answer.worst_width())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn names(ids: &[&str]) -> Vec<String> {
        ids.iter().map(|s| s.to_string()).collect()
    }
    fn scenario(id: &str, ids: &[&str]) -> FusedReceiptScenario {
        FusedReceiptScenario {
            id: id.into(),
            arrived_ids: names(ids),
        }
    }
    fn qualified() -> FusedDeadlineQualification {
        FusedDeadlineQualification {
            prior_known_by_plan: true,
            as_of_deadline_on_common_clock: true,
            exhaustive_exogenous_subset_stable: true,
            concurrent_operators_qualified: true,
            guaranteed_ids: vec![],
            impossible_ids: vec![],
        }
    }
    fn finite_row(a: &[f64]) -> FiniteReferenceRow {
        FiniteReferenceRow {
            coefficients: a.to_vec(),
            raw_offset: 0.,
            error: [0., 0.],
        }
    }
    fn w_int(w: &Option<FusionWidth>, v: i64) {
        use crate::{iv_forest_rational::Rat, iv_square_joint_exact_triplet::cf};
        assert_eq!(w.as_ref().unwrap().cf(), cf(&Rat::from_i64(v)));
    }

    #[test]
    fn exact_same_paths_fuse_reports_and_the_best_one_control_is_not_a_fused_solution() {
        // |dz/dt| <= 1, z(0)=z(10)=0. Target z(4). A=z(1),
        // B=(z(1)+z(3))/2. Two common reports fix z(3)=2B-A.
        let rows = [
            finite_row(&[1., 0., 0., 0.]),
            finite_row(&[1., 0.5, 0., 0.]),
        ];
        let ids = names(&["A", "B"]);
        let all = [scenario("both", &["B", "A"])];
        let q = qualified();
        let plan = |budget, masks: &[FusedReceiptScenario]| {
            plan_independent_fused_deadline(
                &[1., 2., 1., 6.],
                0.,
                &[1., 1., 1., 0.],
                0.,
                &rows,
                true,
                &ids,
                budget,
                masks,
                &q,
            )
            .unwrap()
        };
        let p = plan(2, &all);
        assert_eq!(p.status, "issued");
        assert_eq!(p.fused.selected_ids, names(&["A", "B"]));
        assert_eq!(p.best_one.selected_ids, names(&["B"]));
        w_int(&p.prior_width, 8);
        w_int(&p.fused.worst_width, 2);
        w_int(&p.best_one.worst_width, 4);
        assert_eq!(p.strict_fusion_gain, Some(true));
        assert_eq!(p.fused.actions[0].used_ids, names(&["A", "B"]));
        assert_eq!(p.best_one.actions[0].used_ids, names(&["B"]));
        let restricted = plan(1, &all);
        assert_eq!(restricted.fused.selected_ids, names(&["B"]));
        assert_eq!(restricted.strict_fusion_gain, Some(false));
        let exclusive = plan(2, &[scenario("one", &["A"]), scenario("other", &["B"])]);
        w_int(&exclusive.fused.worst_width, 6);
        assert_eq!(exclusive.strict_fusion_gain, Some(false));
        // Same marginal arrival probabilities (if branches are equiprobable),
        // different joint outage. No safe reduction is possible when neither arrives.
        let shared = plan(2, &[scenario("both", &["A", "B"]), scenario("none", &[])]);
        w_int(&shared.fused.worst_width, 8);
        assert_eq!(shared.status, "no_guaranteed_gain");
        assert!(shared.fused.selected_ids.is_empty());
        assert!(shared
            .fused
            .actions
            .iter()
            .all(|s| s.used_ids.is_empty() && Some(s.width.clone()) == shared.prior_width));
    }

    #[test]
    fn optimized_same_budget_comparator_can_choose_a_different_measurement() {
        // Add the individually stronger C=z(5/2), whose width is 3.
        // A+B jointly beat C although neither alone does. C+B still allow
        // enough disagreement at z(3) to leave the full width 3.
        let ids = names(&["C", "B", "A"]);
        let rows = [
            finite_row(&[1., 1., 0., 0., 0.]),
            finite_row(&[1., 0.5, 0.5, 0., 0.]),
            finite_row(&[1., 0., 0., 0., 0.]),
        ];
        let p = plan_independent_fused_deadline(
            &[1., 1.5, 0.5, 1., 6.],
            0.,
            &[1., 1., 1., 1., 0.],
            0.,
            &rows,
            true,
            &ids,
            2,
            &[scenario("all", &["C", "A", "B"])],
            &qualified(),
        )
        .unwrap();
        assert_eq!(p.fused.selected_ids, names(&["A", "B"]));
        assert_eq!(p.fused.tied_minimal_portfolios, 1);
        assert_eq!(p.best_one.selected_ids, names(&["C"]));
        w_int(&p.fused.worst_width, 2);
        w_int(&p.best_one.worst_width, 3);
        assert_eq!(p.strict_fusion_gain, Some(true));
    }

    #[test]
    fn qualified_masks_control_cache_and_unknown_is_not_a_score() {
        let ids = names(&["Never", "B", "A", "Sometimes"]);
        let mut q = qualified();
        q.guaranteed_ids = names(&["A"]);
        q.impossible_ids = names(&["Never"]);
        let states = [
            scenario("1", &["A", "B"]),
            scenario("2", &["A", "Sometimes"]),
        ];
        let mut calls = BTreeSet::new();
        let p = plan_fused_deadline(&ids, 3, &states, &q, |s| {
            assert!(calls.insert(s.to_vec()));
            // A fixed target with one independent radius unit per direction,
            // and one exact read per received direction.
            Ok(Some(4 - s.len()))
        })
        .unwrap();
        assert_eq!(
            calls,
            BTreeSet::from([vec![], vec![2], vec![1], vec![3], vec![1, 2], vec![2, 3]])
        );
        assert_eq!(p.fused.selected_ids, names(&["A", "B", "Sometimes"]));
        assert_eq!(p.fused.worst_width, Some(2));
        assert_eq!(p.best_one.selected_ids, names(&["A"]));
        let held = plan_fused_deadline(&ids, 3, &states, &q, |s| {
            Ok((s != [2, 3]).then_some(8 - s.len()))
        })
        .unwrap();
        assert_eq!(held.status, "uncertified_reachable_joint_width");
        assert!(
            held.fused.worst_width.is_none()
                && held.best_one.actions.is_empty()
                && held.strict_fusion_gain.is_none()
        );
        let bad = plan_fused_deadline(&ids, 3, &states, &q, |s| {
            Ok(Some(if s.len() == 2 { 99 } else { 8 - s.len() }))
        });
        assert!(bad.is_err());
        let zero = plan_fused_deadline(&ids, 0, &states, &q, |s| {
            assert!(s.is_empty());
            Ok(Some(12))
        })
        .unwrap();
        assert_eq!(zero.prior_width, Some(12));
        assert_eq!(zero.status, "no_guaranteed_gain");
    }

    #[test]
    fn malformed_masks_timing_and_dormant_operators_fail_closed() {
        let mut q = qualified();
        let ids = names(&["A", "B"]);
        let test = |ss: &[FusedReceiptScenario], q: &FusedDeadlineQualification| {
            plan_fused_deadline(&ids, 1, ss, q, |_| Ok::<Option<u8>, String>(Some(2)))
        };
        let good = [scenario("ab", &["A", "B"])];
        for states in [
            vec![scenario("a", &["A", "A"])],
            vec![scenario("a", &["C"])],
            vec![scenario("a", &["A"]), scenario("a", &["B"])],
            vec![scenario("a", &["A", "B"]), scenario("b", &["B", "A"])],
            vec![],
        ] {
            assert!(test(&states, &q).is_err());
        }
        q.guaranteed_ids = names(&["A"]);
        q.impossible_ids = names(&["B"]);
        assert!(test(&good, &q).is_err());
        assert!(test(&[scenario("n", &[])], &q).is_err());
        q.impossible_ids = names(&["A"]);
        assert!(test(&good, &q).is_err());
        for flag in 0..4 {
            let mut u = qualified();
            match flag {
                0 => u.prior_known_by_plan = false,
                1 => u.as_of_deadline_on_common_clock = false,
                2 => u.exhaustive_exogenous_subset_stable = false,
                _ => u.concurrent_operators_qualified = false,
            };
            let held = plan_fused_deadline::<i64>(&ids, 2, &good, &u, |_| {
                panic!("unqualified width was queried")
            })
            .unwrap();
            assert!(held.prior_width.is_none() && held.fused.actions.is_empty());
        }
        // A typo in a never-received operator is a malformed plan, not a
        // reason to quietly discard it from a valid-looking registry.
        let mut bad = finite_row(&[1., 0.]);
        bad.error = [1., -1.];
        let r = plan_independent_fused_deadline(
            &[1., 1.],
            0.,
            &[1., 0.],
            1.,
            &[finite_row(&[1., 0.]), bad],
            true,
            &ids,
            1,
            &[scenario("a", &["A"])],
            &qualified(),
        );
        assert!(r.is_err());
    }

    #[test]
    fn direct_action_enumeration_agrees_across_correlated_masks_and_reordered_inputs() {
        // Independent named bounded modes; each noiseless sensor resolves its
        // own mode, so the widths can be computed additively without the
        // interval path solver. Check every request, action and tie count.
        let ids = names(&["D", "A", "C", "B"]);
        let weight = [1u16, 3, 2, 2];
        let n = ids.len();
        let score = |sel: &[usize]| 8 - sel.iter().map(|&i| weight[i]).sum::<u16>();
        for seed in 0..36 {
            let masks: Vec<_> = (0usize..1 << n)
                .filter(|&m| (m * 7 + seed * 3) % 13 < 3 + seed % 5)
                .collect();
            let states: Vec<_> = masks
                .iter()
                .enumerate()
                .map(|(i, &m)| FusedReceiptScenario {
                    id: format!("arrival-{i:02}"),
                    arrived_ids: bits(m, n).into_iter().map(|j| ids[j].clone()).collect(),
                })
                .collect();
            for budget in 0..=3 {
                let p = plan_fused_deadline(&ids, budget, &states, &qualified(), |v| {
                    Ok(Some(score(v)))
                })
                .unwrap();
                let mut both_widths = vec![];
                for (best_one, got) in [(false, &p.fused), (true, &p.best_one)] {
                    let mut result = vec![];
                    for requested in 0usize..1 << n {
                        let mut tags = bits(requested, n)
                            .into_iter()
                            .map(|j| ids[j].clone())
                            .collect::<Vec<_>>();
                        if tags.len() > budget {
                            continue;
                        }
                        tags.sort();
                        let mut actions = vec![];
                        for (&state, definition) in masks.iter().zip(&states) {
                            let mut present = bits(requested & state, n);
                            if best_one {
                                present.sort_by(|&a, &b| {
                                    weight[b].cmp(&weight[a]).then(ids[a].cmp(&ids[b]))
                                });
                                present.truncate(1);
                            }
                            let mut used: Vec<_> =
                                present.iter().map(|&i| ids[i].clone()).collect();
                            used.sort();
                            actions.push(FusedScenarioAction {
                                id: definition.id.clone(),
                                used_ids: used,
                                width: score(&present),
                            });
                        }
                        result.push((
                            actions.iter().map(|a| a.width).max().unwrap(),
                            tags,
                            actions,
                        ));
                    }
                    result.sort_by(|l, r| (l.0, l.1.len(), &l.1).cmp(&(r.0, r.1.len(), &r.1)));
                    let (v, sel, actions) = &result[0];
                    let ties = if *v == 8 {
                        0
                    } else {
                        result
                            .iter()
                            .filter(|r| r.0 == *v && r.1.len() == sel.len())
                            .count()
                    };
                    assert_eq!(got.worst_width, Some(*v));
                    assert_eq!(&got.selected_ids, sel);
                    assert_eq!(&got.actions, actions);
                    assert_eq!(got.tied_minimal_portfolios, ties);
                    both_widths.push(*v);
                }
                assert_eq!(p.strict_fusion_gain, Some(both_widths[0] < both_widths[1]));
            }
        }
    }
}
