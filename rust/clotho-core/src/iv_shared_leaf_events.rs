//! Coordinatewise and joint first-sample event compatibility over a union of
//! alternative leaf boxes. A shared leaf is necessary, not generally
//! sufficient, for one physical parameter to realize all of the events.

use std::collections::{BTreeMap, BTreeSet};

/// Zero-based acquisition index within its branch, or no hit on that whole grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestedEvent {
    Hit(usize),
    NoHit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchEventQuery {
    pub branch: String,
    pub knots: usize,
    /// None means no held event was supplied; it is not an observed no-hit.
    pub requested: Option<RequestedEvent>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafBranchEvents {
    pub branch: String,
    /// Sorted, distinct branch-local acquisition indices from upstream.
    pub indices: Vec<usize>,
    /// No sampled hit is an explicit outcome, independent of whether indices exist.
    pub no_hit: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafEvents {
    /// Stable terminal-cell identifier, not its position in the list of survivors.
    pub leaf: usize,
    pub branches: Vec<LeafBranchEvents>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventCompatibility {
    /// There are leaves but no scored branch observations.
    Unscored,
    /// The supplied alternative roster is empty, independently of the queries.
    NoSurvivingLeaf,
    /// At least one scored outcome is absent even from its marginal union.
    ExcludedByBranch,
    /// Every scored outcome occurs somewhere, but never all on one leaf.
    ExcludedByJoint,
    /// At least one leaf's outer branch supports admit every scored outcome.
    NotExcluded,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedLeafEventReport {
    pub status: EventCompatibility,
    /// In query order. None denotes an unscored branch, including on an empty roster.
    pub pointwise: Vec<Option<bool>>,
    /// In input leaf order. Empty for an unscored request (not a vacuous pass).
    pub matching_leaves: Vec<usize>,
    /// For each rejected leaf: (leaf ID, first failing position in query order).
    pub first_rejections: Vec<(usize, usize)>,
}

/// Test a partially observed tuple against the union, over terminal leaves, of
/// branch-event products. Works on sparse event lists, without enumerating
/// tuples or constructing a Cartesian product. Per-leaf branch order is free;
/// the declared branches, including unscored ones, must be supplied exactly once.
/// Unknown current samples belong to the upstream event calculation; omitting
/// a branch here is a schema error, never a reason to discard its uncertainty.
pub fn compare_leaf_events(
    queries: &[BranchEventQuery],
    leaves: &[LeafEvents],
) -> Result<SharedLeafEventReport, String> {
    if queries.is_empty() {
        return Err("Expected a nonempty branch-event plan".into());
    }
    let mut roster = BTreeMap::new();
    for (q, x) in queries.iter().enumerate() {
        if x.branch.trim().is_empty() || roster.insert(x.branch.as_str(), q).is_some() {
            return Err(format!("Blank or duplicate branch in query {q}"));
        }
        if x.knots == 0 || matches!(x.requested, Some(RequestedEvent::Hit(i)) if i >= x.knots) {
            return Err(format!("Invalid event query grid or index for {}", x.branch));
        }
    }
    let scored = queries.iter().any(|x| x.requested.is_some());
    let mut pointwise: Vec<_> = queries.iter().map(|x| x.requested.map(|_| false)).collect();
    let mut matching_leaves = Vec::new();
    let mut first_rejections = Vec::new();
    let mut ids = BTreeSet::new();
    for leaf in leaves {
        if !ids.insert(leaf.leaf) || leaf.branches.len() != queries.len() {
            return Err(format!("Duplicate leaf or incomplete branch roster for leaf {}", leaf.leaf));
        }
        let mut visited = vec![false; queries.len()];
        let mut first: Option<usize> = None;
        for b in &leaf.branches {
            let &q = roster.get(b.branch.as_str()).ok_or_else(|| {
                format!("Unknown branch '{}' on leaf {}", b.branch, leaf.leaf)
            })?;
            if std::mem::replace(&mut visited[q], true) {
                return Err(format!("Duplicate branch '{}' on leaf {}", b.branch, leaf.leaf));
            }
            let plan = &queries[q];
            if (b.indices.is_empty() && !b.no_hit)
                || b.indices.last().is_some_and(|&i| i >= plan.knots)
                || b.indices.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(format!("Empty or malformed event support on leaf {} branch '{}'", leaf.leaf, b.branch));
            }
            let accepts = match plan.requested {
                None => continue,
                Some(RequestedEvent::NoHit) => b.no_hit,
                Some(RequestedEvent::Hit(i)) => b.indices.binary_search(&i).is_ok(),
            };
            if accepts {
                pointwise[q] = Some(true);
            } else {
                first = Some(first.map_or(q, |i| i.min(q)));
            }
        }
        // Matching every *scored* branch still only gives a candidate leaf:
        // the untested correlations inside each leaf can exclude the tuple.
        if let Some(q) = first {
            first_rejections.push((leaf.leaf, q));
        } else if scored {
            matching_leaves.push(leaf.leaf);
        }
    }
    let status = if leaves.is_empty() {
        EventCompatibility::NoSurvivingLeaf
    } else if !scored {
        EventCompatibility::Unscored
    } else if pointwise.contains(&Some(false)) {
        EventCompatibility::ExcludedByBranch
    } else if matching_leaves.is_empty() {
        EventCompatibility::ExcludedByJoint
    } else {
        EventCompatibility::NotExcluded
    };
    Ok(SharedLeafEventReport {
        status,
        pointwise,
        matching_leaves,
        first_rejections,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use EventCompatibility::*;
    use RequestedEvent::*;

    fn plan(events: &[Option<RequestedEvent>]) -> Vec<BranchEventQuery> {
        events.iter().enumerate().map(|(i, e)| BranchEventQuery {
            branch: format!("b{i}"), knots: 2, requested: *e,
        }).collect()
    }

    fn leaf(id: usize, domains: &[usize]) -> LeafEvents {
        LeafEvents { leaf: id, branches: domains.iter().enumerate().rev().map(|(b, mask)|
            LeafBranchEvents { branch: format!("b{b}"),
                indices: (0..2).filter(|i| mask & (1 << i) != 0).collect(),
                no_hit: mask & 4 != 0,
            }).collect() }
    }

    #[test]
    fn forbids_splicing_hits_or_no_hits_from_alternating_cells() {
        let leaves = [leaf(31, &[1, 4]), leaf(7, &[4, 1])];
        let r = compare_leaf_events(&plan(&[Some(Hit(0)), Some(Hit(0))]), &leaves).unwrap();
        assert_eq!(r.status, ExcludedByJoint);
        assert_eq!(r.pointwise, [Some(true), Some(true)]);
        assert!(r.matching_leaves.is_empty());
        assert_eq!(r.first_rejections, [(31, 1), (7, 0)]);
        let r = compare_leaf_events(&plan(&[Some(NoHit), Some(Hit(0))]), &leaves).unwrap();
        assert_eq!((r.status, r.matching_leaves), (NotExcluded, vec![7]));
        let r = compare_leaf_events(&plan(&[Some(Hit(1)), Some(Hit(1))]), &leaves).unwrap();
        assert_eq!(r.status, ExcludedByBranch);
        assert_eq!(r.first_rejections, [(31, 0), (7, 0)]); // plan order, not row order.
    }

    #[test]
    fn pairwise_compatibility_is_not_joint_compatibility() {
        // Every two zero events have a matching cell; the full tuple has none.
        let leaves = [leaf(8, &[1, 1, 2]), leaf(3, &[1, 2, 1]), leaf(10, &[2, 1, 1])];
        let mut p = plan(&[Some(Hit(0)); 3]);
        assert_eq!(compare_leaf_events(&p, &leaves).unwrap().status, ExcludedByJoint);
        for i in 0..3 {
            p[i].requested = None;
            let report = compare_leaf_events(&p, &leaves).unwrap();
            assert_eq!(report.status, NotExcluded);
            assert_eq!(report.pointwise[i], None);
            assert_eq!(report.matching_leaves.len(), 1);
            p[i].requested = Some(Hit(0));
        }
    }

    #[test]
    fn empty_leaf_search_unscored_and_no_hit_are_different() {
        let p = plan(&[None, Some(NoHit)]);
        let empty = compare_leaf_events(&p, &[]).unwrap();
        assert_eq!(empty.status, NoSurvivingLeaf);
        assert_eq!(empty.pointwise, [None, Some(false)]);
        assert_eq!(compare_leaf_events(&plan(&[None]), &[]).unwrap().status, NoSurvivingLeaf);
        let a = [leaf(987, &[1, 4]), leaf(5, &[1, 6])];
        let r = compare_leaf_events(&plan(&[None, None]), &a).unwrap();
        assert_eq!(r.status, Unscored);
        assert!(r.matching_leaves.is_empty() && r.first_rejections.is_empty());
        assert_eq!(r.pointwise, [None, None]);
        let r = compare_leaf_events(&p, &a).unwrap();
        assert_eq!(r.matching_leaves, [987, 5]);
        assert_eq!(r.pointwise, [None, Some(true)]);
    }

    #[test]
    fn rejects_malformed_domains_even_if_unscored_or_already_excluded() {
        assert!(compare_leaf_events(&[], &[]).is_err());
        let q = plan(&[Some(Hit(1)), None]);
        let valid = leaf(99, &[1, 4]);
        assert!(compare_leaf_events(&q, &[valid.clone(), valid.clone()]).is_err());
        for mutate in 0..11 {
            let mut x = valid.clone();
            let i = x.branches.iter().position(|b| b.branch == "b1").unwrap();
            match mutate {
                0 => x.branches[i].indices = vec![1, 0],
                1 => x.branches[i].indices = vec![1, 1],
                2 => x.branches[i].indices = vec![2],
                3 => x.branches[i].no_hit = false, // zero candidates
                4 => x.branches[i].branch = "b0".into(),
                5 => x.branches[i].branch = "other".into(),
                6 => {x.branches.pop();}
                7..=10 => {
                    let mut p = q.clone();
                    match mutate {
                        7 => p[1].branch = " ".into(),
                        8 => p[1].branch = "b0".into(),
                        9 => p[1].knots = 0,
                        10 => p[1].requested = Some(Hit(2)),
                        _ => unreachable!(),
                    }
                    assert!(compare_leaf_events(&p, &[x]).is_err(),"{mutate}");
                    continue;
                }
                _ => unreachable!(),
            };
            x.branches.reverse(); // invalidate last row, following a known rejection
            assert!(compare_leaf_events(&q, &[x]).is_err(),"{mutate}");
        }
    }

    #[test]
    fn sparse_support_does_not_expand_grid_or_cross_branch_tuples() {
        let n = 72;
        let p: Vec<_> = (0..n).map(|i| BranchEventQuery {
            branch: format!("r{i}"),
            knots: usize::MAX, requested: if i % 2 == 0 {Some(NoHit)} else {Some(Hit(usize::MAX - 1))},
        }).collect();
        let leaf = LeafEvents { leaf: usize::MAX, branches: p.iter().map(|q|
            LeafBranchEvents { branch:q.branch.clone(), indices:vec![usize::MAX-1], no_hit: true }
        ).collect() };
        let r = compare_leaf_events(&p, &[leaf]).unwrap();
        assert_eq!(r.status, NotExcluded);
        assert_eq!(r.matching_leaves, [usize::MAX]);
    }

    #[test]
    fn exhaustive_oracle_enumerates_two_leaf_worlds_not_componentwise_splices() {
        // Seven nonempty domains per branch with outcomes {0,1,no-hit}.
        // 7^4 x 4^2 = 38,416 partial-observation queries.
        let outcome = [Some(Hit(0)), Some(Hit(1)), Some(NoHit), None];
        for encoded in 0..7_usize.pow(4) {
            let bits: Vec<_> = (0..4).map(|i| 1 + (encoded / 7_usize.pow(i)) % 7).collect();
            let leaves = [leaf(41, &bits[..2]), leaf(8, &bits[2..])];
            let worlds: Vec<_> = (0..2).flat_map(|l| {
                let b = &bits;
                (0..3).flat_map(move |a| (0..3).filter_map(move |c|
                    (b[2*l] & (1<<a) != 0 && b[2*l+1] & (1<<c) != 0).then_some((l,[a,c]))
                ))
            }).collect();
            for a in 0..4 {
                for b in 0..4 {
                    let observed = [a,b];
                    let any = observed != [3,3];
                    let expected:Vec<_> = (0..2)
                        .filter(|&l| any && worlds.iter().any(|(m, w)| *m == l &&
                            (0..2).all(|k| observed[k] == 3 || observed[k] == w[k])))
                        .map(|l| leaves[l].leaf).collect();
                    let marginal:Vec<_> = (0..2).map(|k| (observed[k] != 3).then(||
                        worlds.iter().any(|(_,w)| w[k] == observed[k])
                    )).collect();
                    let r = compare_leaf_events(&plan(&[outcome[a],outcome[b]]),&leaves).unwrap();
                    assert_eq!(r.matching_leaves, expected);
                    assert_eq!(r.pointwise, marginal);
                    assert_eq!(r.status, if !any { Unscored } else if !expected.is_empty() { NotExcluded }
                        else if marginal.contains(&Some(false)) { ExcludedByBranch } else { ExcludedByJoint });
                }
            }
        }
    }
}
