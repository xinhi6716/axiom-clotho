//! Partial identification of two services' success counts on the same offered owners.
//!
//! Each owner has one real target. Testing *both* issued sets against this
//! SAME value gives a subset of {neither, A only, B only, both}. A missing
//! label leaves the whole real line possible, not zero and not an omitted
//! opportunity. A separately justified closed union can restrict an unobserved
//! target. A documented no-issue is no successful service, not a wrong label.
//!
//! Per-owner attainable A-minus-B increments are subsets of {-1,0,+1}.
//! Their exact integer set sum is a step-2 progression when all nonsingletons
//! are {-1,+1}, or a contiguous interval otherwise: adding any nontrivial
//! contiguous increment bridges all parity gaps. This is an exact product
//! result for freely combinable owner truths, otherwise an outer bound. This
//! is NOT statistical independence, significance, or a coverage guarantee.

use std::collections::{BTreeMap, BTreeSet};

const MAX_OWNERS: usize = 4096;
const MAX_ISLANDS: usize = 64;
type Error = &'static str;
type Intervals = Vec<[f64; 2]>;

fn id(x: &str) -> bool {
    !x.is_empty() && x.len() <= 256 && x.trim() == x && !x.chars().any(char::is_control)
}
fn validate_set(x: &[[f64; 2]]) -> Result<(), Error> {
    if x.is_empty()
        || x.len() > MAX_ISLANDS
        || x.iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || p[0] > p[1])
        || x.windows(2).any(|w| w[0][1] >= w[1][0])
    {
        return Err(
            "expected 1..64 finite, sorted, disjoint and strictly separated closed islands",
        );
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub enum Decision {
    Issued { at: f64, support: Intervals },
    NoIssue { at: f64 },
}
impl Decision {
    fn decision_at(&self) -> f64 {
        match self {
            Self::Issued { at, .. } | Self::NoIssue { at } => *at,
        }
    }
    fn support(&self) -> &[[f64; 2]] {
        match self {
            Self::Issued { support, .. } => support,
            Self::NoIssue { .. } => &[],
        }
    }
}

#[derive(Clone, Debug)]
pub struct Opportunity {
    pub owner_id: String,
    pub issue_at_s: f64,
    pub target_at_s: f64,
    pub arm_a: Decision,
    pub arm_b: Decision,
}

#[derive(Clone, Debug)]
pub struct Population {
    offers: BTreeMap<String, Opportunity>,
}

/// Qualify and freeze all offered owners and both received or explicitly
/// declined predictions in a single pretarget archive. These timestamps and
/// the independent preexisting registered-owner roster are external evidence.
pub fn freeze(
    registered: &[String],
    offers: Vec<Opportunity>,
    registered_at: f64,
    archived_at: f64,
    qualified: bool,
) -> Result<Population, Error> {
    if !qualified
        || !registered_at.is_finite()
        || !archived_at.is_finite()
        || registered.is_empty()
        || registered.len() > MAX_OWNERS
        || registered.len() != offers.len()
    {
        return Err("complete, qualified, pretarget registered population required");
    }
    let owners: BTreeSet<_> = registered.iter().map(String::as_str).collect();
    if owners.len() != registered.len() || !owners.iter().all(|s| id(s)) {
        return Err("invalid or duplicate registered physical owner");
    }
    let mut map = BTreeMap::new();
    for o in offers {
        if !owners.contains(o.owner_id.as_str())
            || !o.issue_at_s.is_finite()
            || !o.target_at_s.is_finite()
            || !(o.issue_at_s <= archived_at && archived_at < o.target_at_s)
        {
            return Err("foreign owner or issue/archive is not strictly pretarget");
        }
        for arm in [&o.arm_a, &o.arm_b] {
            let at = arm.decision_at();
            if !at.is_finite() || !(registered_at < at && at <= o.issue_at_s) {
                return Err("both documented decisions must be after registration and by issue");
            }
            if let Decision::Issued { support, .. } = arm {
                validate_set(support)?;
            }
        }
        if map.insert(o.owner_id.clone(), o).is_some() {
            return Err("duplicate offered owner");
        }
    }
    Ok(Population { offers: map })
}

#[derive(Clone, Debug)]
pub enum Truth {
    Known(f64),
    Bounded(Intervals),
}
#[derive(Clone, Debug)]
pub struct Evidence {
    pub owner_id: String,
    pub target_at_s: f64,
    pub available_at_s: Option<f64>,
    pub same_clock: bool,
    pub qualified: bool,
    pub truth: Option<Truth>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnerCells {
    pub owner_id: String,
    pub truth_status: &'static str,
    /// neither, A only, B only, both
    pub possible_cells: [bool; 4],
    pub differences: Vec<i32>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Progression {
    pub min: i32,
    pub max: i32,
    pub step: i32,
    pub tie_possible: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceBounds {
    pub offered: usize,
    pub issued: [usize; 2],
    /// observed known, bounded only, unrestricted
    pub truth_count: [usize; 3],
    pub arm_success_ranges: [[i32; 2]; 2],
    /// A lower minus B upper and A upper minus B lower: ignores same truth.
    pub independent_difference_range: [i32; 2],
    pub paired_difference: Progression,
    pub product_qualified: bool,
    pub rows: Vec<OwnerCells>,
}

// The endpoint ordering for supplied finite binary64 numbers is exact. Also
// examine the open real cell to the right of EACH endpoint without taking a
// rounded midpoint (adjacent binary64 endpoints still enclose real values).
fn contains(set: &[[f64; 2]], t: f64, just_right: bool) -> bool {
    let i = set.partition_point(|p| p[0] <= t);
    i > 0
        && if just_right {
            t < set[i - 1][1]
        } else {
            t <= set[i - 1][1]
        }
}
fn cells(a: &[[f64; 2]], b: &[[f64; 2]], domain: Option<&[[f64; 2]]>) -> [bool; 4] {
    let mut endpoints = Vec::new();
    for set in [a, b, domain.unwrap_or(&[])] {
        for q in set {
            endpoints.push(q[0]);
            endpoints.push(q[1]);
        }
    }
    endpoints.sort_by(|x, y| x.partial_cmp(y).expect("validated finite endpoint"));
    endpoints.dedup_by(|x, y| *x == *y);
    let mut possible = [false; 4];
    // All forecasts have finite endpoints. If there is no restricted target
    // set the open left tail exists even below the least representable float.
    possible[0] = domain.is_none();
    for v in endpoints {
        for right in [false, true] {
            if domain.map_or(true, |d| contains(d, v, right)) {
                let k = usize::from(contains(a, v, right)) + 2 * usize::from(contains(b, v, right));
                possible[k] = true;
            }
        }
    }
    possible
}
fn differences(c: [bool; 4]) -> Vec<i32> {
    let mut v = Vec::with_capacity(3);
    if c[2] {
        v.push(-1);
    }
    if c[0] || c[3] {
        v.push(0);
    }
    if c[1] {
        v.push(1);
    }
    v
}
#[derive(Default)]
struct Sum {
    min: i32,
    max: i32,
    unit_step: bool,
}
impl Sum {
    fn add(&mut self, d: &[i32]) {
        self.min += d[0];
        self.max += d[d.len() - 1];
        self.unit_step |= d.windows(2).any(|x| x[1] - x[0] == 1);
    }
    fn finish(&self) -> Progression {
        let step = if self.min != self.max && !self.unit_step {
            2
        } else {
            1
        };
        Progression {
            min: self.min,
            max: self.max,
            step,
            tie_possible: self.min <= 0 && 0 <= self.max && (-self.min) % step == 0,
        }
    }
}

/// Strictly post-target. An absent, unqualified or late observation is never
/// imputed as an outcome. The caller can attest freely combinable feasible
/// domains to obtain a sharp attainable set, not just an outer comparison.
pub fn bound(
    pop: &Population,
    records: &[Evidence],
    score_at: f64,
    product_qualified: bool,
) -> Result<ServiceBounds, Error> {
    if !score_at.is_finite()
        || pop.offers.values().any(|o| o.target_at_s >= score_at)
        || records.len() > pop.offers.len()
    {
        return Err("strictly post-target scoring over the original cohort required");
    }
    let mut by_owner = BTreeMap::new();
    for e in records {
        let o = pop.offers.get(&e.owner_id).ok_or("foreign target owner")?;
        if by_owner.insert(e.owner_id.as_str(), e).is_some() {
            return Err("duplicate target owner");
        }
        if e.target_at_s != o.target_at_s
            || !e.target_at_s.is_finite()
            || e.available_at_s.map_or(false, |v| {
                !v.is_finite() || (e.same_clock && v < e.target_at_s)
            })
        {
            return Err("wrong target time or impossible availability");
        }
    }
    let mut issued = [0; 2];
    let mut truth_count = [0; 3];
    let mut marginal = [[0i32; 2]; 2];
    let mut sum = Sum::default();
    let mut rows = Vec::with_capacity(pop.offers.len());
    for (owner, o) in &pop.offers {
        let visible = by_owner.get(owner.as_str()).filter(|e| {
            e.qualified && e.same_clock && e.available_at_s.map_or(false, |v| v <= score_at)
        });
        let truth = if let Some(e) = visible {
            Some(
                e.truth
                    .as_ref()
                    .ok_or("visible qualified target evidence is missing")?,
            )
        } else {
            None
        };
        let point: [[f64; 2]; 1];
        let (kind, domain): (usize, Option<&[[f64; 2]]>) = match truth {
            Some(Truth::Known(y)) => {
                if !y.is_finite() {
                    return Err("qualified exact target must be finite");
                }
                point = [[*y, *y]];
                (0, Some(&point))
            }
            Some(Truth::Bounded(d)) => {
                validate_set(d)?;
                (1, Some(d))
            }
            None => (2, None),
        };
        let a = o.arm_a.support();
        let b = o.arm_b.support();
        issued[0] += usize::from(!a.is_empty());
        issued[1] += usize::from(!b.is_empty());
        truth_count[kind] += 1;
        let c = cells(a, b, domain);
        let d = differences(c);
        if d.is_empty() {
            return Err("empty truth domain");
        }
        sum.add(&d);
        for (j, bit) in [1usize, 2].into_iter().enumerate() {
            let hit = (0..4).any(|k| c[k] && k & bit != 0);
            let miss = (0..4).any(|k| c[k] && k & bit == 0);
            marginal[j][0] += i32::from(!miss);
            marginal[j][1] += i32::from(hit);
        }
        rows.push(OwnerCells {
            owner_id: owner.clone(),
            truth_status: ["known", "bounded", "unrestricted"][kind],
            possible_cells: c,
            differences: d,
        });
    }
    Ok(ServiceBounds {
        offered: rows.len(),
        issued,
        truth_count,
        arm_success_ranges: marginal,
        independent_difference_range: [
            marginal[0][0] - marginal[1][1],
            marginal[0][1] - marginal[1][0],
        ],
        paired_difference: sum.finish(),
        product_qualified,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(x: f64) -> Decision {
        Decision::Issued {
            at: 1.,
            support: vec![[x, x]],
        }
    }
    fn band(x: f64, y: f64) -> Decision {
        Decision::Issued {
            at: 1.,
            support: vec![[x, y]],
        }
    }
    fn no() -> Decision {
        Decision::NoIssue { at: 1. }
    }
    fn population(ab: &[(Decision, Decision)]) -> Population {
        let owners: Vec<_> = (0..ab.len()).map(|j| format!("unit{j}")).collect();
        let offers = ab
            .iter()
            .zip(&owners)
            .map(|((a, b), owner)| Opportunity {
                owner_id: owner.clone(),
                issue_at_s: 1.,
                target_at_s: 3.,
                arm_a: a.clone(),
                arm_b: b.clone(),
            })
            .collect();
        freeze(&owners, offers, 0., 2., true).unwrap()
    }
    fn row(i: usize, truth: Truth) -> Evidence {
        Evidence {
            owner_id: format!("unit{i}"),
            target_at_s: 3.,
            available_at_s: Some(3.125),
            same_clock: true,
            qualified: true,
            truth: Some(truth),
        }
    }

    #[test]
    fn held_same_truth_reverses_independent_uncertainty_about_winner() {
        let mut v = vec![(point(0.), point(1.)); 2];
        v.extend((0..3).map(|_| (point(0.), band(0., 2.))));
        v.extend((0..2).map(|_| (band(0., 2.), point(0.))));
        v.extend((0..3).map(|_| (point(0.), point(0.))));
        v.push((no(), no()));
        v.push((no(), point(1.)));
        let p = population(&v);
        let b = bound(
            &p,
            &[row(0, Truth::Known(1.)), row(1, Truth::Known(1.))],
            4.,
            true,
        )
        .unwrap();
        assert_eq!(
            (b.offered, b.issued, b.truth_count),
            (12, [10, 11], [2, 0, 10])
        );
        assert_eq!(b.arm_success_ranges, [[0, 8], [2, 11]]);
        assert_eq!(b.independent_difference_range, [-11, 6]);
        assert_eq!(
            b.paired_difference,
            Progression {
                min: -6,
                max: 0,
                step: 1,
                tie_possible: true
            }
        );
    }
    #[test]
    fn missing_disconnected_truth_has_real_parity_holes() {
        let p = population(&vec![(point(-1.), point(1.)); 13]);
        let mut evidence: Vec<_> = (0..13)
            .map(|i| row(i, Truth::Bounded(vec![[-1., -1.], [1., 1.]])))
            .collect();
        let s = bound(&p, &evidence, 4., true).unwrap();
        assert_eq!(s.truth_count, [0, 13, 0]);
        assert_eq!(
            s.paired_difference,
            Progression {
                min: -13,
                max: 13,
                step: 2,
                tie_possible: false
            }
        );
        // Dropping one restriction leaves the gap open but the owner stays.
        evidence.pop();
        let s = bound(&p, &evidence, 4., false).unwrap();
        assert_eq!(
            s.paired_difference,
            Progression {
                min: -13,
                max: 13,
                step: 1,
                tie_possible: true
            }
        );
        assert!(!s.product_qualified);
        assert_eq!(s.truth_count, [0, 12, 1]);
        assert_eq!(s.offered, 13);
    }
    #[test]
    fn exact_sweep_includes_open_real_cells_even_between_adjacent_binary64_numbers() {
        let a = 1.;
        let b = f64::from_bits(1f64.to_bits() + 1);
        // Within [a,b] the two endpoint singleton arms leave the unrepresentable open interval.
        assert_eq!(
            cells(&[[a, a]], &[[b, b]], Some(&[[a, b]])),
            [true, true, true, false]
        );
        assert_eq!(
            cells(&[[a, a]], &[[b, b]], Some(&[[a, a], [b, b]])),
            [false, true, true, false]
        );
        assert_eq!(
            cells(&[[a, b]], &[[b, b]], Some(&[[b, b]])),
            [false, false, false, true]
        );
        assert_eq!(
            cells(&[[-f64::MAX, f64::MAX]], &[], None),
            [true, true, false, false]
        );
    }
    #[test]
    fn unavailable_truth_does_not_reach_the_comparison_or_shrink_the_roster() {
        let p = population(&[(point(1.), point(2.)), (no(), no())]);
        let base = bound(&p, &[], 4., true).unwrap();
        let mut e = row(0, Truth::Known(42.));
        e.available_at_s = Some(5.);
        assert_eq!(bound(&p, &[e.clone()], 4., true).unwrap(), base);
        e.truth = Some(Truth::Bounded(vec![[20., -2.]]));
        assert_eq!(bound(&p, &[e.clone()], 4., true).unwrap(), base);
        e.available_at_s = Some(3.5);
        assert!(bound(&p, &[e.clone()], 4., true).is_err());
        e.qualified = false;
        assert_eq!(bound(&p, &[e.clone()], 4., true).unwrap(), base);
        e.owner_id = "foreign".into();
        assert!(bound(&p, &[e], 4., true).is_err());
        assert!(bound(&p, &[], 3., true).is_err());
    }
    #[test]
    fn progression_matches_enumerated_integer_sum_across_all_increment_shapes() {
        let sets = [
            vec![-1],
            vec![0],
            vec![1],
            vec![-1, 0],
            vec![0, 1],
            vec![-1, 1],
            vec![-1, 0, 1],
        ];
        for a in &sets {
            for b in &sets {
                for c in &sets {
                    for d in &sets {
                        let mut raw: BTreeSet<i32> = [0i32].into_iter().collect();
                        let mut s = Sum::default();
                        for x in [a, b, c, d] {
                            raw = raw
                                .iter()
                                .flat_map(|&p| x.iter().map(move |&z| p + z))
                                .collect();
                            s.add(x);
                        }
                        let p = s.finish();
                        let got: BTreeSet<_> = (p.min..=p.max).step_by(p.step as usize).collect();
                        assert_eq!(raw, got);
                        assert_eq!(raw.contains(&0), p.tie_possible);
                    }
                }
            }
        }
    }
}
