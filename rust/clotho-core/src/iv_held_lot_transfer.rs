//! Paired evaluation of one externally frozen candidate and baseline on an offered
//! population of physical lots. Equal-weight owners *inside* each lot, then equal
//! lot weight. No fitting, threshold search, confidence bound, or causal inference.
//! The supplied owner summaries and registration/independence assertions are not
//! authenticated by this calculation.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

const MAX_LOTS: usize = 120; // probabilities have an exactly representable 2^n denominator in u128
const MAX_OWNERS: usize = 4096;

#[derive(Clone, Debug)]
pub struct RegisteredLot {
    pub lot_id: String,
    pub owner_ids: Vec<String>,
}
#[derive(Clone, Debug)]
pub struct Registration {
    pub candidate_id: String,
    pub baseline_id: String,
    pub information_set_id: String,
    pub knot_mask_id: String,
    /// Positive common amperes in the dimensionless transform asinh(I / scale).
    pub asinh_scale_a: [i64; 2],
    /// The denominator of each submitted raw/asinh rational must divide its
    /// predeclared metric denominator. Off-lattice values are never rounded.
    pub loss_denominators: [i64; 2],
    pub comparison_and_roster_frozen_before_labels: bool,
    pub disjoint_held_owners_and_lots: bool,
    pub independent_fair_lot_signs_under_null: bool,
    /// Different null: independent per-lot *joint margin* successes, each
    /// with probability <=1/2. Raw-direction qualification does not imply it.
    pub independent_material_success_at_most_half_under_null: bool,
    pub lots: Vec<RegisteredLot>,
}
#[derive(Clone, Debug)]
pub struct ArmLoss {
    /// Paired, complete, equal-knot owner MAEs, supplied as [numerator, denominator].
    pub raw_mae_a: [i64; 2],
    pub asinh_mae: [i64; 2],
}
#[derive(Clone, Debug)]
pub struct Evidence {
    pub lot_id: String,
    pub owner_id: String,
    pub common_complete_curve_qualified: bool,
    pub candidate: Option<ArmLoss>,
    pub baseline: Option<ArmLoss>,
}
#[derive(Debug)]
pub struct LotScore {
    pub lot_id: String,
    pub offered_owners: usize,
    pub qualified_owners: usize,
    /// "win", "loss", "tie", or "incomplete" for the candidate in raw amperes.
    pub raw_comparison: &'static str,
    pub material_margin_win: Option<bool>,
    /// Candidate raw, baseline raw, candidate asinh, baseline asinh.
    pub means_cf: Option<[Exact; 4]>,
}
#[derive(Debug)]
pub struct Comparison {
    pub offered_owners: usize,
    pub qualified_owners: usize,
    pub complete_lots: usize,
    pub raw_sign_wins: usize,
    pub raw_sign_losses: usize,
    pub raw_sign_ties: usize,
    /// Confirmed strictly material AND non-degrading lots; denominator is
    /// every offered lot, even when some cannot yet be evaluated.
    pub joint_material_lot_wins: usize,
    pub joint_margin_p: Option<[u128; 2]>,
    pub joint_margin_pass: Option<bool>,
    pub equal_lot_means_cf: Option<[Exact; 4]>,
    pub raw_strict_five_percent: Option<bool>,
    pub asinh_nondegradation: Option<bool>,
    pub descriptive_pass: Option<bool>,
    /// Exact, reduced upper tail, not an asymptotic p-value. None when ineligible.
    pub sign_p: Option<[u128; 2]>,
    pub gate_pass: Option<bool>,
    pub status: &'static str,
    pub rows: Vec<LotScore>,
}

fn id(s: &str) -> bool {
    !s.is_empty() && s.len() <= 256 && s.trim() == s && !s.chars().any(char::is_control)
}
fn rational(x: [i64; 2], denominator: i64) -> Result<Rat, &'static str> {
    let [n, d] = x;
    if n < 0 || d <= 0 || denominator % d != 0 {
        return Err("Expected a nonnegative rational on the exact registered loss lattice");
    }
    Ok(Rat::from_i64(n).div(&Rat::from_i64(d)))
}
fn zero4() -> [Rat; 4] {
    std::array::from_fn(|_| Rat::from_i64(0))
}
fn average(x: &[Rat; 4], n: usize) -> [Rat; 4] {
    let denom = Rat::from_i64(n as i64);
    std::array::from_fn(|j| x[j].div(&denom))
}
fn exact4(x: &[Rat; 4]) -> [Exact; 4] {
    std::array::from_fn(|j| cf(&x[j]))
}

/// Binomial(n, 1/2) upper tail at w. The caller chooses the correct risk
/// set for its null. n<=120 also leaves room for the 5% threshold comparison.
fn sign_tail(w: usize, n: usize) -> [u128; 2] {
    debug_assert!(w <= n && n <= MAX_LOTS);
    let mut row = [0u128; MAX_LOTS + 1];
    row[0] = 1;
    for i in 1..=n {
        for k in (1..=i).rev() {
            row[k] += row[k - 1];
        }
    }
    let num = row[w..=n].iter().sum::<u128>();
    let den = 1u128 << n;
    let shift = num.trailing_zeros().min(den.trailing_zeros());
    [num >> shift, den >> shift]
}

fn criteria(means: &[Rat; 4]) -> (bool, bool) {
    (
        means[0].mul(&Rat::from_i64(20)) < means[1].mul(&Rat::from_i64(19)),
        means[2] <= means[3],
    )
}

/// No silently dropping owners/lots: descriptive full-roster means and the
/// inferential gate are absent unless every registered owner is qualified.
/// Sign wins are simple raw advantages; the >5% guard is on the separate
/// equally weighted full-roster means and is not applied to each sign.
pub fn compare(r: &Registration, submitted: &[Evidence]) -> Result<Comparison, &'static str> {
    if !r.comparison_and_roster_frozen_before_labels || !r.disjoint_held_owners_and_lots {
        return Err("Require a pretarget frozen comparison/roster and genuinely disjoint held lots and owners");
    }
    if ![
        &r.candidate_id,
        &r.baseline_id,
        &r.information_set_id,
        &r.knot_mask_id,
    ]
    .iter()
    .all(|s| id(s))
        || r.candidate_id == r.baseline_id
        || r.asinh_scale_a.iter().any(|&v| v <= 0)
        || r.loss_denominators.iter().any(|&v| v <= 0)
    {
        return Err(
            "Invalid arm identity, registered coordinate/information set, scale or loss lattice",
        );
    }
    if r.lots.is_empty() || r.lots.len() > MAX_LOTS || submitted.len() > MAX_OWNERS {
        return Err("Expected 1..120 predeclared held lots and at most 4096 owners");
    }
    let mut lots = BTreeSet::new();
    let mut owners = BTreeMap::new();
    for (i, lot) in r.lots.iter().enumerate() {
        if !id(&lot.lot_id)
            || !lots.insert(lot.lot_id.as_str())
            || lot.owner_ids.is_empty()
            || lot.owner_ids.len() > MAX_OWNERS - owners.len()
        {
            return Err("Invalid, empty, duplicate or oversized lot roster");
        }
        for owner in &lot.owner_ids {
            if !id(owner) || owners.insert(owner.as_str(), i).is_some() {
                return Err(
                    "Physical owner IDs must be unique across the complete held population",
                );
            }
        }
    }
    let mut seen = BTreeSet::new();
    let mut sums: Vec<([Rat; 4], usize)> = r.lots.iter().map(|_| (zero4(), 0)).collect();
    for row in submitted {
        let &i = owners
            .get(row.owner_id.as_str())
            .ok_or("Unregistered owner in held evidence")?;
        if r.lots[i].lot_id != row.lot_id || !seen.insert(row.owner_id.as_str()) {
            return Err("Wrong lot or repeated held owner");
        }
        let (a,b)=match (&row.candidate,&row.baseline,row.common_complete_curve_qualified) {
            (None,None,false)=>continue,
            (Some(a),Some(b),true)=>(a,b),
            _=>return Err("Only jointly complete qualified pairs carry both arm losses; unknowns carry neither"),
        };
        let vals = [a.raw_mae_a, b.raw_mae_a, a.asinh_mae, b.asinh_mae];
        for (j, v) in vals.into_iter().enumerate() {
            sums[i].0[j] = sums[i].0[j].add(&rational(v, r.loss_denominators[j / 2])?);
        }
        sums[i].1 += 1;
    }
    let mut result = Comparison {
        offered_owners: owners.len(),
        qualified_owners: 0,
        complete_lots: 0,
        raw_sign_wins: 0,
        raw_sign_losses: 0,
        raw_sign_ties: 0,
        joint_material_lot_wins: 0,
        joint_margin_p: None,
        joint_margin_pass: None,
        equal_lot_means_cf: None,
        raw_strict_five_percent: None,
        asinh_nondegradation: None,
        descriptive_pass: None,
        sign_p: None,
        gate_pass: None,
        status: "incomplete_offered_roster",
        rows: Vec::new(),
    };
    let mut lot_sums = zero4();
    for (lot, (sum, n)) in r.lots.iter().zip(sums) {
        result.qualified_owners += n;
        let mut score = LotScore {
            lot_id: lot.lot_id.clone(),
            offered_owners: lot.owner_ids.len(),
            qualified_owners: n,
            raw_comparison: "incomplete",
            material_margin_win: None,
            means_cf: None,
        };
        if n == lot.owner_ids.len() {
            result.complete_lots += 1;
            let m = average(&sum, n);
            let (margin, transform) = criteria(&m);
            score.material_margin_win = Some(margin && transform);
            result.joint_material_lot_wins += usize::from(margin && transform);
            score.raw_comparison = match m[0].cmp(&m[1]) {
                Ordering::Less => {
                    result.raw_sign_wins += 1;
                    "win"
                }
                Ordering::Greater => {
                    result.raw_sign_losses += 1;
                    "loss"
                }
                Ordering::Equal => {
                    result.raw_sign_ties += 1;
                    "tie"
                }
            };
            score.means_cf = Some(exact4(&m));
            for j in 0..4 {
                lot_sums[j] = lot_sums[j].add(&m[j]);
            }
        }
        result.rows.push(score);
    }
    if result.complete_lots != r.lots.len() {
        return Ok(result);
    }
    let means = average(&lot_sums, r.lots.len());
    let (raw, transformed) = criteria(&means);
    let descriptive = raw && transformed;
    result.equal_lot_means_cf = Some(exact4(&means));
    result.raw_strict_five_percent = Some(raw);
    result.asinh_nondegradation = Some(transformed);
    result.descriptive_pass = Some(descriptive);
    if r.independent_material_success_at_most_half_under_null {
        let p = sign_tail(result.joint_material_lot_wins, r.lots.len());
        result.joint_margin_p = Some(p);
        result.joint_margin_pass = Some(20 * p[0] <= p[1]);
    }
    let n = result.raw_sign_wins + result.raw_sign_losses;
    if !r.independent_fair_lot_signs_under_null {
        result.status = "descriptive_only_sign_null_not_qualified";
    } else if n == 0 {
        result.status = "descriptive_only_no_nontied_lots";
    } else {
        let p = sign_tail(result.raw_sign_wins, n);
        let pass = descriptive && 20 * p[0] <= p[1];
        result.sign_p = Some(p);
        result.gate_pass = Some(pass);
        result.status = if pass { "gate_pass" } else { "gate_fail" };
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn maximum_tail_and_discrete_boundaries() {
        assert_eq!(sign_tail(120, 120), [1, 1u128 << 120]);
        assert_eq!(sign_tail(0, 120), [1, 1]);
        assert_eq!(sign_tail(6, 12), [1255, 2048]);
        assert_eq!(sign_tail(16, 23), [763, 16384]);
        assert_eq!(sign_tail(4, 4), [1, 16]);
        assert_eq!(sign_tail(5, 5), [1, 32]);
        for n in 1..=120 {
            for k in [1, n / 2 + 1, n] {
                let [a, b] = sign_tail(k, n);
                let [c, d] = sign_tail(n + 1 - k, n);
                // Null symmetry without overflowing u128 on a common 120-bit scale.
                let unit = b.max(d);
                assert_eq!(a * (unit / b) + c * (unit / d), unit);
            }
        }
    }
}
