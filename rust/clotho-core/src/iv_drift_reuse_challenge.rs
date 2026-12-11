//! Compare independent sharp repeat-standard rate projections, never block intercepts.
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_forest_rational::Rat,
    iv_joint_forecast_calibration::decode_cf,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

pub struct Agreement {
    pub rate_difference: [Exact; 2],
    pub accumulated_difference: [Exact; 2],
    pub common_rate: Option<[Exact; 2]>,
    /// For the lower common rate, interpolate the old and new endpoint
    /// witnesses within each block using these upper-endpoint weights.
    pub common_weights: Option<[Exact; 2]>,
    pub separation: Exact,
    /// Block indices [lower-rate block providing an upper bound, higher-rate block providing a lower bound].
    pub separating_blocks: Option<[usize; 2]>,
    pub budget_decision: &'static str,
}

fn n(v: i64) -> Rat {
    Rat::from_i64(v)
}
fn decode(v: &Exact) -> Result<Rat, &'static str> {
    let x = decode_cf(&v.1)?;
    if v.0 && x == n(0) {
        return Err("negative zero is not a canonical slope");
    }
    Ok(if v.0 { n(0).sub(&x) } else { x })
}
fn upper_weight(v: &Rat, z: &[Rat; 2]) -> Rat {
    if z[0] == z[1] {
        n(0)
    } else {
        v.sub(&z[0]).div(&z[1].sub(&z[0]))
    }
}
/// `horizon` scales a rate discrepancy; this is a sensitivity budget,
/// not an assertion that the two measured laws persist into a later epoch.
pub fn compare(
    history: &[Exact; 2],
    replicate: &[Exact; 2],
    horizon: i64,
    budget: Fraction,
) -> Result<Agreement, &'static str> {
    let h = [decode(&history[0])?, decode(&history[1])?];
    let r = [decode(&replicate[0])?, decode(&replicate[1])?];
    let lim = f(budget)?;
    if h[0] > h[1] || r[0] > r[1] || horizon <= 0 || lim < n(0) {
        return Err(
            "require two ordered closed bands, a positive horizon and a nonnegative budget",
        );
    }
    let d = [r[0].sub(&h[1]), r[1].sub(&h[0])];
    let cost = d.clone().map(|x| x.mul(&n(horizon)));
    let neg_lim = n(0).sub(&lim);
    let budget_decision = if cost[0] >= neg_lim && cost[1] <= lim {
        "within_budget_for_all_rates"
    } else if cost[1] < neg_lim || cost[0] > lim {
        "outside_budget_for_all_rates"
    } else {
        "indeterminate"
    };
    let lo = r[0].clone().max(h[0].clone());
    let hi = r[1].clone().min(h[1].clone());
    let (common_rate, common_weights, separation) = if lo <= hi {
        (
            Some([cf(&lo), cf(&hi)]),
            Some([cf(&upper_weight(&lo, &h)), cf(&upper_weight(&lo, &r))]),
            cf(&n(0)),
        )
    } else {
        (None, None, cf(&lo.sub(&hi)))
    };
    Ok(Agreement {
        rate_difference: [cf(&d[0]), cf(&d[1])],
        accumulated_difference: [cf(&cost[0]), cf(&cost[1])],
        common_rate,
        common_weights,
        separation,
        separating_blocks: if h[1] < r[0] {
            Some([0, 1])
        } else if r[1] < h[0] {
            Some([1, 0])
        } else {
            None
        },
        budget_decision,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contact_is_compatible_and_tolerance_boundary_is_inclusive() {
        let a = [cf(&n(2)), cf(&n(3))];
        let b = [cf(&n(3)), cf(&n(4))];
        let c = compare(&a, &b, 2, [4, 1]).unwrap();
        assert_eq!(c.common_rate, Some([cf(&n(3)), cf(&n(3))]));
        assert_eq!(c.common_weights, Some([cf(&n(1)), cf(&n(0))]));
        assert_eq!(c.budget_decision, "within_budget_for_all_rates");
        let b = [cf(&n(-2)), cf(&n(-1))];
        let c = compare(&a, &b, 2, [6, 1]).unwrap();
        assert_eq!(c.budget_decision, "indeterminate");
        assert_eq!(c.accumulated_difference, [cf(&n(-10)), cf(&n(-6))]);
        assert_eq!(c.separation, cf(&n(3)));
    }
    #[test]
    fn comparisons_do_not_lose_sub_ulp_rate_disagreements() {
        let tiny = n(1).div(&n(i64::MAX).mul(&n(i64::MAX)));
        let v = n(1).add(&tiny);
        let z = compare(&[cf(&n(1)), cf(&n(1))], &[cf(&v), cf(&v)], 1, [0, 1]).unwrap();
        assert!(z.common_rate.is_none());
        assert_eq!(z.separation, cf(&tiny));
        assert_eq!(z.budget_decision, "outside_budget_for_all_rates");
    }
}
