//! Learn how much to trust the matched-history anchor using whole-owner OOF errors.
//! One preselected complete pair per physical owner; never pass repeated identities as aliases.
use crate::{
    iv_forest_rational::Rat,
    iv_joint_forecast_calibration::decode_cf,
    iv_owner_robust_blend::{apply_weight, fit as blend, RobustBlend},
    iv_paired_reference_ridge::{Models, Plan},
    iv_shape_basis::canonical_shape_id,
    iv_short_clock_moments::Exact,
};
use std::error::Error;

pub const MIN_OWNERS: usize = 3;
pub const MAX_OWNERS: usize = 12;

#[derive(Clone)]
pub struct OwnerRow<'a> {
    pub owner: &'a str,
    pub x: [f64; 5],
    pub y: f64,
}

fn oof(
    plan: &Plan,
    sorted: &[&OwnerRow<'_>],
    alpha: f64,
) -> Result<Vec<Vec<[f64; 3]>>, Box<dyn Error>> {
    let mut groups = Vec::with_capacity(sorted.len());
    for (i, val) in sorted.iter().enumerate() {
        let (x, y): (Vec<_>, Vec<_>) = sorted
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, r)| (r.x, r.y))
            .unzip();
        // Neither scaler, intercept, residual target nor Ridge solve sees val.
        let inner = Models::fit(plan.clone(), &x, &y, alpha)?;
        let p = inner.predict(&val.x)?;
        groups.push(vec![[p.direct, p.hybrid, val.y]]);
    }
    Ok(groups)
}

/// Alpha, histories and the externally calibrated fixture are fixed across folds.
/// Inner OOF rows are discarded after selecting the midpoint of all minimizers.
/// Fit final arms on all design owners only after selecting the exact weight.
pub fn fit(
    plan: Plan,
    owners: &[OwnerRow<'_>],
    alpha: f64,
) -> Result<(Models, RobustBlend), Box<dyn Error>> {
    if !(MIN_OWNERS..=MAX_OWNERS).contains(&owners.len()) {
        return Err("require 3..12 whole design owners".into());
    }
    let mut sorted: Vec<_> = owners.iter().collect();
    sorted.sort_by_key(|r| r.owner);
    if sorted.iter().any(|r| !canonical_shape_id(r.owner))
        || sorted.windows(2).any(|a| a[0].owner == a[1].owner)
    {
        return Err("one preselected pair per distinct physical owner".into());
    }
    let stats = blend(&oof(&plan, &sorted, alpha)?)?;
    FrozenWeight::restore(
        &stats.weight,
        &stats.full_optimal,
        &stats.worst_train_mae,
        &stats.endpoints_worst_train_mae,
    )?;
    let (x, y): (Vec<_>, Vec<_>) = sorted.iter().map(|r| (r.x, r.y)).unzip();
    Ok((Models::fit(plan, &x, &y, alpha)?, stats))
}

/// Canonical, bounded exact-arithmetic weight; validates once before a query packet.
pub struct FrozenWeight(Rat);
impl FrozenWeight {
    /// Internal consistency is checkable without labels, not evidence of honest enrollment.
    pub fn restore(
        weight: &Exact,
        opt: &[Exact; 2],
        worst: &Exact,
        arms: &[Exact; 2],
    ) -> Result<Self, &'static str> {
        let nonnegative = |v: &Exact| {
            if v.0 {
                return Err("expected nonnegative exact OOF statistic");
            }
            decode_cf(&v.1)
        };
        let (w, l, h) = (
            nonnegative(weight)?,
            nonnegative(&opt[0])?,
            nonnegative(&opt[1])?,
        );
        let (v, d, r) = (
            nonnegative(worst)?,
            nonnegative(&arms[0])?,
            nonnegative(&arms[1])?,
        );
        let (z, o) = (Rat::from_i64(0), Rat::from_i64(1));
        if l > h
            || h > o
            || w != l.add(&h).div(&Rat::from_i64(2))
            || v > d
            || v > r
            || (v == d) != (h == o)
            || (v == r) != (l == z)
        {
            return Err("inconsistent OOF optimum, midpoint or endpoint losses");
        }
        Ok(Self(w))
    }

    /// Exact interpolation of the two binary64 forecasts, not a prediction interval.
    pub fn predict(
        &self,
        direct: f64,
        hybrid: f64,
    ) -> Result<(Exact, [Option<f64>; 2]), &'static str> {
        apply_weight(&self.0, [direct, hybrid])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn plan() -> Plan {
        Plan {
            delay: [1, 2, 4],
            fixture_h2_minus_h1: [0., 0., 0.],
        }
    }
    fn fixture() -> Vec<OwnerRow<'static>> {
        [
            ("a", [0., 1., 2., 0., 1.]),
            ("b", [1., 1., 4., -1., 0.]),
            ("c", [-3., 2., 7., 0., 1.]),
            ("d", [9., 2., 3., 4., 5.]),
        ]
        .into_iter()
        .map(|(owner, x)| OwnerRow {
            owner,
            x,
            y: plan().anchor(&x).unwrap() / 4. - 0.75,
        })
        .collect()
    }
    fn q(s: &[&str]) -> Exact {
        (false, s.iter().map(|v| v.to_string()).collect())
    }
    #[test]
    fn own_label_cannot_affect_inner_predictions_or_scalers() {
        let mut rows = fixture();
        let a = oof(&plan(), &rows.iter().collect::<Vec<_>>(), 25.).unwrap();
        rows[1].y += 1e5;
        let b = oof(&plan(), &rows.iter().collect::<Vec<_>>(), 25.).unwrap();
        assert_eq!(&a[1][0][..2], &b[1][0][..2]);
        assert_ne!(a[1][0][2], b[1][0][2]);
        assert_ne!(a[0][0][0], b[0][0][0]);
        rows[1].owner = rows[0].owner;
        assert!(fit(plan(), &rows, 25.).is_err());
        assert!(fit(plan(), &rows[..2], 25.).is_err());
    }
    #[test]
    fn exact_fit_range_and_fixed_arm_tie_consistency() {
        let zero = q(&["0"]);
        let one = q(&["1"]);
        let half = q(&["0", "10"]);
        let endpoints = [zero.clone(), one.clone()];
        let losses = [one.clone(), one.clone()];
        let ok = FrozenWeight::restore(&half, &endpoints, &one, &losses).unwrap();
        assert_eq!(
            ok.predict(-3., 5.).unwrap(),
            (one.clone(), [Some(1.), Some(1.)])
        );
        assert!(FrozenWeight::restore(&zero, &endpoints, &one, &losses).is_err());
        assert!(FrozenWeight::restore(&half, &endpoints, &zero, &losses).is_err());
        assert!(FrozenWeight::restore(&q(&["0", "1", "1"]), &endpoints, &one, &losses).is_err());
        assert!(
            FrozenWeight::restore(&(true, vec!["0".into()]), &endpoints, &one, &losses).is_err()
        );
    }
}
