//! Sharp pointwise forecast after four signed qualified standards.
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_cubic_mirror_design::{Contract, Nodes},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::cmp::Ordering;

pub struct Witness {
    pub read_errors_cf: [Exact; 4],
    pub quartic_coefficient_cf: Exact,
}
pub struct Target {
    pub center_cf: Exact,
    pub support_cf: [Exact; 2],
    pub noise_cf: Exact,
    pub remainder_cf: Exact,
    pub witnesses: [Witness; 2],
    pub decision: &'static str,
}
fn n(i: i64) -> Rat {
    Rat::from_i64(i)
}
fn oriented(a: &Rat, sign: Ordering, positive: bool) -> Rat {
    match (sign, positive) {
        (Ordering::Equal, _) => n(0),
        (Ordering::Greater, true) | (Ordering::Less, false) => a.clone(),
        _ => n(0).sub(a),
    }
}

/// Reports represent true node response + signed read error. Each witness
/// reconstructs a cubic interpolant through (report-error) plus a quartic
/// proportional to the node polynomial. It is a separate world per endpoint.
pub fn predict(
    r: Fraction,
    targets: &[Fraction],
    errors: [Fraction; 4],
    derivative: Fraction,
    reports: [Fraction; 4],
    threshold: Fraction,
) -> Result<Vec<Target>, &'static str> {
    let c = Contract::new(targets, errors, derivative)?;
    let nodes = Nodes::new(&f(r)?)?;
    let reports = [
        f(reports[0])?,
        f(reports[1])?,
        f(reports[2])?,
        f(reports[3])?,
    ];
    let threshold = f(threshold)?;
    Ok(c.targets
        .iter()
        .map(|x| {
            let at = nodes.at(x, &c);
            let center = at
                .weights
                .iter()
                .zip(reports.iter())
                .fold(n(0), |v, (l, y)| v.add(&l.mul(y)));
            let (lo, hi) = (center.sub(&at.radius), center.add(&at.radius));
            let witness = |upper: bool| Witness {
                read_errors_cf: std::array::from_fn(|i| {
                    cf(&oriented(&c.errors[i], at.weights[i].sign(), !upper))
                }),
                quartic_coefficient_cf: cf(&oriented(
                    &c.fourth.div(&n(24)),
                    at.product.sign(),
                    upper,
                )),
            };
            let decision = if lo > threshold {
                "above"
            } else if hi < threshold {
                "below"
            } else {
                "undecided"
            };
            Target {
                center_cf: cf(&center),
                support_cf: [cf(&lo), cf(&hi)],
                noise_cf: cf(&at.noise),
                remainder_cf: cf(&at.allowance),
                witnesses: [witness(false), witness(true)],
                decision,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identical_four_reports_hide_both_signs_when_not_cubic() {
        let a = predict(
            [1, 2],
            &[[0, 1], [1, 2]],
            [[0, 1]; 4],
            [24, 1],
            [[0, 1]; 4],
            [0, 1],
        )
        .unwrap();
        assert_eq!(
            a[0].support_cf,
            [cf(&f([-1, 4]).unwrap()), cf(&f([1, 4]).unwrap())]
        );
        assert_eq!(a[0].decision, "undecided");
        assert_eq!(a[0].witnesses[0].quartic_coefficient_cf, cf(&n(-1)));
        assert_eq!(a[0].witnesses[1].quartic_coefficient_cf, cf(&n(1)));
        assert_eq!(a[1].support_cf, [cf(&n(0)), cf(&n(0))]);
        assert_eq!(a[1].decision, "undecided");
    }
    #[test]
    fn affine_center_strict_decision_and_node_specific_noise() {
        let a = predict(
            [1, 2],
            &[[1, 2], [-1, 2]],
            [[0, 1], [2, 1], [3, 1], [1, 4]],
            [20, 1],
            [[-1, 1], [1, 1], [-1, 2], [1, 2]],
            [1, 4],
        )
        .unwrap();
        assert_eq!(a[0].center_cf, cf(&f([1, 2]).unwrap()));
        assert_eq!(a[0].decision, "undecided"); // lower endpoint equals threshold
        assert_eq!(a[0].witnesses[0].read_errors_cf[3], cf(&f([1, 4]).unwrap()));
        let a = predict(
            [1, 2],
            &[[1, 2], [-1, 2]],
            [[0, 1]; 4],
            [20, 1],
            [[-1, 1], [1, 1], [-1, 2], [1, 2]],
            [1, 4],
        )
        .unwrap();
        assert_eq!(
            a.iter().map(|row| row.decision).collect::<Vec<_>>(),
            vec!["above", "below"]
        );
    }
}
