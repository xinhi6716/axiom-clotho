//! Choose a four-standard order for an additive spatial transfer and affine
//! temporal drift. All objective comparisons and cancellation tests are exact.
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_cubic_mirror_design::{Contract, Nodes},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeSet;
fn n(i: i64) -> Rat {
    Rat::from_i64(i)
}

#[derive(Clone, Copy)]
pub struct Order {
    pub radius: Fraction,
    /// Chronological slot -> node index; nodes = [-1,+1,-r,+r].
    pub node_order: [usize; 4],
}
#[derive(Clone, Copy)]
pub struct Target {
    pub x: Fraction,
    pub importance: Fraction,
}
pub struct Row {
    pub sensitivity: Exact,
    pub noise: Exact,
    pub spatial_allowance: Exact,
    /// Bounds on the shift in true target relative to interpolated reads.
    pub drift_shift: Option<[Exact; 2]>,
    pub correction: Option<Exact>,
    pub minimax_radius: Option<Exact>,
    pub weighted_radius: Option<Exact>,
}
pub struct Ranked {
    pub rows: Vec<Row>,
    pub worst: Option<Exact>,
    pub worst_target_indices: Vec<usize>,
}
pub struct Plan {
    pub candidates: Vec<Ranked>,
    pub winners: Vec<usize>,
    pub loss: Option<Exact>,
}
/// Units: slope is signed response per common clock tick, B4 is absolute
/// response per fourth power of normalized x and importance is positive.
/// None is the unrestricted affine slope, not an implicit zero drift.
pub fn plan(
    orders: &[Order],
    targets: &[Target],
    errors: [Fraction; 4],
    fourth: Fraction,
    slots: [i64; 4],
    predict_tick: i64,
    slope: Option<Band>,
) -> Result<Plan, &'static str> {
    if !(1..=48).contains(&orders.len())
        || !(1..=32).contains(&targets.len())
        || slots.windows(2).any(|p| p[0] >= p[1])
        || slots[3] >= predict_tick
    {
        return Err("require 1..48 schedules, 1..32 targets and four strictly chronological read slots before forecast");
    }
    let c = Contract::new(
        &targets.iter().map(|t| t.x).collect::<Vec<_>>(),
        errors,
        fourth,
    )?;
    let imp = targets
        .iter()
        .map(|t| f(t.importance))
        .collect::<Result<Vec<_>, _>>()?;
    if imp.iter().any(|x| *x <= n(0)) {
        return Err("target importance must be positive");
    }
    let slope = slope.map(band).transpose()?;
    let mut seen = BTreeSet::new();
    let mut candidates = Vec::new();
    let mut keys = Vec::new();
    for o in orders {
        let r = f(o.radius)?;
        let nodes = Nodes::new(&r)?;
        let mut sorted = o.node_order;
        sorted.sort_unstable();
        if sorted != [0, 1, 2, 3] || !seen.insert((r, o.node_order)) {
            return Err("require unique designs and one permutation of nodes per design");
        }
        let mut rows = Vec::new();
        let mut losses = Vec::new();
        for (x, weight) in c.targets.iter().zip(&imp) {
            let at = nodes.at(x, &c);
            // Subtract as rationals: the difference between two individually
            // valid i64 ticks need not fit in i64. Sum L_i = 1.
            let delta = (0..4).fold(n(0), |d, k| {
                d.add(&at.weights[o.node_order[k]].mul(&n(predict_tick).sub(&n(slots[k]))))
            });
            let endpoints = match &slope {
                Some([l, h]) => {
                    let a = l.mul(&delta);
                    let b = h.mul(&delta);
                    Some(if a <= b { [a, b] } else { [b, a] })
                }
                None if delta == n(0) => Some([n(0), n(0)]),
                None => None,
            };
            let (shift, mid, radius, loss) = if let Some([lo, hi]) = endpoints {
                let correction = lo.add(&hi).div(&n(2));
                let rad = at.radius.add(&hi.sub(&lo).div(&n(2)));
                let loss = rad.mul(weight);
                (
                    Some([cf(&lo), cf(&hi)]),
                    Some(cf(&correction)),
                    Some(cf(&rad)),
                    Some(loss),
                )
            } else {
                (None, None, None, None)
            };
            rows.push(Row {
                sensitivity: cf(&delta),
                noise: cf(&at.noise),
                spatial_allowance: cf(&at.allowance),
                drift_shift: shift,
                correction: mid,
                minimax_radius: radius,
                weighted_radius: loss.as_ref().map(cf),
            });
            losses.push(loss);
        }
        let finite = losses.iter().all(Option::is_some);
        let peak = if finite {
            losses.iter().flatten().max().cloned()
        } else {
            None
        };
        let ix = losses
            .iter()
            .enumerate()
            .filter_map(|(i, l)| (l == &peak).then_some(i))
            .collect();
        candidates.push(Ranked {
            rows,
            worst: peak.as_ref().map(cf),
            worst_target_indices: ix,
        });
        keys.push(peak);
    }
    let best = keys.iter().flatten().min();
    let winners = keys
        .iter()
        .enumerate()
        .filter_map(|(i, v)| (best.is_some() && v.as_ref() == best).then_some(i))
        .collect();
    Ok(Plan {
        candidates,
        winners,
        loss: best.map(cf),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn target(x: Fraction) -> Target {
        Target {
            x,
            importance: [1, 1],
        }
    }
    fn order(nodes: [usize; 4]) -> Order {
        Order {
            radius: [1, 2],
            node_order: nodes,
        }
    }
    #[test]
    fn future_target_can_cancel_unbounded_slope_only_for_one_order() {
        let o = [order([0, 1, 2, 3]), order([3, 2, 1, 0])];
        let p = plan(
            &o,
            &[target([0, 1])],
            [[0, 1]; 4],
            [24, 1],
            [1, 3, 7, 9],
            10,
            None,
        )
        .unwrap();
        assert_eq!(p.winners, vec![0]);
        assert_eq!(p.loss, Some(cf(&f([1, 4]).unwrap())));
        assert_eq!(p.candidates[0].rows[0].sensitivity, cf(&n(0)));
        assert_eq!(p.candidates[1].rows[0].sensitivity, cf(&n(10)));
        assert_eq!(p.candidates[1].rows[0].correction, None);
        let no = plan(
            &o,
            &[target([0, 1]), target([1, 1])],
            [[0, 1]; 4],
            [0, 1],
            [1, 3, 7, 9],
            10,
            None,
        )
        .unwrap();
        assert!(no.winners.is_empty() && no.loss.is_none());
        assert_eq!(no.candidates[0].worst_target_indices, vec![1]);
    }
    #[test]
    fn asymmetric_drift_center_strict_order_and_scale() {
        let p = plan(
            &[order([3, 2, 1, 0])],
            &[Target {
                x: [0, 1],
                importance: [3, 2],
            }],
            [[1, 1]; 4],
            [0, 1],
            [1, 3, 7, 9],
            10,
            Some([[1, 1], [3, 1]]),
        )
        .unwrap();
        let a = &p.candidates[0].rows[0];
        assert_eq!(a.drift_shift, Some([cf(&n(10)), cf(&n(30))]));
        assert_eq!(a.correction, Some(cf(&n(20))));
        assert_eq!(a.minimax_radius, Some(cf(&f([35, 3]).unwrap())));
        assert_eq!(p.loss, Some(cf(&f([35, 2]).unwrap())));
        assert!(plan(
            &[order([3, 2, 1, 1])],
            &[target([0, 1])],
            [[0, 1]; 4],
            [0, 1],
            [1, 3, 7, 9],
            10,
            None
        )
        .is_err());
        assert!(plan(
            &[order([0, 1, 2, 3])],
            &[target([0, 1])],
            [[0, 1]; 4],
            [0, 1],
            [1, 3, 3, 9],
            10,
            None
        )
        .is_err());
    }
    #[test]
    fn exact_offsets_survive_extreme_signed_ticks() {
        let p = plan(
            &[order([0, 1, 2, 3])],
            &[target([-1, 1])],
            [[0, 1]; 4],
            [0, 1],
            [i64::MIN, -3, 0, 1],
            i64::MAX,
            Some([[1, 1], [1, 1]]),
        )
        .unwrap();
        assert_eq!(
            p.candidates[0].rows[0].correction,
            Some(cf(&n(i64::MAX).sub(&n(i64::MIN))))
        );
        assert_eq!(p.loss, Some(cf(&n(0))));
    }
}
