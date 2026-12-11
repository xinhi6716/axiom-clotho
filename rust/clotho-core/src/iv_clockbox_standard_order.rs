//! Choose a four-standard order for an additive spatial transfer and affine
//! temporal drift with qualified independent acquisition offsets.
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

pub fn supported_window(
    slots: [i64; 4],
    target: i64,
    offsets: [Band; 5],
    decision: i64,
    valid_through: i64,
) -> Result<bool, &'static str> {
    let time = [slots[0], slots[1], slots[2], slots[3], target];
    let windows = offsets
        .into_iter()
        .zip(time)
        .map(|(o, t)| Ok(band(o)?.map(|x| x.add(&n(t)))))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(n(decision) < windows[0][0]
        && windows[4][1] <= n(valid_through)
        && windows.windows(2).all(|w| w[0][1] < w[1][0]))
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
    pub sensitivity: [Exact; 2],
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
    clock_offsets: [Band; 5],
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
    let offsets = clock_offsets
        .into_iter()
        .map(band)
        .collect::<Result<Vec<_>, _>>()?;
    let achieved = |k: usize, tick: i64| offsets[k].clone().map(|z| z.add(&n(tick)));
    let times = [
        achieved(0, slots[0]),
        achieved(1, slots[1]),
        achieved(2, slots[2]),
        achieved(3, slots[3]),
        achieved(4, predict_tick),
    ];
    if times.windows(2).any(|p| p[0][1] >= p[1][0]) {
        return Err("actual registered read and forecast windows must be strictly separated");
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
            let mut delta = times[4].clone();
            for k in 0..4 {
                let coefficient = n(0).sub(&at.weights[o.node_order[k]]);
                let mut products = times[k].clone().map(|t| coefficient.mul(&t));
                products.sort();
                for j in 0..2 {
                    delta[j] = delta[j].add(&products[j]);
                }
            }
            let endpoints = match &slope {
                Some([l, h]) => {
                    let mut corners = [
                        l.mul(&delta[0]),
                        l.mul(&delta[1]),
                        h.mul(&delta[0]),
                        h.mul(&delta[1]),
                    ];
                    corners.sort();
                    Some([corners[0].clone(), corners[3].clone()])
                }
                None if delta == [n(0), n(0)] => Some([n(0), n(0)]),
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
                sensitivity: [cf(&delta[0]), cf(&delta[1])],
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
