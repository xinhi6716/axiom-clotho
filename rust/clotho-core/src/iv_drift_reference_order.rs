//! Plan three signed reference reads before acquisition. Time-box corners give
//! the sharp worst attained hard-error radius under affine-in-level-and-time transfer.
use crate::{
    iv_affine_gain_target::{band, q, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
#[derive(Debug)]
pub struct Order {
    pub code: &'static str,
    pub worst_radius_cf: Exact,
    pub check_radius_cf: Exact,
    pub nominal_radius_cf: Exact,
    pub worst_ticks_cf: [Exact; 4],
    pub worst_weights_cf: [Exact; 3],
}
#[derive(Debug)]
pub struct Plan {
    pub recommended_order: &'static str,
    pub orders: Vec<Order>,
}

pub fn plan(
    levels: [Fraction; 3],
    windows: [Band; 4],
    errors: [Fraction; 3],
    check_error: Fraction,
) -> Result<Plan, &'static str> {
    let l = q(levels[0])?;
    let h = q(levels[1])?;
    let target = q(levels[2])?;
    if !(l < target && target < h) {
        return Err("need a strict interior target between ordered attained levels");
    }
    let r = target.sub(&l).div(&h.sub(&l)); // singleton B weight, when B is singleton.
    let w: Vec<_> = windows.into_iter().map(band).collect::<Result<_, _>>()?;
    if w.windows(2).any(|p| p[0][1] >= p[1][0]) {
        return Err("time boxes must have strict order and lie before the future target");
    }
    let e: Vec<_> = errors.into_iter().map(q).collect::<Result<_, _>>()?;
    let ce = q(check_error)?;
    if e.iter().any(|a| a < &n(0)) || ce < n(0) {
        return Err("hard error radii must be nonnegative");
    }
    let solve = |t: &[Rat; 4], i: usize, j: usize, s: usize, omega: &Rat| {
        let k = n(1).sub(omega);
        let late = t[3]
            .sub(&omega.mul(&t[s]))
            .sub(&k.mul(&t[i]))
            .div(&t[j].sub(&t[i]));
        let mut coeff = [n(0), n(0), n(0)];
        coeff[s] = omega.clone();
        coeff[j] = late.clone();
        coeff[i] = k.sub(&late);
        // t* lies strictly after all three observations: only the earlier
        // repeated-level coefficient can be negative, over the full time box.
        let rad = e[s]
            .mul(omega)
            .add(&e[j].mul(&late))
            .sub(&e[i].mul(&coeff[i]));
        (rad, coeff)
    };
    let opts = [
        ("AAB", 0, 1, 2, true),
        ("ABA", 0, 2, 1, true),
        ("ABB", 1, 2, 0, false),
        ("BAA", 1, 2, 0, true),
        ("BAB", 0, 2, 1, false),
        ("BBA", 0, 1, 2, false),
    ];
    let nominal = std::array::from_fn(|k| w[k][0].add(&w[k][1]).div(&n(2)));
    let mut result = Vec::new();
    for (code, i, j, s, single_high) in opts {
        let omega = if single_high { r.clone() } else { n(1).sub(&r) };
        let (nominal_radius, _) = solve(&nominal, i, j, s, &omega);
        let (worst, times, weights) = (0..16)
            .map(|mask| {
                let times = std::array::from_fn(|k| w[k][(mask >> k) & 1].clone());
                let (v, weights) = solve(&times, i, j, s, &omega);
                (v, times, weights)
            })
            .max_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)))
            .expect("16 time corners");
        let entry = Order {
            code,
            worst_radius_cf: cf(&worst),
            check_radius_cf: cf(&worst.add(&ce)),
            nominal_radius_cf: cf(&nominal_radius),
            worst_ticks_cf: times.map(|x| cf(&x)),
            worst_weights_cf: weights.map(|x| cf(&x)),
        };
        result.push((worst, entry));
    }
    result.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.code.cmp(b.1.code)));
    Ok(Plan {
        recommended_order: result[0].1.code,
        orders: result.into_iter().map(|r| r.1).collect(),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aba_is_sharp_for_equal_error_symmetric_routine() {
        let t = std::array::from_fn(|i| [[i as i64, 1]; 2]);
        let p = plan([[-1, 1], [1, 1], [0, 1]], t, [[1, 1]; 3], [1, 1]).unwrap();
        assert_eq!(p.recommended_order, "ABA");
        assert_eq!(p.orders[0].worst_radius_cf, cf(&n(5).div(&n(2))));
        assert_eq!(p.orders[0].check_radius_cf, cf(&n(7).div(&n(2))));
        assert_eq!(
            p.orders[0].worst_weights_cf,
            [
                cf(&n(-3).div(&n(4))),
                cf(&n(1).div(&n(2))),
                cf(&n(5).div(&n(4)))
            ]
        );
    }

    #[test]
    fn expensive_first_last_slots_can_reverse_equal_noise_order() {
        let t = std::array::from_fn(|i| [[i as i64, 1]; 2]);
        let p = plan(
            [[-1, 1], [1, 1], [0, 1]],
            t,
            [[1, 1], [1, 10], [20, 1]],
            [1, 1],
        )
        .unwrap();
        assert_eq!(p.recommended_order, "AAB");
        assert_eq!(p.orders[0].worst_radius_cf, cf(&n(117).div(&n(10))));
    }
}
