//! Disjunctive timing support for joint signed terminal work and charge.
//! Convex combinations are legitimate within ONE schedule's affine family,
//! never across mutually exclusive elapsed-time histories.
use crate::{
    iv_affine_gain_target::{q, Fraction},
    iv_forest_rational::Rat,
    iv_joint_forecast_calibration::decode_cf,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_terminal_work::Knot,
    iv_work_charge::{envelope, Vertex},
};
use std::collections::BTreeSet;

pub const MAX_MODES: usize = 8;
pub const MAX_KNOTS: usize = 16;
pub const MAX_CAL_VERTICES: usize = 8;
/// Sum of non-unit input denominator bit lengths (including repeated factors).
pub const MAX_DENOMINATOR_BITS: usize = 512;
#[derive(Clone, Copy)]
pub struct CurveKnot {
    pub bias_uv: i64,
    pub origin: Fraction,
    pub gain_loading: Fraction,
    pub zero_loading: Fraction,
    pub residual_radius: Fraction,
}
type P = [Rat; 2];
type Error = &'static str;

pub struct Mode {
    /// Vertices on this mode's boundary only, in canonical cyclic order.
    pub vertices: Vec<Vertex>,
    pub witness: Option<InteriorWitness>,
}
pub struct InteriorWitness {
    pub weights_cf: Vec<(usize, Exact)>,
    pub gain_zero_cf: [Exact; 2],
    pub currents_cf: Vec<Exact>,
}
fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn rat(x: &Exact) -> Result<Rat, Error> {
    let p = decode_cf(&x.1)?;
    Ok(if x.0 { n(0).sub(&p) } else { p })
}
fn cross(a: &P, b: &P, c: &P) -> Rat {
    b[0].sub(&a[0])
        .mul(&c[1].sub(&a[1]))
        .sub(&b[1].sub(&a[1]).mul(&c[0].sub(&a[0])))
}

fn weights(hull: &[P], x: &P) -> Option<Vec<(usize, Rat)>> {
    if let Some(i) = hull.iter().position(|p| p == x) {
        return Some(vec![(i, n(1))]);
    }
    let a = hull.first()?;
    match hull.len() {
        1 => None,
        2 => {
            let b = &hull[1];
            if cross(a, b, x) != n(0) {
                return None;
            }
            let k = usize::from(a[0] == b[0]);
            let t = x[k].sub(&a[k]).div(&b[k].sub(&a[k]));
            if t > n(0) && t < n(1) {
                Some(vec![(0, n(1).sub(&t)), (1, t)])
            } else {
                None
            }
        }
        _ => {
            // Strict CCW extreme-point hull from iv_work_charge::envelope.
            for i in 1..hull.len() - 1 {
                let b = &hull[i];
                let c = &hull[i + 1];
                let det = cross(a, b, c);
                let nums = [cross(b, c, x), cross(c, a, x), cross(a, b, x)];
                if nums.iter().all(|v| v >= &n(0)) {
                    return Some(
                        [0, i, i + 1]
                            .into_iter()
                            .zip(nums)
                            .filter(|(_, v)| v != &n(0))
                            .map(|(j, v)| (j, v.div(&det)))
                            .collect(),
                    );
                }
            }
            None
        }
    }
}
fn weighted<'a>(w: &[(usize, Rat)], f: impl Fn(usize) -> &'a Exact) -> Result<Exact, Error> {
    let v = w.iter().try_fold(n(0), |s, (i, t)| -> Result<Rat, Error> {
        Ok(s.add(&t.mul(&rat(f(*i))?)))
    })?;
    Ok(cf(&v))
}
/// Curves must use the identical frozen nodal current family under every listed
/// timing mode. Each mode is a COMPLETE elapsed vector beginning at zero.
/// The caller must independently qualify the exhaustive list, common clock,
/// interpolation, and invariance to dwell changes. No probabilities are implied.
pub fn predict(
    support: &[[Fraction; 2]],
    rows: &[CurveKnot],
    elapsed: &[Vec<i64>],
    tick_ns: Fraction,
    microamps: bool,
    target_j_c: [Fraction; 2],
) -> Result<Vec<Mode>, Error> {
    validate(support, rows, elapsed, tick_ns, target_j_c)?;
    let x = [q(target_j_c[0])?, q(target_j_c[1])?];
    let mut out = Vec::with_capacity(elapsed.len());
    for t in elapsed {
        let knots = rows
            .iter()
            .zip(t)
            .map(|(r, &tick)| Knot {
                bias_uv: r.bias_uv,
                tick,
                origin: r.origin,
                gain_loading: r.gain_loading,
                zero_loading: r.zero_loading,
                residual_radius: r.residual_radius,
            })
            .collect::<Vec<_>>();
        let vertices = envelope(support, &knots, tick_ns, microamps)?;
        out.push(component(vertices, &x, rows.len())?);
    }
    Ok(out)
}
// Compute membership only within this canonical projection. Never combine
// witnesses from different elapsed schedules.
pub(crate) fn component(vertices: Vec<Vertex>, x: &P, row_count: usize) -> Result<Mode, Error> {
    let hull = vertices
        .iter()
        .map(|v| Ok([rat(&v.work_charge_cf[0])?, rat(&v.work_charge_cf[1])?]))
        .collect::<Result<Vec<_>, Error>>()?;
    let witness = if let Some(w) = weights(&hull, x) {
        let g = weighted(&w, |i| &vertices[i].gain_zero_cf[0])?;
        let z = weighted(&w, |i| &vertices[i].gain_zero_cf[1])?;
        let currents_cf = (0..row_count)
            .map(|k| weighted(&w, |i| &vertices[i].currents_cf[k]))
            .collect::<Result<_, _>>()?;
        Some(InteriorWitness {
            weights_cf: w.into_iter().map(|(i, t)| (i, cf(&t))).collect(),
            gain_zero_cf: [g, z],
            currents_cf,
        })
    } else {
        None
    };
    Ok(Mode { vertices, witness })
}
impl crate::iv_curve_plane::Family {
    /// Project an exact reconstructed (potentially non-machine-rational)
    /// forecast and recover a complete attaining witness for this target on
    /// this schedule only. Neither current coefficients nor channel gains
    /// pass through float or a serialized small-fraction forecast.
    pub fn work_charge_mode_target(
        &self,
        grid: &[(i64, i64)],
        tick_ns: Fraction,
        microamps: bool,
        target_j_c: [Fraction; 2],
    ) -> Result<Mode, Error> {
        if !(2..=MAX_KNOTS).contains(&grid.len()) {
            return Err("require 2..16 knots per qualified timing mode");
        }
        let x = [q(target_j_c[0])?, q(target_j_c[1])?];
        let vs = self.work_charge(grid, tick_ns, microamps)?;
        component(vs, &x, grid.len())
    }
}
/// Reject malformed inputs rather than silently treating them as bad evidence.
/// Bounds also cap the size of the exact denominator products/hull operation.
pub fn validate(
    support: &[[Fraction; 2]],
    rows: &[CurveKnot],
    elapsed: &[Vec<i64>],
    tick_ns: Fraction,
    target: [Fraction; 2],
) -> Result<(), Error> {
    if !(1..=MAX_MODES).contains(&elapsed.len())
        || !(2..=MAX_KNOTS).contains(&rows.len())
        || !(1..=MAX_CAL_VERTICES).contains(&support.len())
    {
        return Err("require 1..8 modes, 2..16 rows and 1..8 gain/zero pairs");
    }
    let mut schedules = BTreeSet::new();
    for v in elapsed {
        if v.len() != rows.len()
            || v[0] != 0
            || v.windows(2).any(|w| w[0] >= w[1])
            || !schedules.insert(v)
        {
            return Err(
                "each distinct complete elapsed vector must start at zero and strictly increase",
            );
        }
    }
    let mut den_bits = 0usize;
    for [_, d] in rows
        .iter()
        .flat_map(|r| [r.origin, r.gain_loading, r.zero_loading, r.residual_radius])
        .chain(support.iter().flat_map(|p| *p))
        .chain([tick_ns, target[0], target[1]])
    {
        if d <= 0 {
            return Err("denominators must be positive");
        }
        if d > 1 {
            den_bits += (64 - (d as u64).leading_zeros()) as usize;
        }
    }
    if den_bits > MAX_DENOMINATOR_BITS {
        return Err("exact input denominator budget exceeded");
    }
    if q(tick_ns)? <= n(0) {
        return Err("positive tick duration required");
    }
    q(target[0])?;
    q(target[1])?;
    let mut cal = BTreeSet::new();
    for p in support {
        let point = [q(p[0])?, q(p[1])?];
        if point[0] <= n(0) || !cal.insert(point) {
            return Err("require distinct calibration vertices and positive gain");
        }
    }
    for r in rows {
        q(r.origin)?;
        q(r.gain_loading)?;
        q(r.zero_loading)?;
        if q(r.residual_radius)? < n(0) {
            return Err("negative residual radius");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pt(x: i64, y: i64) -> P {
        [n(x), n(y)]
    }
    #[test]
    fn point_segment_fan_exact_edge_and_missing_pair() {
        let h = [pt(0, 0), pt(4, 0), pt(5, 4), pt(2, 6), pt(0, 4)];
        for (x, y, inside) in [
            (0, 0, true),
            (1, 1, true),
            (2, 5, true),
            (6, 1, false),
            (1, 5, true),
            (0, 5, false),
            (5, 4, true),
        ] {
            let p = pt(x, y);
            let w = weights(&h, &p);
            assert_eq!(w.is_some(), inside);
            if let Some(w) = w {
                assert!(w.len() <= 3 && w.iter().all(|(_, w)| w > &n(0)));
                assert_eq!(w.iter().fold(n(0), |s, (_, w)| s.add(w)), n(1));
                for k in 0..2 {
                    assert_eq!(
                        w.iter().fold(n(0), |s, (i, v)| s.add(&h[*i][k].mul(v))),
                        p[k]
                    );
                }
            }
        }
        assert!(weights(&[pt(1, 3)], &pt(2, 3)).is_none());
        let seg = [pt(1, -1), pt(1, 2)];
        assert_eq!(weights(&seg, &pt(1, 0)).unwrap().len(), 2);
        assert!(weights(&seg, &pt(1, 3)).is_none());
        assert!(weights(&seg, &pt(2, 0)).is_none());
    }
    #[test]
    fn interior_target_recovers_two_independent_nodal_errors_with_sign() {
        let v = [-1_000_000, 1_000_000, 1_000_000, -1_000_000];
        let k: Vec<_> = v
            .iter()
            .enumerate()
            .map(|(i, &bias_uv)| CurveKnot {
                bias_uv,
                origin: [0, 1],
                gain_loading: [0, 1],
                zero_loading: [0, 1],
                residual_radius: [i64::from(i < 2), 1],
            })
            .collect();
        let r = predict(
            &[[[1, 1], [0, 1]]],
            &k,
            &[vec![0, 1, 2, 3]],
            [1_000_000_000, 1],
            false,
            [[-5, 12], [-1, 4]],
        )
        .unwrap();
        assert_eq!(r[0].vertices.len(), 4);
        let w = r[0].witness.as_ref().unwrap();
        let half = n(1).div(&n(2));
        assert_eq!(
            w.currents_cf,
            [cf(&half), cf(&n(0).sub(&half)), cf(&n(0)), cf(&n(0))]
        );
        assert_eq!(w.gain_zero_cf, [cf(&n(1)), cf(&n(0))]);
    }
    #[test]
    fn budgets_reject_duplicate_elapsed_candidates_and_oversized_exact_products() {
        let k = CurveKnot {
            bias_uv: 1,
            origin: [0, 1],
            gain_loading: [1, 1],
            zero_loading: [0, 1],
            residual_radius: [0, 1],
        };
        let support = [[[1, 1], [0, 1]]];
        let t = vec![0, 1];
        let target = [[0, 1], [0, 1]];
        assert!(validate(&support, &[k, k], &[t.clone(), t.clone()], [1, 1], target).is_err());
        assert!(validate(&support, &[k, k], &vec![t; 9], [1, 1], target).is_err());
        let mut k = k;
        k.origin = [1, i64::MAX];
        let span = (0..16).collect();
        assert!(validate(&support, &[k; 16], &[span], [1, 1], target).is_err());
    }
}
