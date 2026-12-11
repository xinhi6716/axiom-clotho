//! A hard meter contract describes the set of possible true currents,
//! not another Ridge model. Separate two compact convex sets in amperes.
use super::*;

pub struct SetScore {
    pub distance_a_cf: Exact,
    pub intersects: bool,
    pub nearest_forecast_a_cf: Vec<Exact>,
    pub nearest_true_a_cf: Vec<Exact>,
    pub forecast_weights_cf: Vec<(usize, Exact)>,
    pub separating_normal_cf: Option<Vec<Exact>>,
}
fn encoded(v: &[Rat]) -> Vec<Exact> {
    v.iter().map(cf).collect()
}
fn combine(points: &[Vec<Rat>], w: &[Rat]) -> Vec<Rat> {
    (0..points[0].len())
        .map(|j| {
            points
                .iter()
                .zip(w)
                .fold(zero(), |a, (p, z)| a.add(&p[j].mul(z)))
        })
        .collect()
}
fn barycentric(tail: &[Rat]) -> Result<Vec<Rat>, &'static str> {
    let first = Rat::from_i64(1).sub(&tail.iter().fold(zero(), |a, z| a.add(z)));
    let mut w = vec![first];
    w.extend_from_slice(tail);
    if w.iter().any(|z| *z < zero()) {
        return Err("negative error-set witness weight");
    }
    Ok(w)
}
fn sparse(w: &[Rat]) -> Vec<(usize, Exact)> {
    w.iter()
        .enumerate()
        .filter(|(_, z)| **z > zero())
        .map(|(i, z)| (i, cf(z)))
        .collect()
}
// x is the convex mixture with atom 0 eliminated; t=R-distance, with x=t=0 feasible.
// Constraints in pairs: forecast_j - upper_j <= distance, lower_j - forecast_j <= distance.
fn box_score(curves: &[Vec<Rat>], lower: &[Rat], upper: &[Rat]) -> Result<SetScore, &'static str> {
    Ok(box_score_distance(curves, lower, upper)?.0)
}
pub(crate) fn box_score_distance(
    curves: &[Vec<Rat>],
    lower: &[Rat],
    upper: &[Rat],
) -> Result<(SetScore, Rat), &'static str> {
    let k = lower.len();
    let n = curves.len(); // n-1 free atom weights plus t
    let one = Rat::from_i64(1);
    let r = one.add(
        &(0..k)
            .map(|j| {
                zero()
                    .max(curves[0][j].sub(&upper[j]))
                    .max(lower[j].sub(&curves[0][j]))
            })
            .max()
            .unwrap(),
    );
    let mut a = Vec::new();
    let mut b = Vec::new();
    for j in 0..k {
        for pos in [true, false] {
            let mut row = curves
                .iter()
                .skip(1)
                .map(|c| {
                    if pos {
                        c[j].sub(&curves[0][j])
                    } else {
                        curves[0][j].sub(&c[j])
                    }
                })
                .collect::<Vec<_>>();
            row.push(one.clone());
            a.push(row);
            b.push(if pos {
                r.add(&upper[j]).sub(&curves[0][j])
            } else {
                r.add(&curves[0][j]).sub(&lower[j])
            });
        }
    }
    let mut row = vec![one.clone(); n];
    row[n - 1] = zero();
    a.push(row);
    b.push(one.clone());
    let mut row = vec![zero(); n];
    row[n - 1] = one.clone();
    a.push(row);
    b.push(r.clone());
    let (x, dual) = maximize(a, b)?;
    let w = barycentric(&x[..n - 1])?;
    let p = combine(curves, &w);
    let y = (0..k)
        .map(|j| p[j].clone().max(lower[j].clone()).min(upper[j].clone()))
        .collect::<Vec<_>>();
    let d = (0..k).map(|j| abs(&p[j].sub(&y[j]))).max().unwrap();
    if r.sub(&x[n - 1]) != d {
        return Err("error-box primal witness mismatch");
    }
    let normal = if d > zero() {
        let v = (0..k)
            .map(|j| dual[2 * j + 1].sub(&dual[2 * j]))
            .collect::<Vec<_>>();
        let inf = (0..k).fold(zero(), |s, j| {
            s.add(&v[j].mul(if v[j] >= zero() { &lower[j] } else { &upper[j] }))
        });
        let sup = curves.iter().map(|c| dot(c, &v)).max().unwrap();
        if v.iter().fold(zero(), |s, z| s.add(&abs(z))) > one || inf.sub(&sup) != d {
            return Err("error-box separating witness mismatch");
        }
        Some(encoded(&v))
    } else {
        None
    };
    Ok((
        SetScore {
            distance_a_cf: cf(&d),
            intersects: d == zero(),
            nearest_forecast_a_cf: encoded(&p),
            nearest_true_a_cf: encoded(&y),
            forecast_weights_cf: sparse(&w),
            separating_normal_cf: normal,
        },
        d,
    ))
}
impl Family {
    /// Closed signed offsets are true minus indicated; a zero-width knot is an exact constraint.
    pub fn score_conditioned_meter_box(
        &self,
        atoms: &[Atom],
        held: &[Fraction],
        lower_error: &[Fraction],
        upper_error: &[Fraction],
    ) -> Result<SetScore, &'static str> {
        let k = held.len();
        if !(2..=MAX_TIMED_KNOTS).contains(&k)
            || self.rows.len() != k
            || lower_error.len() != k
            || upper_error.len() != k
        {
            return Err("error box must cover every frozen signed knot");
        }
        let mut lower = Vec::new();
        let mut upper = Vec::new();
        for j in 0..k {
            let y = q(held[j])?;
            let l = q(lower_error[j])?;
            let u = q(upper_error[j])?;
            if l > u {
                return Err("reversed true-minus-indicated error interval");
            }
            lower.push(y.add(&l));
            upper.push(y.add(&u));
        }
        let curves = self
            .conditioned_atom_curves(atoms)?
            .into_iter()
            .map(|(_, p)| p)
            .collect::<Vec<_>>();
        box_score(&curves, &lower, &upper)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn n(a: i64) -> Rat {
        Rat::from_i64(a)
    }
    #[test]
    fn box_meets_oblique_segment_sharply_with_an_exact_coordinate() {
        let c = vec![vec![n(0), n(0)], vec![n(4), n(4)]];
        let z = box_score(&c, &[n(1), n(2)], &[n(1), n(4)]).unwrap();
        assert!(!z.intersects);
        assert_eq!(z.distance_a_cf, cf(&q([1, 2]).unwrap()));
        assert_eq!(z.nearest_forecast_a_cf, vec![cf(&q([3, 2]).unwrap()); 2]);
        assert_eq!(z.nearest_true_a_cf, encoded(&[n(1), n(2)]));
        let z = box_score(&c, &[n(1), n(1)], &[n(1), n(4)]).unwrap();
        assert!(z.intersects);
        assert_eq!(z.nearest_forecast_a_cf, encoded(&[n(1), n(1)]));
    }
    #[test]
    fn singleton_hull_and_general_asymmetric_boxes_match_direct_clamp_oracle() {
        let c = vec![vec![n(-1), n(2), n(0)]];
        for i in -4..=3 {
            for j in -2..=4 {
                let l = [n(i), n(j), n(-3)];
                let u = [n(i + 2), n(j), n(4)];
                let want = 0.max(i - (-1)).max(-1 - (i + 2)).max((j - 2).abs());
                assert_eq!(box_score(&c, &l, &u).unwrap().distance_a_cf, cf(&n(want)));
            }
        }
    }
}

#[path = "iv_conditioned_meter_profiles.rs"]
pub mod profiles;
