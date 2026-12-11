//! Sharp full-trajectory distance to one frozen mode, not to its projections.
//! A common convex combination of the complete atom curves must serve all knots.
use super::*;

pub struct HeldScore {
    pub distance_a_cf: Exact,
    pub marginal_distance_a_cf: Exact,
    pub nearest_currents_a_cf: Vec<Exact>,
    pub held_minus_nearest_a_cf: Vec<Exact>,
    pub atom_weights_cf: Vec<(usize, Exact)>,
    /// If positive distance, l1-bounded normal with h·normal-max_atom(a·normal)=distance.
    pub separating_normal_cf: Option<Vec<Exact>>,
    pub observed_work_charge_cf: [Exact; 2],
    pub work_charge_compatible: bool,
    pub curve_compatible: bool,
}
fn dot(a: &[Rat], b: &[Rat]) -> Rat {
    a.iter().zip(b).fold(zero(), |v, (x, y)| v.add(&x.mul(y)))
}
fn abs(x: &Rat) -> Rat {
    std::cmp::max(x.clone(), neg(x))
}

// Maximize the last structural variable under Ax<=b, x>=0, from feasible x=0.
// Rational primal simplex, full slack tableau and Bland's rule, including leaving ties.
fn maximize(a: Vec<Vec<Rat>>, b: Vec<Rat>) -> Result<(Vec<Rat>, Vec<Rat>), &'static str> {
    let m = a.len();
    let n = a[0].len();
    let rhs = n + m;
    let mut t = vec![vec![zero(); rhs + 1]; m + 1];
    let mut basis: Vec<usize> = (n..n + m).collect();
    let one = Rat::from_i64(1);
    for i in 0..m {
        if b[i] < zero() {
            return Err("internal infeasible LP origin");
        }
        t[i][..n].clone_from_slice(&a[i]);
        t[i][n + i] = one.clone();
        t[i][rhs] = b[i].clone();
    }
    t[m][n - 1] = neg(&one);
    for _ in 0..8192 {
        let enter = match (0..rhs).find(|&j| t[m][j] < zero()) {
            Some(j) => j,
            None => {
                let mut x = vec![zero(); n];
                for (i, &j) in basis.iter().enumerate() {
                    if j < n {
                        x[j] = t[i][rhs].clone();
                    }
                }
                return Ok((x, t[m][n..rhs].to_vec()));
            }
        };
        let leave = (0..m)
            .filter(|&i| t[i][enter] > zero())
            .min_by(|&l, &r| {
                t[l][rhs]
                    .mul(&t[r][enter])
                    .cmp(&t[r][rhs].mul(&t[l][enter]))
                    .then(basis[l].cmp(&basis[r]))
            })
            .ok_or("internal unbounded curve distance program")?;
        let denom = t[leave][enter].clone();
        let row: Vec<Rat> = t[leave].iter().map(|x| x.div(&denom)).collect();
        for (i, line) in t.iter_mut().enumerate() {
            if i == leave || line[enter] == zero() {
                continue;
            }
            let coef = line[enter].clone();
            for (z, y) in line.iter_mut().zip(&row) {
                if *y != zero() {
                    *z = z.sub(&coef.mul(y));
                }
            }
        }
        t[leave] = row;
        basis[leave] = enter;
    }
    Err("exact curve-distance pivot budget exceeded; no score")
}
impl Family {
    pub fn score_conditioned_curve(
        &self,
        grid: &[(i64, i64)],
        tick_ns: Fraction,
        atoms: &[Atom],
        held: &[Fraction],
    ) -> Result<HeldScore, &'static str> {
        if grid.len() != self.rows.len()
            || grid.len() != held.len()
            || !(2..=MAX_TIMED_KNOTS).contains(&grid.len())
        {
            return Err("held current vector must match complete frozen timed grid");
        }
        let h = held.iter().map(|x| q(*x)).collect::<Result<Vec<_>, _>>()?;
        let curves = self
            .conditioned_atom_curves(atoms)?
            .into_iter()
            .map(|(_, v)| v)
            .collect::<Vec<_>>();
        let k = h.len();
        let n = curves.len();
        let one = Rat::from_i64(1);
        // Eliminate atom 0 via sum(lambda)=1. Let t=R-distance, R strictly larger
        // than the starting atom's distance, so t>0 at optimum even for singleton.
        let r = one.add(&(0..k).map(|j| abs(&curves[0][j].sub(&h[j]))).max().unwrap());
        let mut a = Vec::new();
        let mut b = Vec::new();
        for (j, y) in h.iter().enumerate() {
            for s in [Rat::from_i64(1), Rat::from_i64(-1)] {
                let mut row = curves
                    .iter()
                    .skip(1)
                    .map(|c| s.mul(&c[j].sub(&curves[0][j])))
                    .collect::<Vec<_>>();
                row.push(one.clone());
                a.push(row);
                b.push(r.sub(&s.mul(&curves[0][j].sub(y))));
            }
        }
        let mut weight_row = vec![one.clone(); n];
        weight_row[n - 1] = zero();
        a.push(weight_row);
        b.push(one.clone());
        let mut cap = vec![zero(); n];
        cap[n - 1] = one.clone();
        a.push(cap);
        b.push(r.clone());
        let (x, dual) = maximize(a, b)?;
        let mut weights = vec![one.sub(&x[..n - 1].iter().fold(zero(), |a, z| a.add(z)))];
        weights.extend_from_slice(&x[..n - 1]);
        if weights.iter().any(|w| *w < zero()) {
            return Err("invalid fitted curve primal certificate");
        }
        let nearest = (0..k)
            .map(|j| {
                curves
                    .iter()
                    .zip(&weights)
                    .fold(zero(), |t, (v, w)| t.add(&v[j].mul(w)))
            })
            .collect::<Vec<_>>();
        let difference = (0..k).map(|j| h[j].sub(&nearest[j])).collect::<Vec<_>>();
        let distance = difference.iter().map(abs).max().unwrap();
        if r.sub(&x[n - 1]) != distance {
            return Err("inconsistent primal curve-distance witness");
        }
        let normal = if distance > zero() {
            let v = (0..k)
                .map(|j| dual[2 * j + 1].sub(&dual[2 * j]))
                .collect::<Vec<_>>();
            let norm = v.iter().fold(zero(), |t, y| t.add(&abs(y)));
            let gap = dot(&v, &h).sub(&curves.iter().map(|u| dot(&v, u)).max().unwrap());
            if norm > one || gap != distance {
                return Err("invalid separating curve certificate");
            }
            Some(v.iter().map(cf).collect())
        } else {
            None
        };
        let marginal = (0..k)
            .map(|j| {
                let low = curves.iter().map(|c| &c[j]).min().unwrap();
                let high = curves.iter().map(|c| &c[j]).max().unwrap();
                zero().max(low.sub(&h[j])).max(h[j].sub(high))
            })
            .max()
            .unwrap();
        let wk = crate::iv_work_charge::integration_weights(grid, tick_ns, false)?;
        let moment = |c: &[Rat]| -> Point {
            std::array::from_fn(|j| {
                wk.iter()
                    .zip(c)
                    .fold(zero(), |v, (w, y)| v.add(&w[j].mul(y)))
            })
        };
        let p = hull(curves.iter().map(|c| moment(c)).collect());
        let obs = moment(&h);
        let mut larger = p.clone();
        larger.push(obs.clone());
        Ok(HeldScore {
            distance_a_cf: cf(&distance),
            marginal_distance_a_cf: cf(&marginal),
            nearest_currents_a_cf: nearest.iter().map(cf).collect(),
            held_minus_nearest_a_cf: difference.iter().map(cf).collect(),
            atom_weights_cf: weights
                .iter()
                .enumerate()
                .filter(|(_, x)| **x > zero())
                .map(|(i, x)| (i, cf(x)))
                .collect(),
            separating_normal_cf: normal,
            observed_work_charge_cf: enc(&obs),
            work_charge_compatible: hull(larger) == p,
            curve_compatible: distance == zero(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn n(z: i64) -> Fraction {
        [z, 1]
    }
    fn score(points: &[Vec<i64>], held: &[Fraction]) -> HeldScore {
        let k = held.len();
        let f = Family::new(
            &[[n(1), n(0)]],
            &vec![
                Knot {
                    base: n(0),
                    gain_loading: n(0),
                    zero_loading: n(0),
                    scale: n(4)
                };
                k
            ],
            n(2),
        )
        .unwrap();
        let atoms = points
            .iter()
            .map(|p| Atom {
                gain_zero: [n(1), n(0)],
                residual_a: p.iter().map(|&i| n(i)).collect(),
            })
            .collect::<Vec<_>>();
        let grid = (0..k).map(|j| (j as i64 - 2, j as i64)).collect::<Vec<_>>();
        f.score_conditioned_curve(&grid, n(1_000_000_000), &atoms, held)
            .unwrap()
    }
    #[test]
    fn signed_simplex_uses_all_currents_and_certifies_outside_points() {
        // Unit-coordinate simplex with eleven input atoms and ten knots.
        let k = 10;
        let mut points = vec![vec![0; k]];
        for j in 0..k {
            let mut v = vec![0; k];
            v[j] = 1;
            points.push(v);
        }
        let inside = score(&points, &vec![[1, 12]; k]);
        assert!(inside.curve_compatible);
        assert_eq!(inside.atom_weights_cf.len(), k + 1);
        let out = score(&points, &vec![[1, 5]; k]); // sum 2, nearest point (.1,...,.1)
        assert_eq!(out.distance_a_cf, cf(&q([1, 10]).unwrap()));
        assert_eq!(out.marginal_distance_a_cf, cf(&zero()));
        let normal = vec![cf(&q([1, 10]).unwrap()); k];
        assert_eq!(out.separating_normal_cf, Some(normal));
    }
    #[test]
    fn exact_oblique_segment_agrees_with_exhaustive_kink_oracle() {
        let points = vec![vec![-2, 0, 2], vec![2, 2, -2]];
        // For an l-infinity segment, the minimizer is at a segment endpoint or
        // a crossing of two signed affine residuals. Independent 1-D solver.
        for a in -2..=3 {
            for b in -1..=2 {
                for c in -2..=2 {
                    let obs = [a, b, c];
                    let mut lines = Vec::new();
                    for j in 0..3 {
                        for s in [-1, 1] {
                            lines.push((
                                s * (points[0][j] - obs[j]),
                                s * (points[1][j] - points[0][j]),
                            ));
                        }
                    }
                    let mut knots = vec![zero(), Rat::from_i64(1)];
                    for (i, &(u, v)) in lines.iter().enumerate() {
                        for &(x, y) in &lines[i + 1..] {
                            if y != v {
                                let z = Rat::from_i64(u - x).div(&Rat::from_i64(y - v));
                                if z >= zero() && z <= Rat::from_i64(1) {
                                    knots.push(z);
                                }
                            }
                        }
                    }
                    let best = knots
                        .iter()
                        .map(|t| {
                            lines
                                .iter()
                                .map(|(u, v)| Rat::from_i64(*u).add(&Rat::from_i64(*v).mul(t)))
                                .max()
                                .unwrap()
                        })
                        .min()
                        .unwrap();
                    let scorer = score(&points, &obs.map(n));
                    assert_eq!(scorer.distance_a_cf, cf(&best));
                }
            }
        }
    }
}

#[path = "iv_conditioned_curve_meter.rs"]
pub mod meter;
