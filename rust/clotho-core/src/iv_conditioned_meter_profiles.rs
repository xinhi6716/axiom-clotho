//! Common-mode (or drift-shaped) meter errors are signed *full trajectories*.
//! Never relax one mixture of errors for a sweep into independent knot offsets.
use super::*;
pub const MAX_PROFILES: usize = 16;
pub struct ProfileScore {
    pub nearest: SetScore,
    pub profile_weights_cf: Vec<(usize, Exact)>,
    /// Convex distance has its maximum over a finite hull at an input vertex.
    pub worst_index: usize,
    pub worst_distance_a_cf: Exact,
    pub all_compatible: bool,
    pub vertices: Vec<SetScore>,
}
fn first_distance(a: &[Rat], b: &[Rat]) -> Rat {
    a.iter().zip(b).map(|(x, y)| abs(&x.sub(y))).max().unwrap()
}
// Min over independent simplex weights for source forecast and measured correction
// families. Eliminate BOTH first weights. No Cartesian pair-of-atoms expansion.
fn common_profile_score(
    curves: &[Vec<Rat>],
    truth: &[Vec<Rat>],
) -> Result<ProfileScore, &'static str> {
    let k = curves[0].len();
    let n = curves.len() - 1;
    let m = truth.len() - 1;
    let last = n + m;
    let one = Rat::from_i64(1);
    let r = one.add(&first_distance(&curves[0], &truth[0]));
    let mut a = Vec::new();
    let mut b = Vec::new();
    for j in 0..k {
        let mut delta = curves
            .iter()
            .skip(1)
            .map(|p| p[j].sub(&curves[0][j]))
            .collect::<Vec<_>>();
        delta.extend(truth.iter().skip(1).map(|p| truth[0][j].sub(&p[j])));
        let d0 = curves[0][j].sub(&truth[0][j]);
        for pos in [true, false] {
            let mut row = if pos {
                delta.clone()
            } else {
                delta.iter().map(neg).collect()
            };
            row.push(one.clone());
            a.push(row);
            b.push(if pos { r.sub(&d0) } else { r.add(&d0) });
        }
    }
    for (start, end) in [(0, n), (n, last)] {
        let mut row = vec![zero(); last + 1];
        row[start..end].fill(one.clone());
        a.push(row);
        b.push(one.clone());
    }
    let mut row = vec![zero(); last + 1];
    row[last] = one.clone();
    a.push(row);
    b.push(r.clone());
    let (x, dual) = maximize(a, b)?;
    let w = barycentric(&x[..n])?;
    let z = barycentric(&x[n..last])?;
    let p = combine(curves, &w);
    let y = combine(truth, &z);
    let d = first_distance(&p, &y);
    if r.sub(&x[last]) != d {
        return Err("coupled error-profile primal witness mismatch");
    }
    let normal = if d > zero() {
        let v = (0..k)
            .map(|j| dual[2 * j + 1].sub(&dual[2 * j]))
            .collect::<Vec<_>>();
        let hi = curves.iter().map(|p| dot(p, &v)).max().unwrap();
        let lo = truth.iter().map(|p| dot(p, &v)).min().unwrap();
        if v.iter().fold(zero(), |z, u| z.add(&abs(u))) > one || lo.sub(&hi) != d {
            return Err("coupled profile separation witness mismatch");
        }
        Some(encoded(&v))
    } else {
        None
    };
    let nearest = SetScore {
        distance_a_cf: cf(&d),
        intersects: d == zero(),
        nearest_forecast_a_cf: encoded(&p),
        nearest_true_a_cf: encoded(&y),
        forecast_weights_cf: sparse(&w),
        separating_normal_cf: normal,
    };
    let mut vertices = Vec::new();
    let mut worst = zero();
    let mut worst_index = 0;
    for (i, vertex) in truth.iter().enumerate() {
        let (a, dist) = box_score_distance(curves, vertex, vertex)?;
        if dist > worst {
            worst_index = i;
            worst = dist;
        }
        vertices.push(a);
    }
    Ok(ProfileScore {
        nearest,
        profile_weights_cf: sparse(&z),
        worst_index,
        worst_distance_a_cf: cf(&worst),
        all_compatible: worst == zero(),
        vertices,
    })
}
impl Family {
    /// Each input profile is a vector of TRUE minus INDICATED amperes in the
    /// exact frozen acquisition order. Admit its convex hull, not per-knot hulls.
    pub fn score_conditioned_meter_profiles(
        &self,
        atoms: &[Atom],
        held: &[Fraction],
        offsets: &[Vec<Fraction>],
    ) -> Result<ProfileScore, &'static str> {
        let k = held.len();
        if !(2..=MAX_TIMED_KNOTS).contains(&k)
            || self.rows.len() != k
            || !(1..=MAX_PROFILES).contains(&offsets.len())
        {
            return Err("require complete frozen signed grid and 1..16 meter profiles");
        }
        let h = held.iter().map(|&x| q(x)).collect::<Result<Vec<_>, _>>()?;
        let mut seen = BTreeSet::new();
        let mut truth = Vec::new();
        for row in offsets {
            if row.len() != k {
                return Err("each meter profile must cover the exact whole curve");
            }
            let v = h
                .iter()
                .zip(row)
                .map(|(y, &d)| Ok(y.add(&q(d)?)))
                .collect::<Result<Vec<_>, &'static str>>()?;
            if !seen.insert(v.clone()) {
                return Err("duplicate normalized meter profile");
            }
            truth.push(v);
        }
        let curves = self
            .conditioned_atom_curves(atoms)?
            .into_iter()
            .map(|(_, p)| p)
            .collect::<Vec<_>>();
        common_profile_score(&curves, &truth)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn n(x: i64) -> Rat {
        Rat::from_i64(x)
    }
    #[test]
    fn opposite_slope_segments_intersect_only_interior_although_each_endpoint_fails() {
        let f = vec![vec![n(0), n(0)], vec![n(2), n(2)]];
        let b = vec![vec![n(0), n(2)], vec![n(2), n(0)]];
        let z = common_profile_score(&f, &b).unwrap();
        assert!(z.nearest.intersects);
        assert!(!z.all_compatible);
        assert_eq!(z.worst_distance_a_cf, cf(&n(1)));
        assert_eq!(z.nearest.nearest_true_a_cf, encoded(&[n(1), n(1)]));
        assert_eq!(
            z.profile_weights_cf,
            vec![(0, cf(&q([1, 2]).unwrap())), (1, cf(&q([1, 2]).unwrap()))]
        );
    }
    #[test]
    fn actual_coupled_support_can_be_strictly_separated_despite_overlapping_marginals() {
        let f = vec![vec![n(0), n(0)], vec![n(4), n(4)]];
        let b = vec![vec![n(0), n(2)], vec![n(3), n(5)]];
        let z = common_profile_score(&f, &b).unwrap();
        assert!(!z.nearest.intersects);
        assert_eq!(z.nearest.distance_a_cf, cf(&n(1)));
        assert_eq!(z.worst_distance_a_cf, cf(&n(1)));
        assert!(
            box_score(&f, &[n(0), n(2)], &[n(3), n(5)])
                .unwrap()
                .intersects
        );
    }
}
