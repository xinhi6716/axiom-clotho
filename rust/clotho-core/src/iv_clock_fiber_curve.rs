//! Complete signed-response projection of a joint clock/curve polytope slice.
//! A generator retains a single joint original-vertex mixture across all knots.
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

pub struct Source {
    pub from_tick: Fraction,
    pub to_tick: Fraction,
    pub curve_a: Vec<Fraction>,
}
pub struct Generator {
    pub source_indices: [usize; 2],
    pub second_weight_cf: Exact,
    pub lag_ticks_cf: Exact,
    currents: Vec<Rat>,
}
impl Generator {
    pub fn curve_cf(&self) -> Vec<Exact> {
        self.currents.iter().map(cf).collect()
    }
}
pub struct Extremum {
    pub ids: [usize; 2],
    pub bounds_a_cf: [Exact; 2],
}
pub struct Component {
    pub generators: Vec<Generator>,
    pub extrema: Option<Vec<Extremum>>,
}
pub struct Fiber {
    pub lag_band: [Exact; 2],
    pub modes: Vec<Component>,
}
impl Fiber {
    pub fn nonempty(&self) -> bool {
        self.modes.iter().any(|m| !m.generators.is_empty())
    }
}
/// The halfspaces bound a single scalar. In the barycentric simplex, inside
/// vertices and intersections of its original edges with either boundary
/// generate the entire slice, including lower-dimensional equality fibers.
/// Project these common barycentric points to full curves; no cross-mode edges.
pub fn slice(
    cells: &[Vec<Source>],
    width: usize,
    report: Fraction,
    error: Fraction,
) -> Result<Fiber, &'static str> {
    if !(1..=8).contains(&cells.len()) || !(4..=64).contains(&width) {
        return Err("clock-curve slice supports 1..8 modes and 4..64 complete signed knots");
    }
    let obs = f(report)?;
    let e = f(error)?;
    let n = Rat::from_i64(0);
    if e < n {
        return Err("negative timing error");
    }
    let lo = obs.sub(&e);
    let hi = obs.add(&e);
    let mut modes = vec![];
    let mut total = 0;
    for c in cells {
        if !(1..=16).contains(&c.len()) {
            return Err("clock-curve slice supports 1..16 vertices per mode");
        }
        let points = c
            .iter()
            .map(|v| {
                if v.curve_a.len() != width {
                    return Err("partial source curve");
                }
                Ok((
                    f(v.to_tick)?.sub(&f(v.from_tick)?),
                    v.curve_a
                        .iter()
                        .copied()
                        .map(f)
                        .collect::<Result<Vec<_>, _>>()?,
                ))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        let mut gen = vec![];
        for (i, (x, y)) in points.iter().enumerate() {
            if x >= &lo && x <= &hi {
                gen.push(Generator {
                    source_indices: [i, i],
                    second_weight_cf: cf(&n),
                    lag_ticks_cf: cf(x),
                    currents: y.clone(),
                });
            }
        }
        for (i, (a, v)) in points.iter().enumerate() {
            for (j, (b, w)) in points.iter().enumerate().skip(i + 1) {
                for t in if lo == hi { vec![&lo] } else { vec![&lo, &hi] } {
                    if (a < t && t < b) || (b < t && t < a) {
                        let s = t.sub(a).div(&b.sub(a));
                        let y = v
                            .iter()
                            .zip(w)
                            .map(|(x, z)| x.add(&s.mul(&z.sub(x))))
                            .collect();
                        gen.push(Generator {
                            source_indices: [i, j],
                            second_weight_cf: cf(&s),
                            lag_ticks_cf: cf(t),
                            currents: y,
                        });
                    }
                }
            }
        }
        total += gen.len();
        if gen.len() > 160 || total * width > 8192 {
            return Err("exact complete-curve generator budget exceeded; no approximation");
        }
        let extrema = if gen.is_empty() {
            None
        } else {
            Some(
                (0..width)
                    .map(|k| {
                        let (mut l, mut h) = (0, 0);
                        for j in 1..gen.len() {
                            if gen[j].currents[k] < gen[l].currents[k] {
                                l = j;
                            }
                            if gen[j].currents[k] > gen[h].currents[k] {
                                h = j;
                            }
                        }
                        Extremum {
                            ids: [l, h],
                            bounds_a_cf: [cf(&gen[l].currents[k]), cf(&gen[h].currents[k])],
                        }
                    })
                    .collect(),
            )
        };
        modes.push(Component {
            generators: gen,
            extrema,
        });
    }
    Ok(Fiber {
        lag_band: [cf(&lo), cf(&hi)],
        modes,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn v(t: i64, y: [i64; 4]) -> Source {
        Source {
            from_tick: [1, 1],
            to_tick: [t + 1, 1],
            curve_a: y.map(|i| [i, 1]).to_vec(),
        }
    }
    fn exact(n: i64, d: i64) -> Exact {
        cf(&f([n, d]).unwrap())
    }
    #[test]
    fn equality_interior_and_full_curve_provenance() {
        let x = slice(
            &[
                vec![v(1, [0, 4, -4, 1]), v(4, [3, -2, 2, 1])],
                vec![v(20, [3, 2, 0, 1])],
            ],
            4,
            [2, 1],
            [0, 1],
        )
        .unwrap();
        let a = &x.modes[0];
        assert_eq!(a.generators.len(), 1);
        assert_eq!(a.generators[0].source_indices, [0, 1]);
        assert_eq!(a.generators[0].second_weight_cf, exact(1, 3));
        assert_eq!(
            a.generators[0].curve_cf(),
            vec![exact(1, 1), exact(2, 1), exact(-2, 1), exact(1, 1)]
        );
        assert!(x.modes[1].extrema.is_none());
    }
    #[test]
    fn never_require_or_invent_one_world_for_all_coordinate_extrema() {
        let x = slice(
            &[vec![v(1, [0, 8, -8, 0]), v(5, [8, 0, 0, -8])]],
            4,
            [3, 1],
            [1, 1],
        )
        .unwrap();
        let a = x.modes[0].extrema.as_ref().unwrap();
        assert_ne!(a[0].ids[0], a[1].ids[0]);
        assert_eq!(a[0].bounds_a_cf, [exact(2, 1), exact(6, 1)]);
        assert_eq!(a[1].bounds_a_cf, [exact(2, 1), exact(6, 1)]);
    }
}

#[path = "iv_clock_fiber_distance.rs"]
pub mod distance;
